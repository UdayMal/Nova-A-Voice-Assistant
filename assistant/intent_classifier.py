"""
Custom Intent Classifier.

Uses a TF-IDF FeatureUnion (word n-grams + character n-grams) + a
configurable scikit-learn classifier (SVM / Naïve Bayes / Logistic
Regression) trained on intents.json.

Key accuracy improvements over a plain TF-IDF pipeline:
  • Internal lemmatisation  — "searching" and "search" share one feature
  • Character n-grams       — robust to speech-recognition transcription errors
  • Word 1-3 grams          — captures multi-word patterns like "what time is it"
  • Feature union           — word and char signals complement each other
  • Higher C for LinearSVC  — less regularisation, sharper decision boundaries

Training is triggered automatically on first use or whenever
intents.json is newer than the saved model file.
"""

import json
import logging
import os
import pickle
import re
from typing import Dict, List, Optional, Tuple

import nltk
import numpy as np
from nltk.corpus   import wordnet
from nltk.stem     import WordNetLemmatizer
from nltk.tag      import pos_tag
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model             import LogisticRegression
from sklearn.naive_bayes              import MultinomialNB
from sklearn.pipeline                 import FeatureUnion, Pipeline
from sklearn.preprocessing            import LabelEncoder
from sklearn.svm                      import LinearSVC
from sklearn.model_selection          import cross_val_score

import config

logger = logging.getLogger(__name__)

# ── Internal lemmatiser (shared between training and prediction) ───────────────

_lemmatizer = WordNetLemmatizer()

def _nltk_pos_to_wn(tag: str) -> str:
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)

def _lemmatize_text(text: str) -> str:
    """
    Lowercase, tokenise, POS-tag, and lemmatise *text*.
    Reduces vocabulary size so "searching"/"searched"/"searches" all
    map to the same feature "search".
    """
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    tokens   = word_tokenize(text)
    pos_tags = pos_tag(tokens)
    lemmas   = [_lemmatizer.lemmatize(tok, _nltk_pos_to_wn(tag)) for tok, tag in pos_tags]
    return " ".join(lemmas)


class IntentClassifier:
    """
    Trains (or loads) a text-classification pipeline that maps a
    normalised user utterance to one of the intents defined in
    data/intents.json, together with a confidence score.
    """

    def __init__(self) -> None:
        self._pipeline : Optional[Pipeline]      = None
        self._encoder  : Optional[LabelEncoder]  = None
        self._intents  : Dict                    = {}
        self._trained  : bool                    = False

        os.makedirs(config.MODELS_DIR, exist_ok=True)
        self._load_intents()
        self._load_or_train()

    # ── public API ─────────────────────────────────────────────────────────────

    def predict(self, text: str) -> Tuple[str, float]:
        """
        Returns (intent_name, confidence) for *text*.
        Falls back to "unknown" when confidence is below the threshold.
        """
        if not self._trained:
            return "unknown", 0.0

        proba = self._get_proba(_lemmatize_text(text))
        confidence = float(np.max(proba))
        intent_idx = int(np.argmax(proba))
        intent     = self._encoder.inverse_transform([intent_idx])[0]

        if confidence < config.CONFIDENCE_THRESHOLD:
            return "unknown", confidence

        return intent, confidence

    def predict_top_n(self, text: str, n: int = 3) -> List[Tuple[str, float]]:
        """Return the top-n (intent, confidence) pairs."""
        if not self._trained:
            return [("unknown", 0.0)]

        proba   = self._get_proba(_lemmatize_text(text))   # already 1-D
        top_idx = np.argsort(proba)[::-1][:n]
        labels  = self._encoder.inverse_transform(top_idx)
        return [(label, float(proba[i])) for label, i in zip(labels, top_idx)]

    def retrain(self) -> None:
        """Force a re-training cycle."""
        self._load_intents()
        self._train()

    def get_intent_list(self) -> List[str]:
        return [intent["tag"] for intent in self._intents.get("intents", [])]

    # ── training ───────────────────────────────────────────────────────────────

    def _load_intents(self) -> None:
        if not os.path.isfile(config.INTENTS_FILE):
            logger.error("intents.json not found at %s", config.INTENTS_FILE)
            return
        with open(config.INTENTS_FILE, encoding="utf-8") as fh:
            self._intents = json.load(fh)
        logger.info("Loaded %d intents.", len(self._intents.get("intents", [])))

    def _load_or_train(self) -> None:
        """Load saved model if up-to-date, otherwise train from scratch."""
        if self._model_is_fresh():
            try:
                self._load_model()
                return
            except Exception as exc:
                logger.warning("Could not load saved model (%s); retraining.", exc)
        self._train()

    def _model_is_fresh(self) -> bool:
        if not os.path.isfile(config.MODEL_FILE):
            return False
        if not os.path.isfile(config.INTENTS_FILE):
            return False
        return os.path.getmtime(config.MODEL_FILE) >= os.path.getmtime(config.INTENTS_FILE)

    def _build_training_data(self) -> Tuple[List[str], List[str]]:
        texts, labels = [], []
        for intent in self._intents.get("intents", []):
            for pattern in intent.get("patterns", []):
                # Lemmatise every training pattern so features match prediction
                texts.append(_lemmatize_text(pattern))
                labels.append(intent["tag"])
        return texts, labels

    def _build_classifier(self):
        ctype = config.CLASSIFIER_TYPE.lower()
        if ctype == "svm":
            # Higher C → sharper boundaries; better for well-separated intents
            return LinearSVC(max_iter=3000, C=2.0, class_weight="balanced")
        if ctype == "naive_bayes":
            return MultinomialNB(alpha=0.05)
        if ctype == "logistic":
            return LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs",
                                      multi_class="auto", class_weight="balanced")
        raise ValueError(f"Unknown CLASSIFIER_TYPE: {config.CLASSIFIER_TYPE!r}")

    def _build_vectorizer(self) -> FeatureUnion:
        """
        Word 1-3 gram TF-IDF  +  char 3-5 gram TF-IDF combined via FeatureUnion.

        Word n-grams capture phrases like "what time is it".
        Char n-grams make the model robust to speech-recognition errors
        (e.g. "wether" still shares many trigrams with "weather").
        """
        word_tfidf = TfidfVectorizer(
            analyzer     = "word",
            ngram_range  = (1, 3),
            max_features = config.TFIDF_MAX_FEATURES,
            sublinear_tf = True,
            min_df       = 1,
        )
        char_tfidf = TfidfVectorizer(
            analyzer     = "char_wb",
            ngram_range  = (3, 5),
            max_features = config.TFIDF_MAX_FEATURES,
            sublinear_tf = True,
            min_df       = 1,
        )
        return FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])

    def _train(self) -> None:
        texts, labels = self._build_training_data()
        if not texts:
            logger.error("No training data found.")
            return

        self._encoder = LabelEncoder()
        y = self._encoder.fit_transform(labels)

        features = self._build_vectorizer()
        clf      = self._build_classifier()

        self._pipeline = Pipeline([("features", features), ("clf", clf)])
        self._pipeline.fit(texts, y)
        self._trained = True

        # Cross-validation accuracy report
        if len(set(labels)) > 1 and len(texts) >= 10:
            scores = cross_val_score(self._pipeline, texts, y, cv=min(5, len(texts)))
            logger.info("CV accuracy: %.2f ± %.2f", scores.mean(), scores.std())

        self._save_model()
        logger.info("Intent classifier trained on %d samples (%d classes).",
                    len(texts), len(self._encoder.classes_))

    # ── persistence ────────────────────────────────────────────────────────────

    def _save_model(self) -> None:
        payload = {"pipeline": self._pipeline, "encoder": self._encoder}
        with open(config.MODEL_FILE, "wb") as fh:
            pickle.dump(payload, fh)
        logger.info("Model saved to %s", config.MODEL_FILE)

    def _load_model(self) -> None:
        with open(config.MODEL_FILE, "rb") as fh:
            payload = pickle.load(fh)
        self._pipeline = payload["pipeline"]
        self._encoder  = payload["encoder"]
        self._trained  = True
        logger.info("Model loaded from %s", config.MODEL_FILE)

    # ── probability helper ─────────────────────────────────────────────────────

    def _get_proba(self, text: str) -> np.ndarray:
        """
        Returns a 1-D probability array over all classes.
        LinearSVC does not support predict_proba; we use decision_function
        converted via softmax instead.
        """
        clf = self._pipeline.named_steps["clf"]
        X   = self._pipeline.named_steps["features"].transform([text])

        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X)[0]

        # LinearSVC → decision_function → softmax
        scores = clf.decision_function(X)[0]
        if scores.ndim == 0:          # binary case returns scalar
            scores = np.array([scores, -scores])
        scores = scores - scores.max()
        exp    = np.exp(scores)
        return exp / exp.sum()
