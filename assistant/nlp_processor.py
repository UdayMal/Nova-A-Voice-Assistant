"""
NLP Processor — combines NLTK and SpaCy to clean, tokenise, lemmatise,
extract named entities, and analyse sentiment from raw user text.
"""

import re
import logging
from typing import Dict, List, Any

import nltk
import spacy
from nltk.corpus   import stopwords, wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem     import WordNetLemmatizer, PorterStemmer
from nltk.tag      import pos_tag
from nltk.sentiment import SentimentIntensityAnalyzer

import config

logger = logging.getLogger(__name__)


# ── NLTK resource bootstrap ────────────────────────────────────────────────────

def _ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt",             "punkt"),
        ("tokenizers/punkt_tab",         "punkt_tab"),
        ("corpora/stopwords",            "stopwords"),
        ("corpora/wordnet",              "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("sentiment/vader_lexicon",      "vader_lexicon"),
        ("corpora/omw-1.4",              "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", package)
            nltk.download(package, quiet=True)


_ensure_nltk_resources()


# ── Helper: NLTK POS → WordNet POS ────────────────────────────────────────────

def _nltk_pos_to_wordnet(tag: str) -> str:
    mapping = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}
    return mapping.get(tag[0], wordnet.NOUN)


# ── NLPProcessor ──────────────────────────────────────────────────────────────

class NLPProcessor:
    """
    Provides text-cleaning, tokenisation, lemmatisation, POS-tagging,
    named-entity recognition (SpaCy), and VADER sentiment analysis.
    """

    def __init__(self) -> None:
        self._lemmatizer = WordNetLemmatizer()
        self._stemmer    = PorterStemmer()
        self._stop_words = set(stopwords.words(config.NLTK_STOPWORDS_LANG))
        self._sia        = SentimentIntensityAnalyzer()

        try:
            self._nlp = spacy.load(config.SPACY_MODEL)
            logger.info("SpaCy model '%s' loaded.", config.SPACY_MODEL)
        except OSError:
            logger.warning(
                "SpaCy model '%s' not found. Run: python -m spacy download %s",
                config.SPACY_MODEL, config.SPACY_MODEL,
            )
            self._nlp = None

    # ── public API ─────────────────────────────────────────────────────────────

    def process(self, text: str) -> Dict[str, Any]:
        """
        Full NLP pipeline. Returns a dict with all extracted features used
        downstream by the intent classifier and command executor.
        """
        cleaned   = self.clean_text(text)
        tokens    = self.tokenize(cleaned)
        pos_tags  = pos_tag(tokens)
        lemmas    = self.lemmatize(tokens, pos_tags)
        filtered  = [t for t in lemmas if t not in self._stop_words]
        entities  = self.extract_entities(text)
        sentiment = self.analyze_sentiment(text)
        keywords  = self._extract_keywords(tokens, pos_tags)

        return {
            "original":   text,
            "cleaned":    cleaned,
            "tokens":     tokens,
            "pos_tags":   pos_tags,
            "lemmas":     lemmas,
            "filtered":   filtered,
            "entities":   entities,
            "sentiment":  sentiment,
            "keywords":   keywords,
            "sentences":  sent_tokenize(text),
        }

    def clean_text(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s'.,!?-]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def tokenize(self, text: str) -> List[str]:
        return word_tokenize(text)

    def lemmatize(self, tokens: List[str], pos_tags: List[tuple]) -> List[str]:
        return [
            self._lemmatizer.lemmatize(tok, _nltk_pos_to_wordnet(tag))
            for tok, tag in pos_tags
        ]

    def stem(self, tokens: List[str]) -> List[str]:
        return [self._stemmer.stem(t) for t in tokens]

    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        if self._nlp is None:
            return []
        doc = self._nlp(text)
        return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]

    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        scores = self._sia.polarity_scores(text)
        label  = (
            "positive" if scores["compound"] >= 0.05 else
            "negative" if scores["compound"] <= -0.05 else
            "neutral"
        )
        return {**scores, "label": label}

    def extract_noun_chunks(self, text: str) -> List[str]:
        if self._nlp is None:
            return []
        return [chunk.text for chunk in self._nlp(text).noun_chunks]

    def get_dependency_parse(self, text: str) -> List[Dict[str, str]]:
        if self._nlp is None:
            return []
        doc = self._nlp(text)
        return [
            {"token": tok.text, "dep": tok.dep_, "head": tok.head.text}
            for tok in doc
        ]

    # ── private helpers ────────────────────────────────────────────────────────

    def _extract_keywords(
        self, tokens: List[str], pos_tags: List[tuple]
    ) -> List[str]:
        wanted_tags = {"NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
        return [
            tok for tok, tag in pos_tags
            if tag in wanted_tags and tok not in self._stop_words
        ]
