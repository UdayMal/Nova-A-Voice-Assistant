"""
Configuration settings for the Voice Assistant.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

INTENTS_FILE   = os.path.join(DATA_DIR,   "intents.json")
RESPONSES_FILE = os.path.join(DATA_DIR,   "responses.json")
MODEL_FILE     = os.path.join(MODELS_DIR, "intent_model.pkl")

# ── Speech Recognition ─────────────────────────────────────────────────────────
SR_ENERGY_THRESHOLD   = 300          # Minimum audio energy to consider as speech
SR_DYNAMIC_ENERGY     = True         # Auto-adjust energy threshold
SR_PAUSE_THRESHOLD    = 1.1          # Slightly higher to avoid cutting phrases too early
SR_PHRASE_TIME_LIMIT  = 12           # Give users a bit more time to finish longer queries
SR_TIMEOUT            = 7            # More time to start speaking before timeout

# Supported recognition backends: "google" | "sphinx" (offline)
SR_BACKEND = "google"
# Primary locale for online speech recognition (Google Web Speech API)
SR_LANGUAGE = "en-IN"
# Tried in order if recognition with SR_LANGUAGE fails.
SR_FALLBACK_LANGUAGES = ["en-US"]

# ── Text-to-Speech ─────────────────────────────────────────────────────────────
TTS_ENGINE   = "pyttsx3"             # "pyttsx3" (offline) | "gtts" (online)
TTS_RATE     = 175                   # Words per minute (pyttsx3 only)
TTS_VOLUME   = 0.9                   # 0.0 – 1.0 (pyttsx3 only)
TTS_VOICE_ID = 0                     # 0 = first available system voice

# ── NLP ────────────────────────────────────────────────────────────────────────
SPACY_MODEL          = "en_core_web_sm"
NLTK_TOKENIZER       = "punkt"
NLTK_LEMMATIZER      = "wordnet"
NLTK_STOPWORDS_LANG  = "english"

# ── Intent Classifier ─────────────────────────────────────────────────────────
CLASSIFIER_TYPE      = "svm"         # "svm" | "naive_bayes" | "logistic"
TFIDF_MAX_FEATURES   = 5000
TFIDF_NGRAM_RANGE    = (1, 2)
CONFIDENCE_THRESHOLD = 0.20          # Below this → fallback response (softmax over 16 classes; char+word features raise scores vs word-only)

# ── Assistant personality ──────────────────────────────────────────────────────
ASSISTANT_NAME  = "Nova"
WAKE_WORD       = "hey nova"         # Optional wake-word (leave "" to disable)
# Alternate words/phrases often produced by ASR for the wake word/name.
WAKE_WORD_ALIASES = ["google", "innova"]
# If True, commands without wake-word are ignored.
# If False, wake-word acts as preferred trigger but not mandatory.
WAKE_WORD_REQUIRED = False
MAX_HISTORY     = 10                 # Number of conversation turns to remember

# ── Weather API ───────────────────────────────────────────────────────────────
# Uses Open-Meteo (no API key required).
WEATHER_ENABLED = True
WEATHER_UNITS   = "celsius"         # "celsius" | "fahrenheit"
WEATHER_TIMEOUT = 8                  # HTTP timeout in seconds

# ── Knowledge answers (search intent) ────────────────────────────────────────
SEARCH_OPEN_BROWSER_FALLBACK = False # Open browser only when no direct answer
FACT_ANSWER_MAX_CHARS        = 420   # Keep spoken summaries concise

# ── SerpAPI (Google Search) ────────────────────────────────────────────────────
# Free tier: 100 searches/month. Sign up at https://serpapi.com/
# Leave empty to skip SerpAPI (DuckDuckGo will be used as fallback instead).
SERP_API_ENABLED = True             # Set to True after adding API key
SERP_API_KEY = "18b0318e7df16abcb52b51399eadf561ed9be70e9a61866f41c4739e13d0e229"                    # Paste your SerpAPI key here
SERP_API_TIMEOUT = 8                 # HTTP timeout in seconds
