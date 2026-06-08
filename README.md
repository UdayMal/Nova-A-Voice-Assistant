# Nova — NLP Voice Assistant

Nova is a desktop voice-and-text assistant built with **NLTK**, **SpaCy**, **scikit-learn**, and **SpeechRecognition**. It understands natural language, answers in chat, speaks responses aloud, and can handle practical requests like weather, drafting, planning, recommendations, jokes, and simple reasoning.

---

## Features

| Capability | Technology |
|---|---|
| Speech-to-text input | `SpeechRecognition` (Google / CMU Sphinx) |
| Text-to-speech output | `pyttsx3` (offline) or `gTTS` (online) |
| Tokenisation & lemmatisation | NLTK |
| Named-entity recognition | SpaCy (`en_core_web_sm`) |
| Sentiment analysis | NLTK VADER |
| Intent classification | TF-IDF + LinearSVC (scikit-learn) |
| Task execution | Web search, app launch, time/date, weather, drafting, planning, creative prompts, jokes |
| Conversation memory | JSON-based user memory for name and recommendation context |
| UI mode | Desktop bubble chat interface with theme switching |

---

## Project Structure

```
Voice Assistant/
├── main.py                         # Entry point
├── config.py                       # All tunable settings
├── requirements.txt
├── assistant/
│   ├── __init__.py
│   ├── nlp_processor.py            # NLTK + SpaCy pipeline
│   ├── intent_classifier.py        # TF-IDF + SVM classifier
│   ├── speech_handler.py           # Microphone input
│   ├── tts_handler.py              # Spoken output
│   └── command_executor.py         # Intent → action → response
├── data/
│   ├── intents.json                # Training utterances per intent
│   ├── responses.json              # Randomised response pool
│   └── user_memory.json            # Saved user name and recommendation context
└── models/
    └── intent_model.pkl            # Auto-generated trained model
```

---

## Setup

### 1. Create & activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **PyAudio on Windows** — if `pip install PyAudio` fails, download the
> matching wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
> and install it with `pip install <wheel_file>.whl`.

### 3. Download the SpaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 4. (Optional) Download NLTK data manually

NLTK resources are downloaded automatically on first run, but you can
pre-fetch them:

```python
import nltk
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")
nltk.download("vader_lexicon")
```

---

## Running the Assistant

### Voice mode (microphone)

```bash
python main.py
```

### Text mode (keyboard — useful for testing without a mic)

```bash
python main.py --text
```

### Desktop UI mode

```bash
python main.py --ui
```

### Re-train the intent classifier

```bash
python main.py --train
```

### List available TTS voices

```bash
python main.py --list-voices
```

---

## Configuration

All settings live in `config.py`:

| Variable | Default | Description |
|---|---|---|
| `ASSISTANT_NAME` | `"Nova"` | Display name |
| `WAKE_WORD` | `"hey nova"` | Wake-word (set `""` to disable) |
| `SR_BACKEND` | `"google"` | `"google"` or `"sphinx"` (offline) |
| `TTS_ENGINE` | `"pyttsx3"` | `"pyttsx3"` or `"gtts"` |
| `TTS_RATE` | `175` | Words per minute |
| `CLASSIFIER_TYPE` | `"svm"` | `"svm"`, `"naive_bayes"`, `"logistic"` |
| `CONFIDENCE_THRESHOLD` | `0.45` | Below this value → unknown intent |
| `SPACY_MODEL` | `"en_core_web_sm"` | SpaCy model to use |

---

## Adding New Intents

1. Open `data/intents.json` and add a new object to the `"intents"` array:

```json
{
  "tag": "my_new_intent",
  "patterns": [
    "trigger phrase one",
    "another example utterance"
  ]
}
```

2. Add a handler in `assistant/command_executor.py`:

```python
def handle_my_new_intent(self, features: Dict) -> str:
    return "This is my new intent response!"
```

3. Register it in the `_handlers` dict inside `CommandExecutor.__init__`.

4. Retrain: `python main.py --train`

---

## Supported Intents

| Intent | Example utterance |
|---|---|
| `greeting` | "Hello", "Hey there" |
| `farewell` | "Goodbye", "See you later" |
| `time` | "What time is it?" |
| `date` | "What's today's date?" |
| `weather` | "What's the weather like?" |
| `search` | "Search for Python tutorials" |
| `open_app` | "Open Notepad", "Launch calculator" |
| `music` | "Play some music" |
| `joke` | "Tell me a joke" |
| `help` | "What can you do?" |
| `name` | "What's your name?" |
| `reminder` | "Remind me at 3 PM" |
| `calculation` | "What is 15 times 4?" |
| `math` | "Explain this theorem" or other math concept questions |
| `news` | "What's in the news?" |
| `set_timer` | "Set a timer for 5 minutes" |
| `compliment` | "You're amazing!" |
| `drafting` | "Write a professional email requesting leave" |
| `creative` | "Give me a motivational speech in the style of a movie hero" |
| `utility` | "Create a workout plan for weight loss" |
| `recommendation` | "Recommend a movie for a rainy day" |
| `planning` | "Plan a 5 day trip to Jaipur" |

---

## NLP Pipeline

```
Raw speech / text
        │
        ▼
  SpeechRecognitionHandler          ← converts audio → text
        │
        ▼
     NLPProcessor
   ┌─────────────────────────────┐
   │  clean_text()               │  lowercase, strip noise
   │  tokenize()       (NLTK)    │  word_tokenize
   │  pos_tag()        (NLTK)    │  POS tagging
   │  lemmatize()      (NLTK)    │  WordNetLemmatizer
   │  extract_entities (SpaCy)   │  NER (persons, places, …)
   │  analyze_sentiment(NLTK)    │  VADER compound score
   │  extract_keywords()         │  nouns + verbs
   └─────────────────────────────┘
        │
        ▼
  IntentClassifier
   TF-IDF (1-2 gram) → LinearSVC → softmax confidence
        │
        ▼
  CommandExecutor
   intent + NLP features → action → response string
        │
        ▼
     TTSHandler                     ← speaks the response
```

  ---

  ## Behavior Highlights

  - Live weather uses geocoding and forecast lookup, including "my city" and "near me" style requests.
  - Memory keeps the last saved user name and recent recommendation context so follow-up replies can stay personal.
  - Logic questions such as numeric sequences and classic riddles are handled directly instead of falling back to search.
  - Common programming and explanation prompts can be answered in chat, including coding examples and concept comparisons.
  - The desktop UI uses chat bubbles and does not display an intent badge.

---

## Screenshots

![ui](images/image.png)
*1. Voice Assistant's UI*

![working-1](images/image-7.png)

![working-2](images/image-1.png)

![working-3](images/image-3.png)

![working-4](images/image-5.png)

![alt text](images/image-6.png)

*2. Nova Answering Different Types of Questions*