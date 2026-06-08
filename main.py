"""
Voice Assistant — Main Entry Point
===================================
Run modes
---------
  python main.py            → Voice mode  (microphone input + TTS output)
  python main.py --text     → Text mode   (keyboard input + TTS output)
    python main.py --ui       → Desktop UI mode
  python main.py --train    → Re-train the intent classifier and exit
"""

import argparse
import logging
import re
import sys
import time
from collections import deque
from typing import Deque, Optional, Tuple

import config
from assistant.nlp_processor    import NLPProcessor
from assistant.intent_classifier import IntentClassifier
from assistant.speech_handler   import SpeechRecognitionHandler
from assistant.tts_handler      import TTSHandler
from assistant.command_executor import CommandExecutor

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt= "%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── VoiceAssistant ─────────────────────────────────────────────────────────────

class VoiceAssistant:
    """
    Orchestrates the full pipeline:
      Audio/Text input → NLP processing → Intent classification
      → Command execution → TTS output
    """

    def __init__(self, text_mode: bool = False) -> None:
        self._text_mode = text_mode
        self._running   = False
        self._history   : Deque[Tuple[str, str]] = deque(maxlen=config.MAX_HISTORY)

        logger.info("Initialising %s …", config.ASSISTANT_NAME)

        self._nlp        = NLPProcessor()
        self._classifier = IntentClassifier()
        self._executor   = CommandExecutor()
        self._tts        = TTSHandler()

        if not text_mode:
            self._sr = SpeechRecognitionHandler()

        logger.info("%s is ready.", config.ASSISTANT_NAME)

    # ── main loop ──────────────────────────────────────────────────────────────

    def run(self) -> None:
        self._running = True
        self._tts.speak(
            f"Hello! I'm {config.ASSISTANT_NAME}, your virtual assistant. "
            f"{'Speak' if not self._text_mode else 'Type'} a command to get started."
        )

        while self._running:
            try:
                raw_input = self._get_input()
            except KeyboardInterrupt:
                self._shutdown()
                break

            if raw_input is None:
                continue

            # Wake-word filter (optional)
            raw_input = self._extract_command_after_wake(raw_input)
            if raw_input is None:
                continue

            if not raw_input:
                continue

            response = self._process(raw_input)
            self._history.append((raw_input, response))
            self._tts.speak(response)

            # Terminate on farewell
            if self._is_farewell(response):
                self._shutdown()

    def _extract_command_after_wake(self, text: str) -> Optional[str]:
        """
        Return command text when wake-word intent is detected, otherwise None.
        Supports exact wake phrase, assistant name, and configured aliases.
        """
        if not config.WAKE_WORD:
            return text

        lowered = text.lower().strip()
        aliases = [a.strip().lower() for a in getattr(config, "WAKE_WORD_ALIASES", []) if a.strip()]

        candidates = [
            config.WAKE_WORD.lower().strip(),
            config.ASSISTANT_NAME.lower().strip(),
            *aliases,
        ]

        # 1) Greeting + wake token style: "hi nova ...", "hello google ...".
        greetings = {"hey", "hi", "hello", "yo", "ok", "okay"}
        tokens = lowered.split()
        if not tokens:
            return None

        token_candidates = {
            c for c in candidates
            if c and " " not in c
        }

        if tokens[0] in greetings and len(tokens) > 1 and tokens[1] in token_candidates:
            return " ".join(tokens[2:]).strip()

        # 2) Name-first style: "nova what's the time".
        if tokens[0] in token_candidates:
            return " ".join(tokens[1:]).strip()

        # 3) Direct phrase match anywhere in the utterance.
        for phrase in candidates:
            if not phrase:
                continue
            pattern = r"\b" + re.escape(phrase) + r"\b"
            if re.search(pattern, lowered):
                return re.sub(pattern, "", lowered, count=1).strip(" ,.!?")

        return None if getattr(config, "WAKE_WORD_REQUIRED", True) else lowered

    # ── processing pipeline ────────────────────────────────────────────────────

    def _process(self, text: str) -> str:
        features   = self._nlp.process(text)
        intent, conf = self._classifier.predict(features["cleaned"])

        logger.info(
            "Intent: %-20s  Confidence: %.2f  | %r",
            intent, conf, text,
        )

        # Enrich features with context
        features["intent"]     = intent
        features["confidence"] = conf
        features["history"]    = list(self._history)

        return self._executor.execute(intent, conf, features)

    # ── input helpers ──────────────────────────────────────────────────────────

    def _get_input(self) -> Optional[str]:
        if self._text_mode:
            return SpeechRecognitionHandler.text_input("You: ")
        return self._sr.listen_once()

    @staticmethod
    def _is_farewell(response: str) -> bool:
        farewell_words = {"goodbye", "bye", "farewell", "see you"}
        lower = response.lower()
        return any(word in lower for word in farewell_words)

    # ── shutdown ───────────────────────────────────────────────────────────────

    def _shutdown(self) -> None:
        self._running = False
        logger.info("Shutting down %s.", config.ASSISTANT_NAME)


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{config.ASSISTANT_NAME} — NLP Voice Assistant",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Use keyboard input instead of microphone",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch desktop UI",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Re-train the intent classifier and exit",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List available TTS voices and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_voices:
        tts = TTSHandler()
        tts.list_voices()
        return

    if args.train:
        logger.info("Training intent classifier …")
        clf = IntentClassifier()
        clf.retrain()
        logger.info("Training complete.")
        return

    if args.ui:
        from assistant.ui import NovaDesktopUI

        NovaDesktopUI().run()
        return

    assistant = VoiceAssistant(text_mode=args.text)
    assistant.run()


if __name__ == "__main__":
    main()
