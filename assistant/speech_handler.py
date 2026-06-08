"""
Speech Recognition Handler.

Wraps the `speech_recognition` library to capture audio from the
microphone and convert it to text using the configured backend
(Google Web Speech API by default; CMU Sphinx for offline use).
"""

import logging
import queue
import re
import threading
from typing import Callable, List, Optional

import speech_recognition as sr

import config

logger = logging.getLogger(__name__)


class SpeechRecognitionHandler:
    """
    Provides both blocking (listen_once) and background
    (start_listening / stop_listening) speech recognition modes.
    """

    def __init__(self) -> None:
        self._recognizer = sr.Recognizer()
        self._microphone = sr.Microphone()
        self._bg_thread  : Optional[threading.Thread] = None
        self._stop_event : threading.Event             = threading.Event()
        self._result_queue: queue.Queue                = queue.Queue()

        self._configure_recognizer()
        self._calibrate_ambient_noise()

    # ── configuration ──────────────────────────────────────────────────────────

    def _configure_recognizer(self) -> None:
        self._recognizer.energy_threshold         = config.SR_ENERGY_THRESHOLD
        self._recognizer.dynamic_energy_threshold = config.SR_DYNAMIC_ENERGY
        self._recognizer.pause_threshold          = config.SR_PAUSE_THRESHOLD

    def _calibrate_ambient_noise(self, duration: float = 1.5) -> None:
        logger.info("Calibrating microphone for ambient noise …")
        try:
            with self._microphone as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=duration)
            logger.info(
                "Energy threshold set to %.0f", self._recognizer.energy_threshold
            )
        except Exception as exc:
            logger.warning("Calibration failed: %s", exc)

    # ── single-shot capture ────────────────────────────────────────────────────

    def listen_once(self) -> Optional[str]:
        """
        Block until the user speaks a phrase (or timeout expires).
        Returns the recognised text, or None on failure.
        """
        logger.info("Listening …")
        try:
            with self._microphone as source:
                audio = self._recognizer.listen(
                    source,
                    timeout           = config.SR_TIMEOUT,
                    phrase_time_limit = config.SR_PHRASE_TIME_LIMIT,
                )
            return self._transcribe(audio)
        except sr.WaitTimeoutError:
            logger.debug("No speech detected within timeout.")
            return None
        except Exception as exc:
            logger.error("Microphone error: %s", exc)
            return None

    def listen_for_wake_word(self, wake_word: str) -> bool:
        """
        Listen once and return True when *wake_word* is detected.
        Case-insensitive substring match.
        """
        text = self.listen_once()
        if text and wake_word.lower() in text.lower():
            logger.info("Wake word '%s' detected.", wake_word)
            return True
        return False

    # ── background continuous listening ───────────────────────────────────────

    def start_listening(self, callback: Callable[[str], None]) -> None:
        """
        Start a background thread that calls *callback(text)* for every
        recognised utterance.
        """
        if self._bg_thread and self._bg_thread.is_alive():
            logger.warning("Background listener already running.")
            return
        self._stop_event.clear()
        self._bg_thread = threading.Thread(
            target=self._background_loop,
            args=(callback,),
            daemon=True,
            name="SpeechRecognizerBG",
        )
        self._bg_thread.start()
        logger.info("Background speech recognition started.")

    def stop_listening(self) -> None:
        self._stop_event.set()
        if self._bg_thread:
            self._bg_thread.join(timeout=3)
        logger.info("Background speech recognition stopped.")

    def _background_loop(self, callback: Callable[[str], None]) -> None:
        while not self._stop_event.is_set():
            text = self.listen_once()
            if text:
                try:
                    callback(text)
                except Exception as exc:
                    logger.error("Callback error: %s", exc)

    # ── transcription ──────────────────────────────────────────────────────────

    def _transcribe(self, audio: sr.AudioData) -> Optional[str]:
        backend = config.SR_BACKEND.lower()
        try:
            if backend == "google":
                text = self._transcribe_google_with_fallback(audio)
            elif backend == "sphinx":
                text = self._recognizer.recognize_sphinx(audio)
            else:
                raise ValueError(f"Unknown SR_BACKEND: {backend!r}")
            normalized = self._normalize_asr_text(text)
            if normalized != text:
                logger.info("Recognised: %r -> normalized: %r", text, normalized)
            else:
                logger.info("Recognised: %r", text)
            return normalized
        except sr.UnknownValueError:
            logger.debug("Speech not understood.")
        except sr.RequestError as exc:
            logger.error("Recognition service error: %s", exc)
        except Exception as exc:
            logger.error("Transcription error: %s", exc)
        return None

    def _transcribe_google_with_fallback(self, audio: sr.AudioData) -> str:
        """
        Try Google recognition using preferred locale first, then fallbacks.
        Raises UnknownValueError when all attempts fail to understand speech.
        """
        primary = str(getattr(config, "SR_LANGUAGE", "en-US")).strip() or "en-US"
        fallbacks = [
            str(lang).strip()
            for lang in getattr(config, "SR_FALLBACK_LANGUAGES", [])
            if str(lang).strip()
        ]
        languages: List[str] = [primary, *[lang for lang in fallbacks if lang != primary]]

        last_unknown: Optional[sr.UnknownValueError] = None
        for language in languages:
            try:
                text = self._recognizer.recognize_google(audio, language=language)
                if language != primary:
                    logger.info("Recognised speech using fallback locale: %s", language)
                return text
            except sr.UnknownValueError as exc:
                last_unknown = exc
                continue

        if last_unknown:
            raise last_unknown
        raise sr.UnknownValueError()

    @staticmethod
    def _normalize_asr_text(text: str) -> str:
        """
        Light ASR normalization for common mishears before intent/NLP processing.
        Kept intentionally conservative to avoid rewriting valid commands.
        """
        normalized = text.strip()
        lowered = normalized.lower()

        # Common shorthand / letter-spelled variants.
        normalized = re.sub(r"\bh\s*r\s*u\b", "how are you", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bc\s*e\s*o\b", "ceo", normalized, flags=re.IGNORECASE)

        # Map greeting-like "whatsapp" mishear to "what's up".
        # Avoid rewriting when user likely means the app.
        app_context = ("open", "launch", "send", "message", "install")
        if "whatsapp" in lowered and not any(word in lowered for word in app_context):
            if re.fullmatch(r"(?:hi|hey|hello)?\s*(?:i\s+know\s+)?whatsapp\s*", lowered):
                normalized = re.sub(r"\bwhatsapp\b", "what's up", normalized, flags=re.IGNORECASE)

        # Convert common truncated "latest" requests into explicit news intent text.
        latest_fragments = {
            "latest",
            "about latest",
            "the latest",
            "can you tell me the latest",
            "tell me the latest",
        }
        if lowered in latest_fragments:
            normalized = "latest news"

        # ASR sometimes hallucinates a language token at the beginning,
        # e.g. "bengali latest tech news" when user said "tell me latest tech news".
        normalized = re.sub(
            r"^(?:bengali|hindi|tamil|telugu|kannada|marathi|gujarati|malayalam|punjabi|urdu)\s+(latest\b.+\bnews)\s*$",
            r"\1",
            normalized,
            flags=re.IGNORECASE,
        )

        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    # ── text-input fallback ────────────────────────────────────────────────────

    @staticmethod
    def text_input(prompt: str = "You: ") -> Optional[str]:
        """
        Read a line of text from stdin.  Useful for testing without a mic.
        Returns None when the user sends EOF or types 'exit'/'quit'.
        """
        try:
            text = input(prompt).strip()
            return None if text.lower() in {"exit", "quit", ""} else text
        except (EOFError, KeyboardInterrupt):
            return None
