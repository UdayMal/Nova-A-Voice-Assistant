"""
Text-to-Speech (TTS) Handler.

Supports two engines selectable via config.TTS_ENGINE:
  • "pyttsx3" — fully offline, uses system voices (default)
  • "gtts"    — Google Text-to-Speech (requires internet); saves MP3 then plays it
"""

import logging
import os
import tempfile
import threading
from typing import Optional

import config

logger = logging.getLogger(__name__)


class TTSHandler:
    """Converts text strings to spoken audio."""

    def __init__(self) -> None:
        self._engine_name = config.TTS_ENGINE.lower()
        self._engine      = None
        self._lock        = threading.Lock()
        self._init_engine()

    # ── initialisation ─────────────────────────────────────────────────────────

    def _init_engine(self) -> None:
        if self._engine_name == "pyttsx3":
            self._init_pyttsx3()
        elif self._engine_name == "gtts":
            logger.info("Using gTTS engine (online).")
        else:
            raise ValueError(f"Unknown TTS_ENGINE: {self._engine_name!r}")

    def _init_pyttsx3(self) -> None:
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate",   config.TTS_RATE)
            self._engine.setProperty("volume", config.TTS_VOLUME)

            voices = self._engine.getProperty("voices")
            if voices and config.TTS_VOICE_ID < len(voices):
                self._engine.setProperty("voice", voices[config.TTS_VOICE_ID].id)

            logger.info(
                "pyttsx3 TTS initialised (rate=%d, volume=%.1f, voice_idx=%d).",
                config.TTS_RATE, config.TTS_VOLUME, config.TTS_VOICE_ID,
            )
        except ImportError:
            logger.error("pyttsx3 not installed. Run: pip install pyttsx3")
            self._engine = None

    # ── public API ─────────────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """Speak *text* synchronously (blocks until audio finishes)."""
        if not text or not text.strip():
            return
        logger.info("Speaking: %r", text)
        print(f"\n[{config.ASSISTANT_NAME}]: {text}\n")

        with self._lock:
            if self._engine_name == "pyttsx3":
                self._speak_pyttsx3(text)
            else:
                self._speak_gtts(text)

    def speak_async(self, text: str) -> threading.Thread:
        """Speak *text* in a daemon thread; returns the thread."""
        t = threading.Thread(target=self.speak, args=(text,), daemon=True)
        t.start()
        return t

    def list_voices(self) -> None:
        """Print all available voices (pyttsx3 only)."""
        if self._engine_name != "pyttsx3" or self._engine is None:
            print("Voice listing is only available with the pyttsx3 engine.")
            return
        for idx, voice in enumerate(self._engine.getProperty("voices")):
            print(f"  [{idx}] {voice.name}  ({voice.id})")

    def set_voice(self, voice_id: int) -> None:
        """Switch to a different voice by index (pyttsx3 only)."""
        if self._engine_name != "pyttsx3" or self._engine is None:
            return
        voices = self._engine.getProperty("voices")
        if 0 <= voice_id < len(voices):
            self._engine.setProperty("voice", voices[voice_id].id)
            logger.info("Voice changed to index %d.", voice_id)

    # ── engine implementations ─────────────────────────────────────────────────

    def _speak_pyttsx3(self, text: str) -> None:
        if self._engine is None:
            return
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as exc:
            logger.error("pyttsx3 speak error: %s", exc)

    def _speak_gtts(self, text: str) -> None:
        try:
            from gtts import gTTS
            import pygame

            tts = gTTS(text=text, lang="en", slow=False)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
                tmp_path = fp.name
            tts.save(tmp_path)

            pygame.mixer.init()
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)

            pygame.mixer.quit()
            os.unlink(tmp_path)
        except ImportError as exc:
            logger.error("Missing dependency for gTTS: %s", exc)
        except Exception as exc:
            logger.error("gTTS speak error: %s", exc)
