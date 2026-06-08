"""
Desktop UI for Nova voice assistant.

Provides a modern chat-like interface with:
- Distinct message bubbles for user and assistant
- Text input and send button
- One-shot microphone capture
- Light/dark mode toggle
- Optional text-to-speech playback
- Source buttons for news replies when links are available
"""

from __future__ import annotations

import datetime
import threading
import webbrowser
from collections import deque
from typing import Any, Deque, Optional, Tuple

import customtkinter as ctk

import config
from assistant.command_executor import CommandExecutor
from assistant.intent_classifier import IntentClassifier
from assistant.nlp_processor import NLPProcessor
from assistant.speech_handler import SpeechRecognitionHandler
from assistant.tts_handler import TTSHandler


class NovaDesktopUI:
    def __init__(self) -> None:
        self._theme_mode = "light"
        ctk.set_appearance_mode(self._theme_mode)
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title(f"{config.ASSISTANT_NAME} Assistant")
        self.root.geometry("1120x740")
        self.root.minsize(980, 640)

        self._history: Deque[Tuple[str, str]] = deque(maxlen=config.MAX_HISTORY)
        self._messages: list[dict[str, Any]] = []
        self._speech: Optional[SpeechRecognitionHandler] = None

        self._nlp = NLPProcessor()
        self._classifier = IntentClassifier()
        self._executor = CommandExecutor()
        self._tts = TTSHandler()

        self._themes = {
            "light": {
                "app_bg": "#F4F7FB",
                "main_bg": "#F4F7FB",
                "sidebar_bg": "#0E1A2A",
                "sidebar_text": "#EAF2FF",
                "muted_text": "#9DB3CC",
                "panel_border": "#D9E3EE",
                "heading": "#14304B",
                "badge_bg": "#DCEBFB",
                "badge_text": "#163A5E",
                "user_bubble": "#0F766E",
                "user_text": "#F4FFFD",
                "assistant_bubble": "#FFFFFF",
                "assistant_text": "#13293D",
                "assistant_border": "#D7E2EE",
                "entry_bg": "#FFFFFF",
                "entry_border": "#C7D8EB",
                "entry_text": "#10253A",
                "listen_bg": "#2B78E4",
                "listen_hover": "#1F5AA9",
                "send_bg": "#117864",
                "send_hover": "#0C5A4C",
                "secondary_btn": "#1E2C3D",
                "secondary_hover": "#182435",
                "secondary_border": "#3C5775",
                "source_bg": "#E7F0FB",
                "source_hover": "#D2E3F8",
                "source_text": "#19466F",
            },
            "dark": {
                "app_bg": "#09111C",
                "main_bg": "#0C1623",
                "sidebar_bg": "#06101B",
                "sidebar_text": "#F2F7FF",
                "muted_text": "#99ACC6",
                "panel_border": "#203246",
                "heading": "#E6F0FB",
                "badge_bg": "#18314A",
                "badge_text": "#D7E8FB",
                "user_bubble": "#0B8F83",
                "user_text": "#F3FFFC",
                "assistant_bubble": "#132131",
                "assistant_text": "#E8F0FA",
                "assistant_border": "#22354A",
                "entry_bg": "#122131",
                "entry_border": "#29415A",
                "entry_text": "#E7EEF8",
                "listen_bg": "#2563EB",
                "listen_hover": "#1D4ED8",
                "send_bg": "#0F8A72",
                "send_hover": "#0A6957",
                "secondary_btn": "#122031",
                "secondary_hover": "#182A3E",
                "secondary_border": "#324B64",
                "source_bg": "#19324B",
                "source_hover": "#214464",
                "source_text": "#D8EAFD",
            },
        }

        self._build_layout()
        self._apply_theme()
        self._append_assistant(
            f"Hello! I am {config.ASSISTANT_NAME}. Ask me anything or use the mic button."
        )

    def _palette(self) -> dict[str, str]:
        return self._themes[self._theme_mode]

    def _build_layout(self) -> None:
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(self.root, width=280, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        self.main = ctk.CTkFrame(self.root, corner_radius=0)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)

        self._build_sidebar()
        self._build_main_area()

    def _build_sidebar(self) -> None:
        self.title_label = ctk.CTkLabel(
            self.sidebar,
            text=f"{config.ASSISTANT_NAME}",
            font=ctk.CTkFont(size=30, weight="bold"),
        )
        self.title_label.pack(padx=24, pady=(28, 6), anchor="w")

        self.subtitle_label = ctk.CTkLabel(
            self.sidebar,
            text="NLP Voice Assistant",
            font=ctk.CTkFont(size=14),
        )
        self.subtitle_label.pack(padx=24, pady=(0, 18), anchor="w")

        self.status_label = ctk.CTkLabel(
            self.sidebar,
            text="Status: Ready",
            font=ctk.CTkFont(size=13),
        )
        self.status_label.pack(padx=24, pady=(0, 20), anchor="w")

        self.listen_btn = ctk.CTkButton(
            self.sidebar,
            text="🎤 Listen Once",
            height=42,
            command=self._listen_once,
        )
        self.listen_btn.pack(padx=24, pady=8, fill="x")

        self.clear_btn = ctk.CTkButton(
            self.sidebar,
            text="Clear Chat",
            height=40,
            border_width=1,
            command=self._clear_chat,
        )
        self.clear_btn.pack(padx=24, pady=8, fill="x")

        self.theme_switch = ctk.CTkSwitch(
            self.sidebar,
            text="Dark mode",
            command=self._toggle_theme,
        )
        self.theme_switch.pack(padx=24, pady=(12, 0), anchor="w")

        self.speak_switch = ctk.CTkSwitch(
            self.sidebar,
            text="Speak responses",
        )
        self.speak_switch.select()
        self.speak_switch.pack(padx=24, pady=(10, 0), anchor="w")

        self.hint_label = ctk.CTkLabel(
            self.sidebar,
            text="Tip: Press Enter to send",
            font=ctk.CTkFont(size=12),
        )
        self.hint_label.pack(padx=24, pady=(20, 0), anchor="w")

    def _build_main_area(self) -> None:
        self.header = ctk.CTkFrame(self.main, fg_color="transparent")
        self.header.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 12))
        self.header.grid_columnconfigure(0, weight=1)

        self.heading_label = ctk.CTkLabel(
            self.header,
            text="Conversation",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        self.heading_label.grid(row=0, column=0, sticky="w")

        self.chat_frame = ctk.CTkScrollableFrame(
            self.main,
            corner_radius=14,
            border_width=1,
        )
        self.chat_frame.grid(row=1, column=0, sticky="nsew", padx=22, pady=(0, 12))
        self.chat_frame.grid_columnconfigure(0, weight=1)

        self.composer = ctk.CTkFrame(self.main, fg_color="transparent")
        self.composer.grid(row=2, column=0, sticky="ew", padx=22, pady=(0, 20))
        self.composer.grid_columnconfigure(0, weight=1)

        self.input_entry = ctk.CTkEntry(
            self.composer,
            placeholder_text="Ask Nova anything...",
            height=44,
            corner_radius=12,
        )
        self.input_entry.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.input_entry.bind("<Return>", self._on_send)

        self.send_btn = ctk.CTkButton(
            self.composer,
            text="➜ Send",
            width=110,
            height=44,
            command=self._on_send,
        )
        self.send_btn.grid(row=0, column=1)

    def _bubble_padx(self, is_user: bool, extra_offset: int = 0) -> tuple[int, int]:
        base = 120 + max(0, extra_offset)
        return (base, 0) if is_user else (0, base)

    def _apply_theme(self) -> None:
        palette = self._palette()
        ctk.set_appearance_mode(self._theme_mode)
        self.root.configure(fg_color=palette["app_bg"])
        self.sidebar.configure(fg_color=palette["sidebar_bg"])
        self.main.configure(fg_color=palette["main_bg"])
        self.header.configure(fg_color=palette["main_bg"])
        self.composer.configure(fg_color=palette["main_bg"])

        self.title_label.configure(text_color=palette["sidebar_text"])
        self.subtitle_label.configure(text_color=palette["muted_text"])
        self.status_label.configure(text_color=palette["muted_text"])
        self.hint_label.configure(text_color=palette["muted_text"])
        self.heading_label.configure(text_color=palette["heading"])
        self.listen_btn.configure(fg_color=palette["listen_bg"], hover_color=palette["listen_hover"])
        self.clear_btn.configure(
            fg_color=palette["secondary_btn"],
            hover_color=palette["secondary_hover"],
            border_color=palette["secondary_border"],
        )
        self.send_btn.configure(fg_color=palette["send_bg"], hover_color=palette["send_hover"])
        self.theme_switch.configure(progress_color=palette["listen_bg"], text_color=palette["sidebar_text"])
        self.speak_switch.configure(progress_color=palette["listen_bg"], text_color=palette["sidebar_text"])
        self.input_entry.configure(
            fg_color=palette["entry_bg"],
            border_color=palette["entry_border"],
            text_color=palette["entry_text"],
        )
        self.chat_frame.configure(fg_color=palette["main_bg"], border_color=palette["panel_border"])
        self._render_messages()

    def _toggle_theme(self) -> None:
        self._theme_mode = "dark" if self.theme_switch.get() == 1 else "light"
        self._apply_theme()

    def _append_message(
        self,
        role: str,
        text: str,
        sources: Optional[list[dict[str, str]]] = None,
    ) -> None:
        self._messages.append(
            {
                "role": role,
                "text": text,
                "timestamp": datetime.datetime.now().strftime("%H:%M"),
                "sources": list(sources or []),
            }
        )
        self._render_messages(animate_last=True)

    def _render_messages(self, animate_last: bool = False) -> None:
        palette = self._palette()
        last_bubble = None
        last_is_user = False

        for child in self.chat_frame.winfo_children():
            child.destroy()

        for idx, message in enumerate(self._messages):
            role = message["role"]
            is_user = role == "You"

            row = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
            row.grid(row=idx, column=0, sticky="ew", pady=(0, 14), padx=4)
            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=1)

            bubble = ctk.CTkFrame(
                row,
                corner_radius=18,
                fg_color=palette["user_bubble"] if is_user else palette["assistant_bubble"],
                border_width=0 if is_user else 1,
                border_color=palette["assistant_border"],
            )
            bubble.grid(
                row=0,
                column=1 if is_user else 0,
                sticky="e" if is_user else "w",
                padx=self._bubble_padx(is_user),
            )

            if animate_last and idx == len(self._messages) - 1:
                last_bubble = bubble
                last_is_user = is_user

            meta_label = ctk.CTkLabel(
                bubble,
                text=f"{role} • {message['timestamp']}",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=palette["user_text"] if is_user else palette["muted_text"],
            )
            meta_label.pack(anchor="w", padx=14, pady=(10, 4))

            body_label = ctk.CTkLabel(
                bubble,
                text=message["text"],
                justify="left",
                wraplength=520,
                font=ctk.CTkFont(size=14),
                text_color=palette["user_text"] if is_user else palette["assistant_text"],
            )
            body_label.pack(anchor="w", padx=14, pady=(0, 12))

            sources = message.get("sources") or []
            if not is_user and sources:
                source_row = ctk.CTkFrame(bubble, fg_color="transparent")
                source_row.pack(anchor="w", padx=12, pady=(0, 12))
                for source in sources[:3]:
                    label = source.get("source") or "Open source"
                    source_btn = ctk.CTkButton(
                        source_row,
                        text=f"🔗 {label}",
                        width=102,
                        height=28,
                        corner_radius=14,
                        fg_color=palette["source_bg"],
                        hover_color=palette["source_hover"],
                        text_color=palette["source_text"],
                        command=lambda url=source.get("link", ""): self._open_source(url),
                    )
                    source_btn.pack(side="left", padx=(0, 8))

        self.root.after(20, lambda: self.chat_frame._parent_canvas.yview_moveto(1.0))
        if animate_last and last_bubble is not None:
            self.root.after(15, lambda: self._animate_bubble(last_bubble, last_is_user))

    def _animate_bubble(self, bubble: ctk.CTkFrame, is_user: bool, step: int = 0) -> None:
        if not bubble.winfo_exists():
            return

        offsets = [72, 48, 28, 14, 6, 0]
        bubble.grid_configure(padx=self._bubble_padx(is_user, offsets[step]))

        if step < len(offsets) - 1:
            self.root.after(24, lambda: self._animate_bubble(bubble, is_user, step + 1))

    @staticmethod
    def _open_source(url: str) -> None:
        if url:
            webbrowser.open(url)

    def _append_user(self, text: str) -> None:
        self._append_message("You", text)

    def _append_assistant(
        self,
        text: str,
        sources: Optional[list[dict[str, str]]] = None,
    ) -> None:
        self._append_message(config.ASSISTANT_NAME, text, sources=sources)

    def _set_status(self, message: str) -> None:
        self.status_label.configure(text=f"Status: {message}")

    def _on_send(self, event=None) -> None:
        query = self.input_entry.get().strip()
        if not query:
            return

        self.input_entry.delete(0, "end")
        self._append_user(query)
        self._set_status("Processing")
        self.send_btn.configure(state="disabled")

        worker = threading.Thread(target=self._process_query, args=(query,), daemon=True)
        worker.start()

    def _process_query(self, query: str) -> None:
        features = self._nlp.process(query)
        intent, confidence = self._classifier.predict(features["cleaned"])

        features["intent"] = intent
        features["confidence"] = confidence
        features["history"] = list(self._history)

        response = self._executor.execute(intent, confidence, features)
        response_meta = self._executor.get_last_response_meta()
        self._history.append((query, response))

        self.root.after(0, self._finish_query, response, intent, confidence, response_meta)

    def _finish_query(
        self,
        response: str,
        intent: str,
        confidence: float,
        response_meta: dict[str, Any],
    ) -> None:
        self._append_assistant(response, sources=response_meta.get("sources"))
        self._set_status("Ready")
        self.send_btn.configure(state="normal")

        if self.speak_switch.get() == 1:
            threading.Thread(target=self._tts.speak, args=(response,), daemon=True).start()

    def _listen_once(self) -> None:
        self._set_status("Listening")
        self.listen_btn.configure(state="disabled")
        threading.Thread(target=self._capture_and_submit, daemon=True).start()

    def _capture_and_submit(self) -> None:
        if self._speech is None:
            self._speech = SpeechRecognitionHandler()

        heard = self._speech.listen_once()
        if not heard:
            self.root.after(0, self._restore_listen_state, None)
            return

        self.root.after(0, self._restore_listen_state, heard)

    def _restore_listen_state(self, heard: Optional[str]) -> None:
        self.listen_btn.configure(state="normal")
        self._set_status("Ready")
        if not heard:
            self._append_assistant("I did not catch that clearly. Please try again.")
            return

        self.input_entry.delete(0, "end")
        self.input_entry.insert(0, heard)
        self._on_send()

    def _clear_chat(self) -> None:
        self._messages.clear()
        self._history.clear()
        self._render_messages()
        self._append_assistant("Chat cleared. What can I help you with now?")

    def run(self) -> None:
        self.root.mainloop()
