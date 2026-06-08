"""
Command Executor.

Maps a classified intent + NLP features to a concrete action and returns
a natural-language response string that the TTS handler will speak.
"""

import datetime
import html
import json
import logging
import math
import os
import random
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional

import config
from sympy import SympifyError
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

logger = logging.getLogger(__name__)


class CommandExecutor:
    """
    Executes assistant commands derived from intent classification.

    Each public handle_* method corresponds to one intent tag and
    receives the full NLP feature dict.  Returns a response string.
    """

    def __init__(self) -> None:
        self._responses: Dict[str, Any] = {}
        self._last_response_meta: Dict[str, Any] = {}
        self._user_memory: Dict[str, Any] = {}
        self._user_memory_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "data", "user_memory.json")
        )
        self._load_responses()
        self._load_user_memory()

        # intent tag → handler method
        self._handlers = {
            "greeting":         self.handle_greeting,
            "farewell":         self.handle_farewell,
            "time":             self.handle_time,
            "date":             self.handle_date,
            "weather":          self.handle_weather,
            "search":           self.handle_search,
            "open_app":         self.handle_open_app,
            "music":            self.handle_music,
            "joke":             self.handle_joke,
            "help":             self.handle_help,
            "name":             self.handle_name,
            "reminder":         self.handle_reminder,
            "calculation":      self.handle_calculation,
            "math":             self.handle_math,
            "drafting":         self.handle_drafting,
            "creative":         self.handle_creative,
            "utility":          self.handle_utility,
            "recommendation":   self.handle_recommendation,
            "planning":         self.handle_planning,
            "news":             self.handle_news,
            "set_timer":        self.handle_set_timer,
            "compliment":       self.handle_compliment,
            "unknown":          self.handle_unknown,
        }

    # ── dispatch ───────────────────────────────────────────────────────────────

    def execute(
        self,
        intent: str,
        confidence: float,
        nlp_features: Dict[str, Any],
    ) -> str:
        self._last_response_meta = {}
        direct_response = self._handle_direct_phrases(nlp_features)
        if direct_response:
            return direct_response

        if intent == "unknown" and self._should_force_utility_intent(nlp_features):
            intent = "utility"

        if intent == "unknown" and self._should_force_recommendation_intent(nlp_features):
            intent = "recommendation"

        # Recover from low-confidence weather classifications with keyword routing.
        if intent == "unknown" and self._should_force_weather_intent(nlp_features):
            intent = "weather"

        # Recover from low-confidence news classifications when ASR drops key words.
        if intent == "unknown" and self._should_force_news_intent(nlp_features):
            intent = "news"

        # Recover from low-confidence math classifications before factual search routing.
        if intent == "unknown":
            original_text = str(nlp_features.get("original", "")).lower()
            cleaned_text = str(nlp_features.get("cleaned", "")).lower()
            if self._looks_like_math_query(original_text) or self._looks_like_math_query(cleaned_text):
                intent = "calculation"

        if intent == "unknown" and self._should_force_drafting_intent(nlp_features):
            intent = "drafting"

        if intent == "unknown" and self._should_force_creative_intent(nlp_features):
            intent = "creative"

        if intent == "unknown" and self._should_force_planning_intent(nlp_features):
            intent = "planning"

        if intent == "unknown" and self._should_force_programming_intent(nlp_features):
            intent = "search"

        # Recover from low-confidence factual questions with search routing.
        if intent == "unknown" and self._should_force_search_intent(nlp_features):
            intent = "search"

        # Some factual "what is ..." queries get misclassified as calculation.
        if intent == "calculation" and self._should_force_search_intent(nlp_features):
            original_text = str(nlp_features.get("original", "")).lower()
            cleaned_text = str(nlp_features.get("cleaned", "")).lower()
            if not (self._looks_like_math_query(original_text) or self._looks_like_math_query(cleaned_text)):
                intent = "search"

        handler = self._handlers.get(intent, self.handle_unknown)
        try:
            response = handler(nlp_features)
        except Exception as exc:
            logger.error("Handler '%s' raised: %s", intent, exc)
            response = self._random_response("error")
        return response

    def get_last_response_meta(self) -> Dict[str, Any]:
        return dict(self._last_response_meta)

    def _load_user_memory(self) -> None:
        try:
            if not os.path.exists(self._user_memory_path):
                self._user_memory = {}
                return
            with open(self._user_memory_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self._user_memory = payload if isinstance(payload, dict) else {}
        except Exception as exc:
            logger.warning("Failed to load user memory: %s", exc)
            self._user_memory = {}

    def _save_user_memory(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._user_memory_path), exist_ok=True)
            with open(self._user_memory_path, "w", encoding="utf-8") as fh:
                json.dump(self._user_memory, fh, ensure_ascii=True, indent=2)
        except Exception as exc:
            logger.warning("Failed to save user memory: %s", exc)

    def _get_saved_user_name(self) -> Optional[str]:
        value = self._user_memory.get("name")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _get_last_recommendation_context(self) -> Dict[str, str]:
        value = self._user_memory.get("last_recommendation")
        if isinstance(value, dict):
            media = str(value.get("media", "")).strip().lower()
            mood = str(value.get("mood", "any")).strip().lower() or "any"
            if media in {"movie", "music", "book"}:
                return {"media": media, "mood": mood}
        return {}

    def _extract_user_name_statement(self, text: str) -> Optional[str]:
        source = (text or "").strip()
        if not source:
            return None

        patterns = [
            r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z\s'\-]{0,40})",
            r"\bcall\s+me\s+([A-Za-z][A-Za-z\s'\-]{0,40})",
            r"\bi\s+am\s+called\s+([A-Za-z][A-Za-z\s'\-]{0,40})",
            r"\bi\s*'m\s+([A-Za-z][A-Za-z\s'\-]{0,40})",
            r"\bi\s+am\s+([A-Za-z][A-Za-z\s'\-]{0,24})",
        ]

        candidate: Optional[str] = None
        for pattern in patterns:
            match = re.search(pattern, source, flags=re.IGNORECASE)
            if match:
                candidate = match.group(1)
                break

        if not candidate:
            return None

        candidate = re.split(r"[,.!?;]", candidate, maxsplit=1)[0]
        candidate = re.sub(
            r"\b(?:remember(?:\s+it)?|please|ok|okay|alright|thanks|thank\s+you)\b.*$",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        tokens = re.findall(r"[A-Za-z][A-Za-z'\-]*", candidate)
        if not tokens or len(tokens) > 3:
            return None

        disallowed_single = {
            "fine", "good", "great", "okay", "ok", "hungry", "tired", "ready", "asking", "learning",
        }
        if len(tokens) == 1 and tokens[0].lower() in disallowed_single:
            return None
        return " ".join(word.capitalize() for word in tokens)

    # ── intent handlers ────────────────────────────────────────────────────────

    def handle_greeting(self, features: Dict) -> str:
        hour = datetime.datetime.now().hour
        if 5 <= hour < 12:
            greeting = "Good morning"
        elif 12 <= hour < 17:
            greeting = "Good afternoon"
        else:
            greeting = "Good evening"
        base = self._random_response("greeting")
        return f"{greeting}! {base}"

    def handle_farewell(self, features: Dict) -> str:
        return self._random_response("farewell")

    def handle_time(self, features: Dict) -> str:
        now = datetime.datetime.now().strftime("%I:%M %p")
        return f"The current time is {now}."

    def handle_date(self, features: Dict) -> str:
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        return f"Today is {today}."

    def handle_weather(self, features: Dict) -> str:
        if not getattr(config, "WEATHER_ENABLED", True):
            return "Live weather is currently disabled in config."

        entities = features.get("entities", [])
        location = next(
            (e["text"] for e in entities if e["label"] in {"GPE", "LOC"}),
            None,
        )
        if not location:
            location = self._infer_location_from_text(features.get("original", ""))

        # Support phrases like "my city"/"here"/"near me" by resolving user city via IP.
        if not location or location.lower() in {"my city", "here", "near me", "my location"}:
            location = self._resolve_city_from_ip() or location

        if not location:
            return "Please tell me your city name, for example: what's the weather in Delhi?"

        coords = self._geocode_city(location)
        if not coords:
            return f"I couldn't find weather coordinates for {location}. Please try another city name."

        weather = self._fetch_live_weather(coords["lat"], coords["lon"])
        if not weather:
            return "I couldn't reach the weather service right now. Please try again in a moment."

        condition = self._weather_code_to_text(weather["code"])
        temp = weather["temperature"]
        unit_symbol = "C" if str(getattr(config, "WEATHER_UNITS", "celsius")).lower() == "celsius" else "F"
        city_label = coords.get("name", location)
        return f"In {city_label}, it's currently {temp:.1f} degrees {unit_symbol} with {condition}."

    def handle_search(self, features: Dict) -> str:
        query = self._extract_search_query(features.get("original", ""))
        query = self._resolve_follow_up_query(query, features)
        programming_answer = self._get_programming_answer(query, features)
        if programming_answer:
            return programming_answer

        beginner_explainer = self._get_beginner_explainer(query)
        if beginner_explainer:
            return beginner_explainer

        logic_answer = self._get_logic_reasoning_answer(query)
        if logic_answer:
            return logic_answer

        if self._looks_like_latest_news_query(query):
            return self.handle_news(features)
        if query:
            if self._is_incomplete_question(query):
                return (
                    "I need one more detail to answer that. "
                    "For example, say: who is the CEO of Google?"
                )

            if self._is_vague_query(query):
                return (
                    "Please tell me the exact topic you want details about. "
                    "For example: tell me in detail about Satya Nadella."
                )

            if self._looks_like_truncated_entity(query):
                return (
                    "That sounds incomplete. Please say the full name or topic, "
                    "for example: tell me in detail about Satya Nadella."
                )

            qualifier_answer = self._resolve_qualifier_entity(query, features)
            if qualifier_answer:
                return qualifier_answer

            relation = self._extract_relation_question(query)
            if relation:
                relation_answer = self._fetch_relation_answer(relation["relation"], relation["entity"])
                if relation_answer:
                    return relation_answer

            answer = self._fetch_factual_answer(query)
            if answer:
                return answer

            if getattr(config, "SEARCH_OPEN_BROWSER_FALLBACK", False):
                url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
                webbrowser.open(url)
                return f"I couldn't find a concise answer, so I opened search results for {query}."

            return (
                "I couldn't find a reliable short answer for that yet. "
                "Try rephrasing your question, for example: what is machine learning?"
            )
        return "What would you like me to search for?"

    def _get_beginner_explainer(self, query: str) -> Optional[str]:
        q = (query or "").lower().strip(" ?.,!")
        if not q:
            return None

        if "cricket" in q and (q.startswith("explain") or "never watched" in q or "beginner" in q):
            return (
                "Cricket is a bat-and-ball game between two teams of 11 players. "
                "One team bats to score runs, and the other team bowls and fields to stop them.\n\n"
                "Simple idea:\n"
                "1. A batter hits the ball and runs between two ends of the pitch to score runs.\n"
                "2. The bowling team tries to get batters out (for example: hitting the stumps, catching the ball, or trapping the batter in front of the stumps).\n"
                "3. Teams switch roles after a set number of overs or when most batters are out.\n\n"
                "Formats:\n"
                "- T20: fast game, about 3 hours.\n"
                "- ODI: 50 overs each side, around a full day.\n"
                "- Test: longest format, up to 5 days.\n\n"
                "Think of it like baseball in spirit, but with different rules, scoring style, and match formats."
            )
        return None

    def _get_logic_reasoning_answer(self, query: str) -> Optional[str]:
        q = (query or "").lower().strip()
        if not q:
            return None

        sequence_answer = self._solve_number_sequence(q)
        if sequence_answer:
            return sequence_answer

        # Classic riddle form: "all but 9 die" means 9 remain.
        all_but_match = re.search(
            r"\ball\s+(?:but|except)\s+([a-z0-9-]+)\s+(?:die|died|are\s+dead|was\s+lost|were\s+lost)\b",
            q,
        )
        if all_but_match and ("how many" in q or "left" in q or "remain" in q):
            remaining_value = self._parse_small_number(all_but_match.group(1))
            if remaining_value is not None:
                return (
                    f"{remaining_value} are left. "
                    f"In this wording, 'all but {remaining_value}' means everything except {remaining_value} died."
                )
        return None

    def _solve_number_sequence(self, query: str) -> Optional[str]:
        q = (query or "").lower().strip()
        if not q:
            return None

        explicit_sequence_prompt = any(
            key in q for key in ("what comes next", "next number", "sequence", "next in")
        )

        # Also support shorthand numeric-only prompts like: "2, 6, 12, 20, 30, ?"
        numeric_sequence_prompt = bool(
            re.fullmatch(r"\s*-?\d+(?:\s*,\s*-?\d+){3,}\s*,?\s*\??\s*", q)
        )

        if not (explicit_sequence_prompt or numeric_sequence_prompt):
            return None

        values = [int(n) for n in re.findall(r"-?\d+", q)]
        if len(values) < 4:
            return None

        diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]

        # Arithmetic sequence.
        if len(set(diffs)) == 1:
            next_value = values[-1] + diffs[-1]
            return f"The next number is {next_value}."

        # Constant second difference, e.g. 2, 6, 12, 20, 30 -> +4, +6, +8, +10 -> next +12.
        second_diffs = [diffs[i + 1] - diffs[i] for i in range(len(diffs) - 1)]
        if second_diffs and len(set(second_diffs)) == 1:
            next_diff = diffs[-1] + second_diffs[-1]
            next_value = values[-1] + next_diff
            return f"The next number is {next_value}."

        # Simple geometric sequence.
        if all(values[i] != 0 for i in range(len(values) - 1)):
            ratios = [values[i + 1] / values[i] for i in range(len(values) - 1)]
            if len(set(round(r, 6) for r in ratios)) == 1:
                next_value = values[-1] * ratios[-1]
                if float(next_value).is_integer():
                    return f"The next number is {int(next_value)}."
                return f"The next number is {next_value:.2f}."

        return None

    def _parse_small_number(self, token: str) -> Optional[int]:
        value = (token or "").strip().lower()
        if not value:
            return None
        if value.isdigit():
            return int(value)

        word_map = {
            "zero": 0,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "eleven": 11,
            "twelve": 12,
            "thirteen": 13,
            "fourteen": 14,
            "fifteen": 15,
            "sixteen": 16,
            "seventeen": 17,
            "eighteen": 18,
            "nineteen": 19,
            "twenty": 20,
        }
        return word_map.get(value)

    def handle_open_app(self, features: Dict) -> str:
        text = features.get("original", "").lower()
        apps = {
            "notepad":   "notepad.exe",
            "calculator":"calc.exe",
            "browser":   "start chrome",
            "chrome":    "start chrome",
            "firefox":   "start firefox",
            "paint":     "mspaint.exe",
            "explorer":  "explorer.exe",
            "terminal":  "cmd.exe",
            "whatsapp":  "start https://web.whatsapp.com",
        }
        for name, cmd in apps.items():
            if name in text:
                try:
                    subprocess.Popen(cmd, shell=True)
                    return f"Opening {name.capitalize()} for you."
                except Exception as exc:
                    logger.error("Could not open %s: %s", name, exc)
                    return f"I couldn't open {name}. Please try manually."
        return "Which application would you like me to open?"

    def handle_music(self, features: Dict) -> str:
        webbrowser.open("https://open.spotify.com")
        return "Opening Spotify in your browser. Enjoy your music!"

    def handle_joke(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).lower()
        return self._generate_richer_joke(text)

    def _generate_richer_joke(self, prompt: str) -> str:
        q = (prompt or "").lower()

        tech_jokes = [
            (
                "I asked my code reviewer why my function was rejected.",
                "He said, 'It has too many side effects and not enough character development.'",
            ),
            (
                "My laptop said it needed emotional support.",
                "So I opened fewer tabs and called it self-care.",
            ),
            (
                "I told my computer I would only run one app today.",
                "It laughed in 32 background processes.",
            ),
        ]

        fitness_jokes = [
            (
                "I started a serious workout plan on Monday.",
                "By Tuesday, my muscles filed a formal complaint.",
            ),
            (
                "I did one plank and checked the timer.",
                "It had been 14 seconds, but spiritually it felt like a fiscal year.",
            ),
        ]

        general_jokes = [
            (
                "I asked my dog what two minus two is.",
                "He said nothing. Classic overachiever.",
            ),
            (
                "I tried to get my room organized in one day.",
                "Now I have three 'temporary' piles and a very confident to-do list.",
            ),
            (
                "I told myself I'd sleep early tonight.",
                "At 1 a.m., I was watching a video titled 'Top 10 chairs that changed history.'",
            ),
        ]

        if any(word in q for word in ("code", "program", "developer", "computer", "ai", "tech")):
            setup, punch = random.choice(tech_jokes)
        elif any(word in q for word in ("workout", "gym", "fitness", "exercise", "diet")):
            setup, punch = random.choice(fitness_jokes)
        else:
            setup, punch = random.choice(general_jokes)

        return f"{setup}\n{punch}\n\nWant another one? I can do dry humor, nerdy jokes, or dad jokes."

    def handle_help(self, features: Dict) -> str:
        capabilities = (
            "greeting and farewell, telling the time and date, "
            "web searches, opening applications, playing music, "
            "telling jokes, setting reminders, and basic calculations."
        )
        return f"I'm {config.ASSISTANT_NAME}. I can help you with: {capabilities}"

    def handle_name(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).lower()
        if "my name" in text or "who am i" in text or "remember my name" in text:
            remembered = self._get_saved_user_name()
            if remembered:
                return f"Your name is {remembered}."
            return "I don't know your name yet. You can say: my name is <your name>."
        return f"My name is {config.ASSISTANT_NAME}, your virtual assistant!"

    def handle_reminder(self, features: Dict) -> str:
        entities = features.get("entities", [])
        time_ent = next(
            (e["text"] for e in entities if e["label"] in {"TIME", "DATE"}),
            None,
        )
        if time_ent:
            return (
                f"I've noted a reminder for {time_ent}. "
                "Note: persistent reminders require a scheduler integration."
            )
        return (
            "I can acknowledge reminders, but persistent scheduling requires "
            "an additional calendar integration."
        )

    def handle_calculation(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).lower()
        expr = self._extract_math_expression(text)
        if expr:
            result = self._evaluate_math_expression(expr)
            if result is not None:
                return f"The result is {result}."
        return "I couldn't parse that calculation. Please phrase it like '15 times 4' or '10 plus 5'."

    def handle_news(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).lower()

        # Open browser only when user explicitly asks to navigate/open a site.
        navigation_phrases = (
            "open news", "open the news", "launch news", "show news website",
            "view news website", "open latest news", "open headlines website",
        )
        if any(phrase in text for phrase in navigation_phrases):
            webbrowser.open("https://news.google.com")
            return "Opening Google News in your browser."

        topic = self._extract_news_topic(features.get("original", ""))
        headlines = self._fetch_latest_news_headlines(topic=topic, limit=3)
        if headlines:
            self._last_response_meta = {
                "type": "news",
                "sources": [
                    {
                        "title": item.get("title", "Source"),
                        "source": item.get("source", ""),
                        "link": item.get("link", ""),
                    }
                    for item in headlines
                    if item.get("link")
                ],
            }
            joined = " ".join(
                [
                    f"Headline {idx + 1}: {item['title']}"
                    + (f" ({item['source']})." if item.get("source") else ".")
                    for idx, item in enumerate(headlines)
                ]
            )
            scope = f"about {topic}" if topic else "right now"
            return (
                f"Here are the latest headlines {scope}. {joined} "
                "If you want, say 'open latest news' and I'll open the full news website."
            )

        if topic:
            return (
                f"I couldn't fetch live headlines about {topic} right now. "
                "You can say 'open latest news' if you want me to open a news website."
            )

        return (
            "I couldn't fetch live headlines right now. "
            "You can say 'open latest news' if you want me to open a news website."
        )

    def handle_set_timer(self, features: Dict) -> str:
        return (
            "Timer support requires an OS-level scheduler. "
            "I can remind you to check back in a moment!"
        )

    def handle_compliment(self, features: Dict) -> str:
        return self._random_response("compliment")

    def handle_math(self, features: Dict) -> str:
        return self._random_response("math")

    def handle_drafting(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).strip()
        lowered = text.lower()

        if any(term in lowered for term in ("leave", "day off", "vacation", "time off")):
            return self._generate_leave_email(text)

        if "email" in lowered:
            return self._generate_generic_email(text)

        if any(term in lowered for term in ("letter", "application", "message", "reply")):
            return self._generate_generic_letter(text)

        return (
            "I can draft emails, letters, leave requests, and short professional messages. "
            "For example, say: write a professional email requesting leave for two days."
        )

    def handle_creative(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).strip()
        lowered = text.lower()
        history = features.get("history") or []

        if "roast" in lowered:
            return self._generate_friendly_roast(history)

        if any(term in lowered for term in ("motivational speech", "motivation", "inspire", "pep talk")):
            return self._generate_motivational_speech(text)

        if any(term in lowered for term in ("startup", "business idea", "startup idea", "venture")):
            return self._generate_startup_idea(text)

        if "story" in lowered:
            theme = self._extract_creative_theme(text, fallback="a curious adventure")
            return self._generate_short_story(theme)

        if "sport" in lowered and any(word in lowered for word in ("invent", "new", "create", "design")):
            return self._generate_new_sport_with_rules(text)

        if "poem" in lowered:
            theme = self._extract_creative_theme(text, fallback="dreams and discovery")
            return self._generate_short_poem(theme)

        return (
            "I can help with creative prompts too. "
            "Try: 'write a short story about ...' or 'invent a new sport and explain its rules'."
        )

    def handle_utility(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).strip()
        lowered = text.lower()

        if any(term in lowered for term in ("invest", "investment", "mutual fund", "sip", "index fund", "stock market")):
            return self._generate_investment_starter_plan(text)

        if "workout" in lowered or "exercise" in lowered or "fitness" in lowered:
            return self._generate_workout_plan(text)

        if "grocery" in lowered or "shopping list" in lowered or "shopping" in lowered:
            return self._generate_grocery_list(text)

        if "meal plan" in lowered or "diet plan" in lowered:
            return self._generate_simple_meal_plan(text)

        return (
            "I can help with practical plans like workouts, grocery lists, meal plans, and beginner investing guidance. "
            "Try: I have 50000 rupees, how should I start investing?"
        )

    def _generate_investment_starter_plan(self, prompt: str) -> str:
        lowered = (prompt or "").lower()

        amount = None
        amount_match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]{3,})", prompt, flags=re.IGNORECASE)
        if amount_match:
            try:
                amount = int(amount_match.group(1).replace(",", ""))
            except ValueError:
                amount = None

        amount_label = f"₹{amount:,}" if amount else "your amount"

        horizon = "long-term"
        if any(word in lowered for word in ("1 year", "one year", "short term", "short-term")):
            horizon = "short-term"
        elif any(word in lowered for word in ("5 year", "five year", "10 year", "ten year", "retirement", "long term", "long-term")):
            horizon = "long-term"

        if amount and amount <= 100000:
            split = (
                "- 20% (safety): keep in savings account or liquid fund for near-term needs.\n"
                "- 60% (core): start a low-cost index mutual fund SIP.\n"
                "- 20% (growth learning): flexi-cap/index exposure you understand."
            )
        else:
            split = (
                "- 25% safety buffer (liquid/FD/savings).\n"
                "- 55% core index mutual funds via SIP.\n"
                "- 20% satellite allocation (only after learning risk)."
            )

        return (
            f"Great question. For {amount_label}, here is a beginner-friendly {horizon} investing start:\n\n"
            "1. Build emergency buffer first: keep at least 2-3 months of expenses safe and accessible.\n"
            "2. Suggested split:\n"
            f"{split}\n"
            "3. Start monthly SIPs (for example on salary/gig payment date) instead of one-time guessing.\n"
            "4. Use direct plans with low expense ratio and avoid frequent switching.\n"
            "5. Review once every 6 months, not daily.\n\n"
            "Risk note: returns are not guaranteed. If you want, I can create a month-by-month plan for your exact income and expenses."
        )

    def _generate_workout_plan(self, prompt: str) -> str:
        lowered = (prompt or "").lower()
        goal = "general fitness"
        if "weight loss" in lowered or "fat loss" in lowered:
            goal = "weight loss"
        elif "muscle" in lowered or "strength" in lowered:
            goal = "strength"

        return (
            f"Here is a beginner-friendly weekly workout plan for {goal}:\n\n"
            "Monday: 30 min brisk walk + 3 rounds (bodyweight squats 12, push-ups 8-12, plank 30s).\n"
            "Tuesday: 35 min cardio (walk/jog/cycle) + 10 min mobility.\n"
            "Wednesday: Strength circuit 4 rounds (lunges 10 each leg, glute bridge 15, incline push-ups 10, plank 40s).\n"
            "Thursday: Active recovery (25 min light walk + stretching).\n"
            "Friday: Intervals 25 min (1 min fast, 2 min easy) + core (dead bug, side plank, bird-dog).\n"
            "Saturday: Full body circuit 4 rounds (squats, rows/band pulls, shoulder taps, mountain climbers).\n"
            "Sunday: Rest + 20 min gentle walk.\n\n"
            "Tips: warm up 5-8 minutes, stay hydrated, and increase intensity gradually each week."
        )

    def _generate_grocery_list(self, prompt: str) -> str:
        lowered = (prompt or "").lower()
        family_size = 2
        size_match = re.search(r"family\s+of\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)", lowered)
        if size_match:
            token = size_match.group(1)
            if token.isdigit():
                family_size = max(1, min(10, int(token)))
            else:
                parsed = self._parse_small_number(token)
                if parsed is not None:
                    family_size = max(1, min(10, parsed))

        multiplier = 2 if family_size >= 4 else 1
        return (
            f"Here is a practical weekly grocery list for a family of {family_size}:\n\n"
            f"Vegetables: onions ({2 * multiplier} kg), tomatoes ({2 * multiplier} kg), potatoes ({3 * multiplier} kg), spinach ({2 * multiplier} bunches), carrots ({1 * multiplier} kg).\n"
            f"Fruits: bananas ({12 * multiplier}), apples ({8 * multiplier}), seasonal fruit ({2 * multiplier} kg).\n"
            f"Proteins: eggs ({24 * multiplier}), lentils ({1.5 * multiplier:.1f} kg), paneer/tofu ({1 * multiplier} kg), chicken/fish ({2 * multiplier} kg optional).\n"
            f"Dairy: milk ({10 * multiplier} L), curd/yogurt ({2 * multiplier} kg), butter ({500 * multiplier} g).\n"
            f"Staples: rice ({5 * multiplier} kg), wheat flour ({5 * multiplier} kg), cooking oil ({2 * multiplier} L), salt, sugar, spices.\n"
            f"Extras: bread ({2 * multiplier} loaves), oats ({1 * multiplier} kg), nuts ({500 * multiplier} g), tea/coffee.\n\n"
            "Tip: buy staples in bulk and fresh produce twice a week for better quality."
        )

    def _generate_simple_meal_plan(self, prompt: str) -> str:
        return (
            "Here is a simple one-day balanced meal plan:\n"
            "Breakfast: oats with fruit + boiled eggs/paneer.\n"
            "Lunch: rice/roti + dal + mixed vegetables + salad.\n"
            "Snack: fruit + handful of nuts.\n"
            "Dinner: grilled protein + sauteed vegetables + soup.\n"
            "Hydration: 2 to 3 liters of water through the day."
        )

    def _generate_friendly_roast(self, history: list[tuple[str, str]]) -> str:
        recent_prompts = [str(item[0]).lower() for item in history[-6:] if isinstance(item, tuple) and len(item) >= 1]

        lines = [
            "Friendly roast incoming: you ask me to do everything from startup strategy to poetry like I am a one-assistant startup incubator.",
            "Your curiosity runs faster than my intent classifier updates, and honestly, I respect the pressure.",
        ]

        if any("poem" in q or "story" in q for q in recent_prompts):
            lines.append("One minute you want art, the next minute you want business plans, and then you want both perfect on version one.")
        if any("recommend" in q or "movie" in q for q in recent_prompts):
            lines.append("You don't just ask for recommendations, you immediately ask for genre filters like a product manager in a sprint review.")
        if any("summarize" in q for q in recent_prompts):
            lines.append("And right after that, you ask for a summary, because apparently every chat must end with release notes.")

        lines.append("Jokes aside, your prompts are sharp and they keep making this assistant better.")
        return " ".join(lines)

    def _generate_motivational_speech(self, prompt: str) -> str:
        lowered = (prompt or "").lower()
        style = "a movie hero"
        if "style of" in lowered:
            style = (prompt.split("style of", 1)[1] or "a movie hero").strip(" .!?")

        return (
            f"Listen carefully. This is your moment, and the world will not wait. Speak, move, build, and keep going. "
            f"In the spirit of {style}, remember this: courage is not the absence of fear, it is action in spite of fear.\n\n"
            "You will be tested by delays, doubt, and noise. Let them come. Every setback is a training ground, not a final verdict. "
            "When others pause, you prepare. When others complain, you execute.\n\n"
            "Today you take one bold step. Tomorrow you take another. Keep your standards high, your focus clear, and your discipline non-negotiable. "
            "Walk forward like victory is inevitable because consistency always beats intensity."
        )

    def _generate_startup_idea(self, prompt: str) -> str:
        text = (prompt or "").strip()
        lowered = text.lower()

        domain = "an underserved real-world sector"
        domain_match = re.search(r"\busing\s+(.+)$", text, flags=re.IGNORECASE)
        if domain_match:
            domain = domain_match.group(1).strip().rstrip(".?!")
        elif "agriculture" in lowered or "farming" in lowered:
            domain = "AI and agriculture"

        if "agriculture" in lowered or "farming" in lowered:
            return (
                "Startup idea: CropWise AI\n"
                "Tagline: Smart farming decisions for every small farmer.\n\n"
                "Problem: Small farmers often lose yield due to delayed disease detection, poor irrigation timing, and unpredictable market prices.\n"
                "Solution: A multilingual mobile app that uses phone camera images + weather + soil data to give crop-health alerts, irrigation advice, and best-day-to-sell recommendations.\n"
                "How AI is used: Computer vision for leaf disease detection, forecasting models for irrigation scheduling, and demand models for mandi price predictions.\n"
                "Business model: Freemium app for farmers, subscription plans for cooperatives/FPOs, and B2B analytics for agri-input companies.\n"
                "First MVP: Tomato and wheat support in 2 districts, disease scan + 7-day irrigation planner + local language voice tips."
            )

        return (
            f"Startup idea in {domain}: InsightPilot\n"
            "Problem: Teams make slow decisions because data is scattered across tools and reports.\n"
            "Solution: An AI copilot that unifies business data, answers natural-language questions, and suggests next actions with confidence scores.\n"
            "Business model: Per-seat SaaS subscription with enterprise integrations.\n"
            "MVP: Dashboard ingestion from 3 common tools, Q&A assistant, and weekly action summary."
        )

    def handle_recommendation(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).strip()
        lowered = text.lower()

        weather_mood = "any"
        if any(word in lowered for word in ("rain", "rainy", "monsoon")):
            weather_mood = "rainy"
        elif any(word in lowered for word in ("hot", "summer", "heat")):
            weather_mood = "hot"
        elif any(word in lowered for word in ("cold", "winter", "chilly")):
            weather_mood = "cold"
        elif any(word in lowered for word in ("wind", "windy", "breezy")):
            weather_mood = "windy"

        if "movie" in lowered or "film" in lowered:
            self._user_memory["last_recommendation"] = {"media": "movie", "mood": weather_mood}
            self._save_user_memory()
            return self._recommend_movies_by_weather(weather_mood)
        if any(word in lowered for word in ("song", "music", "playlist")):
            self._user_memory["last_recommendation"] = {"media": "music", "mood": weather_mood}
            self._save_user_memory()
            return self._recommend_music_by_weather(weather_mood)
        if "book" in lowered or "novel" in lowered:
            self._user_memory["last_recommendation"] = {"media": "book", "mood": weather_mood}
            self._save_user_memory()
            return self._recommend_books_by_weather(weather_mood)

        return (
            "I can recommend movies, music, or books for rainy, hot, cold, or windy days. "
            "Try: recommend a movie for a windy day."
        )

    def handle_planning(self, features: Dict) -> str:
        text = (features.get("original") or features.get("cleaned", "")).strip()
        return self._generate_trip_plan(text)

    def handle_unknown(self, features: Dict) -> str:
        return self._random_response("unknown")

    def _handle_direct_phrases(self, features: Dict[str, Any]) -> Optional[str]:
        """Handle common conversational checks that should always get an immediate reply."""
        original_text = (features.get("original") or features.get("cleaned", "")).strip()
        text = original_text.lower()

        if any(
            phrase in text
            for phrase in (
                "summarize our conversation",
                "summarize the conversation",
                "summary of our conversation",
                "conversation summary",
                "what have we talked about",
            )
        ):
            return self._summarize_conversation(features.get("history") or [])

        if any(phrase in text for phrase in ("suggest by genre", "by genre", "genre wise", "genre-wise")):
            return self._recommend_by_genre_from_context()

        stated_name = self._extract_user_name_statement(original_text)
        if stated_name and any(
            phrase in text
            for phrase in ("my name is", "call me", "i am called", "i'm", "i am", "remember")
        ):
            self._user_memory["name"] = stated_name
            self._save_user_memory()
            return f"Got it, {stated_name}. I'll remember your name."

        if any(phrase in text for phrase in ("what is my name", "what's my name", "do you remember my name", "who am i", "remember my name")):
            remembered = self._get_saved_user_name()
            if remembered:
                return f"Your name is {remembered}."
            return "I don't know your name yet. You can tell me by saying: my name is <your name>."

        if any(phrase in text for phrase in ("can you hear me", "do you hear me", "are you hearing me")):
            return "Yes, I can hear you clearly. How can I help you?"
        if any(phrase in text for phrase in ("how r u", "how are you", "how r you", "hru")):
            return "I'm doing great, thanks for asking. How can I help you today?"
        if any(phrase in text for phrase in ("what's up", "whats up", "what is up")):
            return "Not much, just ready to help. What would you like to know?"
        # ASR sometimes maps "what's up" to "whatsapp" in short greetings.
        if (
            re.fullmatch(r"(?:hi|hey|hello)?\s*whatsapp\s*", text)
            or re.fullmatch(r"i\s+know\s+whatsapp", text)
        ):
            return "Not much, just ready to help. What would you like to know?"

        # If user explicitly mentions WhatsApp outside greeting context, avoid unknown fallback.
        if "whatsapp" in text and not any(k in text for k in ("open", "launch", "send", "message", "install")):
            return "If you meant 'what's up', I'm doing great and ready to help."

        ack_phrases = {
            "ok", "okay", "ok nice", "okay nice", "nice", "cool", "great",
            "awesome", "good", "thanks", "thank you", "alright",
        }
        if text.strip() in ack_phrases:
            return "Glad to help. Ask me anything whenever you're ready."
        return None

    def _summarize_conversation(self, history: list[tuple[str, str]]) -> str:
        if not history:
            return "We just started. You can ask me anything and I'll summarize as we go."

        items = history[-5:]
        lines = ["Here is a quick summary of our conversation so far:"]
        for idx, (user_text, assistant_text) in enumerate(items, start=1):
            user_clean = " ".join(str(user_text).split())[:90]
            assistant_clean = " ".join(str(assistant_text).split())[:110]
            lines.append(f"{idx}. You asked: {user_clean}")
            lines.append(f"   I replied: {assistant_clean}")
        return "\n".join(lines)

    def _recommend_by_genre_from_context(self) -> str:
        context = self._get_last_recommendation_context()
        media = context.get("media")
        mood = context.get("mood", "any")

        if media != "movie":
            return (
                "Sure. Tell me the type first, for example: recommend a movie for a rainy day, "
                "then I can suggest by genre."
            )

        genre_picks = {
            "rainy": "Drama: The Pursuit of Happyness, Romance: About Time, Mystery: Shutter Island",
            "hot": "Action: Mad Max: Fury Road, Adventure: The Mummy, Comedy: Chef",
            "cold": "Feel-good: The Holiday, Family: Klaus, Cozy Drama: Little Women",
            "windy": "Sci-fi: Interstellar, Adventure: The Secret Life of Walter Mitty, Survival: Life of Pi",
            "any": "Drama: The Shawshank Redemption, Sci-fi: Interstellar, Comedy: The Intern",
        }
        return f"Great choice. Here are movie suggestions by genre for a {mood} day: {genre_picks.get(mood, genre_picks['any'])}."

    def _extract_search_query(self, text: str) -> str:
        query = (text or "").strip()
        if not query:
            return ""

        # Remove conversational fillers at the beginning.
        query = re.sub(
            r"^(?:ok|okay|alright|all right|hmm|um+|uh+)\b[\s,]*",
            "",
            query,
            flags=re.IGNORECASE,
        )

        lowered = query.lower()
        prefixes = [
            "search for", "search", "look up", "google", "find", "tell me about",
            "details about", "detail about", "information about",
            "what is", "who is", "what are", "explain",
        ]
        for prefix in prefixes:
            if lowered.startswith(prefix + " "):
                query = query[len(prefix):].strip()
                break

        # Remove polite wrappers and keep the factual core.
        query = re.sub(
            r"^(?:can you|could you|would you|please)?\s*(?:tell me|explain|define)\s+",
            "",
            query,
            flags=re.IGNORECASE,
        )

        query = re.sub(
            r"^(?:can you|could you|would you)\s+tell\s+me\s+in\s+detail\s+about\s+",
            "",
            query,
            flags=re.IGNORECASE,
        )

        # Remove conversational lead-ins often produced in speech.
        query = re.sub(
            r"^(?:i\s+(?:ask|asked|want|wanted|need|needed)\s+)?(?:in\s+)?details?\s+about\s+",
            "",
            query,
            flags=re.IGNORECASE,
        )
        query = re.sub(
            r"^(?:do\s+you\s+know\s+|can\s+you\s+tell\s+me\s+)",
            "",
            query,
            flags=re.IGNORECASE,
        )

        # Preserve WH-questions only when they start the core query.
        wh_match = re.match(
            r"(?:what|who|when|where|why|how|which)\b.*$",
            query.strip(),
            flags=re.IGNORECASE,
        )
        if wh_match:
            query = wh_match.group(0)

        # Remove trailing filler words while keeping the core topic.
        query = re.sub(r"\b(?:can you tell|please|for me)\b", "", query, flags=re.IGNORECASE).strip(" ?.,!")
        query = re.sub(r"^the\s+", "", query, flags=re.IGNORECASE)
        return query

    def _resolve_follow_up_query(self, query: str, features: Dict[str, Any]) -> str:
        """Resolve pronoun-based follow-up queries using recent conversation context."""
        q = (query or "").strip()
        if not q:
            return q

        lowered = q.lower()
        pronoun_only = {
            "him", "her", "them", "that", "this", "it",
            "about him", "about her", "about them", "about that", "about this", "about it",
            "in detail about him", "in detail about her", "in detail about them",
            "detail about him", "detail about her", "detail about them",
            "more about him", "more about her", "more about them", "more about that",
        }
        if lowered not in pronoun_only:
            return q

        history = features.get("history") or []
        if not history:
            return q

        last_user, last_response = history[-1]
        subject = self._extract_subject_from_response(str(last_response))
        if subject:
            return subject

        subject = self._extract_subject_from_query(str(last_user))
        return subject or q

    def _extract_subject_from_response(self, response: str) -> Optional[str]:
        text = (response or "").strip()
        if not text:
            return None

        # Pattern like "The prime minister of India is Narendra Modi."
        match = re.search(r"\bis\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\b", text)
        if match:
            return match.group(1).strip()

        # Fallback: pick last capitalized name-like span.
        candidates = re.findall(r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\b", text)
        if candidates:
            return candidates[-1].strip()
        return None

    def _extract_subject_from_query(self, query: str) -> Optional[str]:
        q = (query or "").strip()
        if not q:
            return None
        # For relation queries, return the entity side (e.g., India in "prime minister of india").
        rel = self._extract_relation_question(q)
        if rel:
            return rel["entity"]
        return None

    def _should_force_search_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        original_text = str(features.get("original", "")).lower()
        if self._looks_like_math_query(original_text) or self._looks_like_math_query(text):
            return False

        if "?" in text:
            return True

        starters = (
            "who", "what", "when", "where", "why", "how", "which", "whom",
            "define", "explain", "meaning of", "tell me about", "ceo of", "founder of",
            "capital of", "population of", "president of", "prime minister of",
            "can you tell me", "could you tell me", "would you tell me", "tell me",
        )
        if text.startswith(starters):
            return True

        # Also route factual relation questions appearing mid-sentence.
        relation_cues = (
            "ceo of", "founder of", "capital of", "president of", "prime minister of",
            "what is", "who is", "where is", "why is", "how does", "how do",
        )
        return any(cue in text for cue in relation_cues)

    def _should_force_programming_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        programming_terms = (
            "code", "coding", "programming", "function", "method", "class", "algorithm",
            "java", "python", "javascript", "typescript", "c++", "c#", "sql", "api",
            "rest", "graphql", "stack", "queue", "array", "linked list",
            "url shortener", "short url", "tinyurl", "system design", "architecture",
        )
        if not any(term in text for term in programming_terms):
            return False

        action_cues = (
            "write", "create", "generate", "implement", "explain", "difference between",
            "what is", "how to", "how do", "how does", "without using", "without",
            "can you", "could you", "design", "architect",
        )
        return text.startswith(action_cues) or any(cue in text for cue in action_cues)

    def _should_force_recommendation_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        recommend_verbs = ("recommend", "suggest", "any good", "what should i watch", "what to watch")
        recommendation_targets = ("movie", "film", "book", "novel", "song", "music", "playlist")
        weather_moods = ("rain", "rainy", "monsoon", "hot", "summer", "cold", "winter", "wind", "windy", "breezy")

        if any(verb in text for verb in recommend_verbs) and any(target in text for target in recommendation_targets):
            return True

        if any(target in text for target in recommendation_targets) and any(mood in text for mood in weather_moods):
            return True
        return False

    def _should_force_utility_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        utility_keywords = (
            "workout plan", "exercise plan", "fitness plan", "weight loss plan",
            "grocery list", "shopping list", "meal plan", "diet plan", "budget plan",
            "study plan", "daily routine", "schedule", "invest", "investment", "sip",
            "mutual fund", "index fund", "stock market",
        )
        if any(keyword in text for keyword in utility_keywords):
            return True

        return bool(
            (text.startswith(("create", "generate", "make", "plan"))
             and any(word in text for word in ("workout", "grocery", "shopping list", "meal plan", "routine", "schedule", "investment", "sip")))
        )

    def _should_force_news_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False
        return self._looks_like_latest_news_query(text)

    def _should_force_drafting_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        drafting_verbs = ("write", "draft", "compose", "create", "prepare")
        drafting_targets = ("email", "mail", "letter", "application", "message", "leave")

        if any(text.startswith(verb) for verb in drafting_verbs) and any(target in text for target in drafting_targets):
            return True

        return (
            "professional email" in text
            or "requesting leave" in text
            or "leave email" in text
            or "leave letter" in text
        )

    def _should_force_creative_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        creative_cues = (
            "short story",
            "write a story",
            "invent a new sport",
            "create a new sport",
            "design a new sport",
            "write a poem",
            "startup idea",
            "business idea",
            "roast me",
            "motivational speech",
            "pep talk",
            "creative",
            "fiction",
        )
        if any(cue in text for cue in creative_cues):
            return True

        if text.startswith(("write", "invent", "create", "imagine", "compose")) and any(
            noun in text for noun in ("story", "poem", "sport", "character", "world", "idea", "startup", "business", "speech", "roast")
        ):
            return True
        return False

    def _extract_creative_theme(self, prompt: str, fallback: str) -> str:
        text = (prompt or "").strip().rstrip(".?!")
        if not text:
            return fallback

        # Remove common creative command prefixes to preserve the real subject.
        text = re.sub(
            r"^(?:write|create|compose|make|generate|tell|invent|imagine)\s+(?:a|an)?\s*(?:short\s+)?(?:poem|story|fiction|song)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip(" :,-")

        about_match = re.search(r"\babout\s+(.+)$", text, flags=re.IGNORECASE)
        if about_match:
            topic = about_match.group(1).strip()
            return topic if topic else fallback

        on_match = re.search(r"\bon\s+(.+)$", text, flags=re.IGNORECASE)
        if on_match:
            topic = on_match.group(1).strip()
            return topic if topic else fallback

        showing_match = re.search(r"\b(?:showing|depicting|describing|expressing)\s+(.+)$", text, flags=re.IGNORECASE)
        if showing_match:
            topic = showing_match.group(1).strip()
            return topic if topic else fallback

        of_match = re.search(r"\bof\s+(.+)$", text, flags=re.IGNORECASE)
        if of_match:
            topic = of_match.group(1).strip()
            return topic if topic else fallback

        if text:
            return text
        return fallback

    def _generate_short_story(self, theme: str) -> str:
        clean_theme = theme.strip().rstrip(".")
        return (
            f"In a quiet valley, a small robot named Nix met an old dragon named Ember while searching for a lost map of {clean_theme}. "
            "Nix was built for logic, and Ember trusted only instinct, so they argued at every turn. "
            "But when a storm blocked the mountain pass, they realized neither logic nor instinct alone was enough.\n\n"
            "Nix calculated the safest path through the cliffs, and Ember used her fire to light the way. "
            "Along the journey, Nix learned courage is not just about perfect plans, and Ember learned that patience can save strength. "
            "By dawn, they reached the hidden chamber where the map rested beneath glowing stones.\n\n"
            "Instead of taking the treasure, they used the map to guide lost travelers home. "
            "Soon the valley called them the Clockwork and Flame guardians, a pair that proved the best teams are built from differences."
        )

    def _generate_new_sport_with_rules(self, prompt: str) -> str:
        return (
            "Here is a new sport: SkyRing Relay.\n\n"
            "Concept: Two teams of 5 players compete in a circular field with three raised scoring rings. "
            "Players pass a soft flying disc and score by throwing it through different-height rings.\n\n"
            "Rules:\n"
            "1. Match length: 4 quarters of 6 minutes each.\n"
            "2. Scoring: low ring = 1 point, middle ring = 2 points, high ring = 3 points.\n"
            "3. A player may hold the disc for at most 4 seconds, then must pass or shoot.\n"
            "4. No physical tackling; defenders can only intercept passing lanes.\n"
            "5. Every team must make at least one pass to each teammate before a 3-point high-ring attempt.\n"
            "6. If the disc drops, possession switches to the other team at the drop spot.\n"
            "7. The team with the higher score at full time wins; tie goes to a 2-minute sudden-death round."
        )

    def _generate_short_poem(self, theme: str) -> str:
        clean_theme = theme.strip().rstrip(".")

        farmer_cues = (
            "farmer", "farm", "crop", "field", "harvest", "soil", "rain", "drought", "village",
        )
        struggle_cues = (
            "struggle", "struggling", "hardship", "poverty", "poor", "debt", "loss", "hunger",
        )
        lowered = clean_theme.lower()
        has_farmer_theme = any(cue in lowered for cue in farmer_cues)
        has_struggle_theme = any(cue in lowered for cue in struggle_cues)

        if has_farmer_theme and has_struggle_theme:
            return (
                "Before dawn breaks, he walks the waiting land,\n"
                "Dry cracks in the earth like lines upon his hand.\n"
                "He sows his hope where clouds forget to stay,\n"
                "And counts his debts at the end of every day.\n\n"
                "His children ask for books, for milk, for light,\n"
                "He hides his worry deep into the night.\n"
                "Yet when one tender shoot lifts through the clay,\n"
                "He calls it courage, and begins again next day."
            )

        if has_farmer_theme:
            return (
                "He wakes before the village learns the light,\n"
                "And turns the patient soil with all his might.\n"
                "The sun is harsh, the season often late,\n"
                "Yet still he plants, and trusts the hands of fate.\n\n"
                "At dusk he walks the furrows, row by row,\n"
                "Counting quiet dreams in every seed he sowed.\n"
                "Though storms may bend the fields from where they stood,\n"
                "His hope grows back like grain from buried wood."
            )

        return (
            f"On roads of {clean_theme}, soft lights appear,\n"
            "Where doubt grows quiet and hope leans near.\n"
            "A spark in the dark, a step in the rain,\n"
            "A heart learns to lose, then rises again.\n\n"
            "So carry your questions, your wonder, your flame,\n"
            "The sky keeps changing, but stars stay the same."
        )

    def _should_force_planning_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower().strip()
        if not text:
            return False

        planning_verbs = ("plan", "suggest", "prepare", "create")
        planning_terms = ("trip", "travel", "itinerary", "vacation", "holiday", "weekend getaway")

        if any(text.startswith(verb) for verb in planning_verbs) and any(term in text for term in planning_terms):
            return True

        if bool(re.search(r"\b(?:trip|itinerary|travel\s+plan)\s+(?:to|for|in)\b", text)):
            return True

        if bool(re.search(r"\b(?:visit|travel|vacation|holiday)\s+(?:to|in)\s+[a-z]", text)):
            return True

        if bool(re.search(r"\bvisit\s+[a-z]", text)) and any(term in text for term in ("trip", "itinerary", "day", "days", "weekend")):
            return True

        return "things to do in" in text

    def _looks_like_latest_news_query(self, text: str) -> bool:
        q = (text or "").lower().strip(" ?.,!")
        if not q:
            return False

        explicit_news_terms = ("news", "headline", "headlines", "current affairs", "latest updates")
        if any(term in q for term in explicit_news_terms):
            return True

        fragmented_latest_patterns = {
            "latest",
            "about latest",
            "the latest",
            "can you tell me the latest",
            "tell me the latest",
            "i am asking can you tell me",
        }
        if q in fragmented_latest_patterns:
            return True

        return bool(re.search(r"\blatest\b", q) and re.search(r"\b(?:tell|show|give|what|can)\b", q))

    def _is_incomplete_question(self, query: str) -> bool:
        q = query.lower().strip(" ?.,!")
        incomplete_patterns = [
            r"^who\s+is\s+the\s+ceo\s+of$",
            r"^the\s+ceo\s+of$",
            r"^ceo\s+of$",
            r"^who\s+is\s+the\s+founder\s+of$",
            r"^the\s+founder\s+of$",
            r"^founder\s+of$",
            r"^what\s+is$",
            r"^who\s+is$",
            r"^tell\s+me\s+about$",
            r"^details?\s+about$",
            r"^information\s+about$",
        ]
        return any(re.match(pattern, q) for pattern in incomplete_patterns)

    def _is_vague_query(self, query: str) -> bool:
        q = query.lower().strip(" ?.,!")
        vague = {
            "detail", "details", "detail about", "details about",
            "information", "information about", "about",
        }
        if q in vague:
            return True
        tokens = [t for t in re.split(r"\s+", q) if t]
        return len(tokens) <= 1 and q not in {"who", "what", "when", "where", "why", "how"}

    def _looks_like_truncated_entity(self, query: str) -> bool:
        q = query.lower().strip(" ?.,!")
        tokens = [t for t in re.split(r"\s+", q) if t]
        if len(tokens) < 2:
            return False

        # Common case from ASR where the last name is cut, e.g. "satya na".
        if len(tokens[-1]) <= 2 and tokens[-1].isalpha():
            # Do not treat normal sentence endings as truncated entities.
            non_truncated_short_words = {
                "a", "an", "am", "as", "at", "be", "by", "do", "go", "he", "i",
                "if", "in", "is", "it", "me", "my", "no", "of", "on", "or", "so",
                "to", "up", "us", "we",
            }
            if tokens[-1] in non_truncated_short_words:
                return False
            return True
        return False

    def _looks_like_math_query(self, text: str) -> bool:
        normalized = (text or "").lower()
        math_phrase_pattern = (
            r"\b(?:plus|minus|times|multiplied|divided|over|mod|sum|product|quotient|"
            r"calculate|compute|sqrt|square\s+root|cube\s+root|power|raised|squared|cubed|"
            r"percent|percentage|factorial|remainder|log|sin|cos|tan)\b"
        )
        if bool(re.search(math_phrase_pattern, normalized)):
            return True

        if bool(re.search(r"\bdifference\s+between\s+-?\d+(?:\.\d+)?\s+and\s+-?\d+(?:\.\d+)?\b", normalized)):
            return True

        normalized_text = normalized.replace("×", "*").replace("÷", "/").replace("−", "-")
        # Numeric expression signal, e.g. "15 * 3", "245 × 89", "200 x 30", or "100/4"
        if bool(re.search(r"\d\s*[+\-*/%]\s*\d", normalized_text)):
            return True
        if bool(re.search(r"\d\s*[x]\s*\d", normalized_text)):
            return True
        if bool(re.search(r"\d\s*%", normalized_text)):
            return True
        return bool(re.search(r"(?:sqrt|factorial|sin|cos|tan|log)\s*\(", normalized_text))

    def _get_programming_answer(self, query: str, features: Optional[Dict[str, Any]] = None) -> Optional[str]:
        q = (query or "").lower().strip()
        if not q:
            return None

        history = (features or {}).get("history") or []
        last_user_query = ""
        recent_user_queries: list[str] = []
        for item in history[-5:]:
            if isinstance(item, (list, tuple)) and item:
                recent_user_queries.append(str(item[0]).lower())

        if history:
            last_item = history[-1]
            if isinstance(last_item, (list, tuple)) and last_item:
                last_user_query = str(last_item[0]).lower()

        has_reverse_string_context = any(
            ("reverse" in user_q and "string" in user_q and ("java" in user_q or "stringbuilder" in user_q))
            for user_q in recent_user_queries
        )

        python_follow_up_request = (
            "python" in q
            and any(token in q for token in ("this", "it", "also", "same", "too"))
            and has_reverse_string_context
        )

        if python_follow_up_request or ("reverse" in q and "string" in q and "python" in q):
            return (
                "Yes. Here is a Python function to reverse a string:\n\n"
                "```python\n"
                "def reverse_string(text: str | None) -> str | None:\n"
                "    if text is None:\n"
                "        return None\n"
                "\n"
                "    chars = list(text)\n"
                "    left, right = 0, len(chars) - 1\n"
                "\n"
                "    while left < right:\n"
                "        chars[left], chars[right] = chars[right], chars[left]\n"
                "        left += 1\n"
                "        right -= 1\n"
                "\n"
                "    return \"\".join(chars)\n"
                "```\n\n"
                "Example: reverse_string(\"hello\") returns \"olleh\"."
            )

        reverse_string_follow_up = (
            "reverse" in q and "string" in q and "java" in q
        ) or (
            ("without" in q and "stringbuilder" in q)
            and ("reverse" in last_user_query and "string" in last_user_query and "java" in last_user_query)
        )

        if reverse_string_follow_up:
            if "without" in q and "stringbuilder" in q:
                return (
                    "Sure. Here is a Java function to reverse a string without using StringBuilder:\n\n"
                    "```java\n"
                    "public static String reverseString(String input) {\n"
                    "    if (input == null) {\n"
                    "        return null;\n"
                    "    }\n"
                    "\n"
                    "    char[] chars = input.toCharArray();\n"
                    "    int left = 0;\n"
                    "    int right = chars.length - 1;\n"
                    "\n"
                    "    while (left < right) {\n"
                    "        char temp = chars[left];\n"
                    "        chars[left] = chars[right];\n"
                    "        chars[right] = temp;\n"
                    "        left++;\n"
                    "        right--;\n"
                    "    }\n"
                    "\n"
                    "    return new String(chars);\n"
                    "}\n"
                    "```\n\n"
                    "Example: reverseString(\"hello\") returns \"olleh\"."
                )

            return (
                "Here is a Java function to reverse a string:\n\n"
                "```java\n"
                "public static String reverseString(String input) {\n"
                "    if (input == null) {\n"
                "        return null;\n"
                "    }\n"
                "    return new StringBuilder(input).reverse().toString();\n"
                "}\n"
                "```\n\n"
                "Example: reverseString(\"hello\") returns \"olleh\"."
            )

        if "rest" in q and "graphql" in q and ("difference" in q or "vs" in q or "compare" in q):
            return (
                "REST and GraphQL differ mainly in data access style.\n\n"
                "REST uses multiple endpoints (for example /users, /posts), and each endpoint returns a fixed shape.\n"
                "GraphQL usually uses one endpoint where the client asks for exactly the fields it needs.\n\n"
                "REST is often simpler to cache and reason about quickly. GraphQL is more flexible for complex UIs and avoids over-fetching/under-fetching."
            )

        if "stack" in q and "queue" in q and ("difference" in q or "explain" in q or "what is" in q):
            return (
                "A stack is LIFO (Last In, First Out): the last item added is removed first, like a stack of plates.\n"
                "A queue is FIFO (First In, First Out): the first item added is removed first, like people in a line.\n\n"
                "Common operations:\n"
                "- Stack: push, pop, peek\n"
                "- Queue: enqueue, dequeue, front/peek"
            )

        if (
            ("url shortener" in q or "short url" in q or "tinyurl" in q)
            and any(term in q for term in ("design", "scalable", "architecture", "system design", "how would"))
        ):
            return (
                "A scalable URL shortener design can be split into write path, read path, and analytics.\n\n"
                "Core components:\n"
                "1. API service: create short URL and redirect endpoint.\n"
                "2. ID generator: globally unique IDs (for example Snowflake-style IDs).\n"
                "3. Encoder: base62 to convert IDs into short codes.\n"
                "4. Metadata store: short_code -> long_url, expiry, user_id, created_at (NoSQL or sharded SQL).\n"
                "5. Cache layer: Redis for hot short_code lookups to reduce DB reads.\n"
                "6. CDN + edge redirects: faster global redirection.\n"
                "7. Async analytics pipeline: click events through queue (Kafka/RabbitMQ) to data warehouse.\n\n"
                "Scalability and reliability:\n"
                "- Use read replicas/sharding by short_code hash.\n"
                "- Keep redirect path lightweight and highly cached.\n"
                "- Add rate limiting and abuse detection (malicious links, spam domains).\n"
                "- Support custom aliases with uniqueness checks.\n"
                "- Use background cleanup for expired links.\n\n"
                "If you want, I can also provide database schema and API contract for this design."
            )

        return None

    def _extract_math_expression(self, text: str) -> str:
        expr = (text or "").lower().strip()
        if not expr:
            return ""

        expr = expr.replace(",", "")
        expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
        expr = re.sub(r"(?<=\d)\s*[x]\s*(?=\d|\()", " * ", expr)

        wrapper_patterns = [
            r"^(?:what(?:'s| is)|calculate|compute|solve|evaluate|find)\s+",
            r"^(?:how much is|what is the result of|what does)\s+",
            r"\s+(?:equal|equals|come to)\??$",
            r"\?$",
        ]
        for pattern in wrapper_patterns:
            expr = re.sub(pattern, "", expr, flags=re.IGNORECASE)

        replacements = [
            (r"\bmultiplied by\b", " * "),
            (r"\bdivided by\b", " / "),
            (r"\bto the power of\b", " ** "),
            (r"\braised to the power of\b", " ** "),
            (r"\braised to\b", " ** "),
            (r"\bpower of\b", " ** "),
            (r"\bplus\b", " + "),
            (r"\bminus\b", " - "),
            (r"\btimes\b", " * "),
            (r"\bover\b", " / "),
            (r"\bmodulo\b", " % "),
            (r"\bmod\b", " % "),
            (r"\bremainder of\b", " % "),
            (r"\bremainder when\b", " "),
        ]
        for pattern, replacement in replacements:
            expr = re.sub(pattern, replacement, expr, flags=re.IGNORECASE)

        expr = re.sub(r"\bthe\b", " ", expr)
        expr = re.sub(r"\s+", " ", expr).strip()

        expr = re.sub(r"\bsquare root of\s*", "sqrt(", expr)
        expr = re.sub(r"\bcube root of\s*", "cbrt(", expr)
        expr = re.sub(r"\bfactorial of\s*", "factorial(", expr)
        expr = re.sub(r"\b([0-9]+(?:\.[0-9]+)?)\s*squared\b", r"(\1**2)", expr)
        expr = re.sub(r"\b([0-9]+(?:\.[0-9]+)?)\s*cubed\b", r"(\1**3)", expr)
        expr = re.sub(r"\b(\d+(?:\.\d+)?)\s*percent of\s*(\d+(?:\.\d+)?)\b", r"((\1/100)*\2)", expr)
        expr = re.sub(r"\b(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)\b", r"((\1/100)*\2)", expr)
        expr = re.sub(r"\b(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)
        expr = re.sub(r"\bpi\b", "pi", expr)
        expr = re.sub(r"\be\b", "E", expr)

        # Close helper-function parentheses introduced by spoken forms.
        expr = self._close_named_function_calls(expr, "sqrt")
        expr = self._close_named_function_calls(expr, "cbrt")
        expr = self._close_named_function_calls(expr, "factorial")

        expr = re.sub(r"[^0-9a-zA-Z+\-*/%^().,_\s]", " ", expr)
        expr = re.sub(r"\s+", " ", expr).strip()
        return expr

    def _close_named_function_calls(self, expr: str, func_name: str) -> str:
        pattern = rf"\b{func_name}\(([^()]+?)(?=(?:\s[+\-*/%^]|$))"
        while True:
            updated = re.sub(pattern, rf"{func_name}(\1)", expr)
            if updated == expr:
                return expr
            expr = updated

    def _evaluate_math_expression(self, expr: str) -> Optional[str]:
        transformations = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        local_dict = {
            "sqrt": lambda value: math.sqrt(float(value)),
            "cbrt": lambda value: float(value) ** (1 / 3),
            "factorial": lambda value: math.factorial(int(value)),
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log": math.log10,
            "ln": math.log,
            "pi": math.pi,
            "E": math.e,
        }
        try:
            result = parse_expr(expr, local_dict=local_dict, transformations=transformations, evaluate=True)
            numeric_result = result.evalf() if hasattr(result, "evalf") else result
            if getattr(numeric_result, "is_infinite", False):
                return None
            result_value = float(numeric_result)
            if result_value.is_integer():
                return str(int(result_value))
            return f"{result_value:.10f}".rstrip("0").rstrip(".")
        except (SympifyError, SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None

    def _generate_leave_email(self, prompt: str) -> str:
        lowered = (prompt or "").lower()
        duration_match = re.search(r"for\s+([a-z0-9\s-]+?)\s+(?:day|days|week|weeks)", lowered)
        date_match = re.search(r"from\s+([a-z0-9 ,/-]+?)\s+to\s+([a-z0-9 ,/-]+)", lowered)
        reason_match = re.search(r"because(?:\s+of)?\s+(.+)$", prompt, flags=re.IGNORECASE)

        subject = "Leave Request"
        if duration_match:
            subject = f"Leave Request for {duration_match.group(1).strip().title()} Days"
        elif date_match:
            subject = f"Leave Request from {date_match.group(1).strip().title()} to {date_match.group(2).strip().title()}"

        reason = "due to a personal matter"
        if reason_match:
            extracted_reason = reason_match.group(1).strip().rstrip(".")
            if extracted_reason.lower().startswith(("due to", "because of", "for", "on account of")):
                reason = extracted_reason
            else:
                reason = f"due to {extracted_reason}"

        body_lines = [
            f"Subject: {subject}",
            "",
            "Dear Manager,",
            "",
            f"I hope you are doing well. I am writing to request leave {reason}.",
        ]

        if date_match:
            body_lines.append(
                f"I would like to request leave from {date_match.group(1).strip()} to {date_match.group(2).strip()}."
            )
        elif duration_match:
            body_lines.append(
                f"I would like to request leave for {duration_match.group(1).strip()} days."
            )
        else:
            body_lines.append("I would like to request leave for the required period.")

        body_lines.extend(
            [
                "I will ensure that my current responsibilities are managed before my absence and will coordinate with the team as needed.",
                "",
                "Kindly consider and approve my request.",
                "",
                "Sincerely,",
                "[Your Name]",
            ]
        )
        return "\n".join(body_lines)

    def _generate_generic_email(self, prompt: str) -> str:
        topic = self._extract_drafting_topic(prompt, fallback="the requested matter")
        return "\n".join(
            [
                f"Subject: Regarding {topic.title()}",
                "",
                "Dear Sir/Madam,",
                "",
                f"I hope you are doing well. I am writing regarding {topic}.",
                "Please let me know if any further information is required from my side.",
                "",
                "Sincerely,",
                "[Your Name]",
            ]
        )

    def _generate_generic_letter(self, prompt: str) -> str:
        topic = self._extract_drafting_topic(prompt, fallback="the requested matter")
        return "\n".join(
            [
                f"Here is a professional draft about {topic}:",
                "",
                "Dear Sir/Madam,",
                "",
                f"I am writing with regard to {topic}.",
                "I would appreciate your kind consideration on this matter.",
                "",
                "Yours sincerely,",
                "[Your Name]",
            ]
        )

    def _extract_drafting_topic(self, prompt: str, fallback: str) -> str:
        text = (prompt or "").strip()
        if not text:
            return fallback

        cleaned = re.sub(
            r"^(?:write|draft|compose|create|prepare)\s+(?:a|an)?\s*(?:professional\s+)?(?:email|letter|application|message)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"^[\s:.-]+", "", cleaned).strip().rstrip(".")
        return cleaned or fallback

    def _generate_trip_plan(self, prompt: str) -> str:
        destination = self._extract_trip_destination(prompt)
        day_count = self._extract_trip_days(prompt)
        travel_style = self._extract_trip_style(prompt)
        budget_info = self._extract_trip_budget(prompt)
        if not destination:
            destination = "your destination"
        if not day_count:
            day_count = 2 if "weekend" in prompt.lower() else 3

        pace = "relaxed" if day_count <= 2 else "balanced"
        style_label = self._trip_style_label(travel_style)
        budget_label = self._trip_budget_label(budget_info)
        intro = (
            f"Here is a {day_count}-day {pace} trip plan for {destination}:"
            if destination != "your destination"
            else f"Here is a {day_count}-day {pace} trip plan:"
        )

        highlights = self._destination_highlights(destination)
        itinerary_lines = [intro, f"Style: {style_label}", f"Budget: {budget_label}", ""]
        for day_number in range(1, day_count + 1):
            morning, afternoon, evening = self._trip_day_plan(
                day_number,
                day_count,
                destination,
                highlights,
                travel_style,
            )
            itinerary_lines.extend(
                [
                    f"Day {day_number}:",
                    f"Morning: {morning}",
                    f"Afternoon: {afternoon}",
                    f"Evening: {evening}",
                    "",
                ]
            )

        hotel_suggestions = self._hotel_suggestions(destination, budget_info, travel_style)
        transport_suggestions = self._transport_suggestions(destination, budget_info)
        itinerary_lines.extend(
            [
                "Hotel suggestions:",
                f"1. {hotel_suggestions[0]}",
                f"2. {hotel_suggestions[1]}",
                "",
                "Transport suggestions:",
                f"1. {transport_suggestions[0]}",
                f"2. {transport_suggestions[1]}",
                f"3. {transport_suggestions[2]}",
                "",
                "Travel tips:",
                f"Best approach: keep transport and hotel near the main city center in {destination}.",
                self._style_tip(travel_style),
                self._budget_tip(day_count, budget_info, travel_style),
                "Try local food during the evening slot and keep one flexible hour each day for rest or shopping.",
            ]
        )
        return "\n".join(itinerary_lines).strip()

    def _extract_trip_destination(self, prompt: str) -> Optional[str]:
        text = (prompt or "").strip().rstrip(".?!")
        if not text:
            return None

        match = re.search(
            r"\bvisit\s+([A-Za-z][A-Za-z\s]+?)(?:\s+(?:for|with|under|within|around|about|on|in)\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().title()

        match = re.search(
            r"\bto\s+([A-Za-z][A-Za-z\s]+?)(?:\s+(?:for|with|under|within|around|about|on|in)\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().title()

        match = re.search(
            r"\bin\s+([A-Za-z][A-Za-z\s]+?)(?:\s+(?:for|with|under|within|around|about|on)\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().title()

        match = re.search(
            r"\bfor\s+([A-Za-z][A-Za-z\s]+?)\s+for\s+(?:\d+|one|two|three|four|five|six|seven)\s*(?:day|days|night|nights)\b",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().title()

        match = re.search(r"\bfor\s+([A-Za-z][A-Za-z\s]+)$", text)
        if match and "day" not in match.group(1).lower():
            return match.group(1).strip().title()
        return None

    def _extract_trip_days(self, prompt: str) -> Optional[int]:
        lowered = (prompt or "").lower()
        if "weekend" in lowered:
            return 2

        numeric_match = re.search(r"\b(\d+)\s*[- ]?(?:day|days|night|nights)\b", lowered)
        if numeric_match:
            return max(1, min(7, int(numeric_match.group(1))))

        word_to_days = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
        }
        for word, day_count in word_to_days.items():
            if re.search(rf"\b{word}\s+(?:day|days|night|nights)\b", lowered):
                return day_count
        return None

    def _extract_trip_style(self, prompt: str) -> str:
        lowered = (prompt or "").lower()
        if any(token in lowered for token in ("family", "kids", "children", "parents")):
            return "family"
        if any(token in lowered for token in ("solo", "alone", "myself", "backpacking", "backpacker")):
            return "solo"
        if any(token in lowered for token in ("couple", "honeymoon", "partner", "wife", "husband", "romantic")):
            return "couple"
        return "general"

    def _extract_trip_budget(self, prompt: str) -> Dict[str, Any]:
        lowered = (prompt or "").lower()
        budget_tier = "mid-range"
        explicit_budget = any(token in lowered for token in ("low budget", "budget trip", "cheap", "affordable", "economy", "backpacking"))
        explicit_luxury = any(token in lowered for token in ("luxury", "premium", "high budget", "5 star", "five star"))
        explicit_mid = any(token in lowered for token in ("mid budget", "moderate", "standard", "comfortable budget"))

        if explicit_budget:
            budget_tier = "budget"
        if explicit_luxury:
            budget_tier = "luxury"
        if explicit_mid:
            budget_tier = "mid-range"

        amount_match = re.search(
            r"(?:under|within|around|about|budget(?:\s+of)?)\s*(?:inr|rs\.?|rupees)?\s*([0-9][0-9,]*)",
            lowered,
        )
        if not amount_match:
            amount_match = re.search(r"(?:inr|rs\.?|rupees)\s*([0-9][0-9,]*)", lowered)

        amount_value: Optional[int] = None
        if amount_match:
            amount_value = int(amount_match.group(1).replace(",", ""))
            if explicit_budget:
                budget_tier = "budget"
            elif explicit_luxury:
                budget_tier = "luxury"
            elif amount_value <= 40000:
                budget_tier = "budget"
            elif amount_value >= 100000:
                budget_tier = "luxury"
            else:
                budget_tier = "mid-range"

        return {"tier": budget_tier, "amount": amount_value}

    def _trip_style_label(self, travel_style: str) -> str:
        labels = {
            "family": "Family-friendly",
            "solo": "Solo traveler",
            "couple": "Couple",
            "general": "General",
        }
        return labels.get(travel_style, "General")

    def _trip_budget_label(self, budget_info: Dict[str, Any]) -> str:
        tier = str(budget_info.get("tier", "mid-range"))
        amount = budget_info.get("amount")
        tier_text = {
            "budget": "Budget",
            "mid-range": "Mid-range",
            "luxury": "Luxury",
        }.get(tier, "Mid-range")
        if amount:
            return f"{tier_text} (around INR {amount:,} total)"
        return tier_text

    def _destination_highlights(self, destination: str) -> Dict[str, list[str]]:
        destination_key = (destination or "").strip().lower()
        highlights = {
            "jaipur": {
                "arrival": ["exploring the local market", "Albert Hall Museum", "a walk around the old city"],
                "core": ["Amber Fort", "City Palace", "Jantar Mantar", "Hawa Mahal", "Nahargarh Fort", "Jal Mahal view"],
                "food": ["a Rajasthani thali dinner", "a rooftop cafe stop", "shopping for handicrafts and textiles"],
            },
            "shimla": {
                "arrival": ["a stroll on Mall Road", "the Christ Church area", "the Ridge viewpoint"],
                "core": ["Jakhoo Temple", "Kufri excursion", "The Ridge", "Lakkar Bazaar", "Viceregal Lodge", "scenic cafe stops"],
                "food": ["a Himachali dinner", "a slow cafe evening", "shopping for woollens and souvenirs"],
            },
            "delhi": {
                "arrival": ["an evening around Connaught Place", "India Gate lawns", "a walk in Lodhi Garden"],
                "core": ["Red Fort", "Qutub Minar", "Humayun's Tomb", "Lotus Temple", "Akshardham", "Chandni Chowk"],
                "food": ["a North Indian dinner", "a street-food tasting session", "shopping in Janpath or Khan Market"],
            },
            "mumbai": {
                "arrival": ["a Marine Drive sunset walk", "Gateway of India area", "a Colaba Causeway stroll"],
                "core": ["Gateway of India", "Elephanta Caves", "Chhatrapati Shivaji Maharaj Terminus", "Siddhivinayak Temple", "Juhu Beach", "Bandra Bandstand"],
                "food": ["a coastal-style dinner", "a cafe stop in Bandra", "shopping at Colaba Causeway"],
            },
            "goa": {
                "arrival": ["a beachside walk", "an old Goa church visit", "a relaxed market stroll"],
                "core": ["Calangute Beach", "Baga Beach", "Basilica of Bom Jesus", "Fort Aguada", "Anjuna", "Dona Paula"],
                "food": ["a Goan seafood dinner", "a sunset shack session", "shopping at a local flea market"],
            },
            "manali": {
                "arrival": ["an old Manali walk", "Mall Road Manali", "a riverside cafe break"],
                "core": ["Hadimba Temple", "Solang Valley", "Vashisht Temple", "Jogini Falls", "Naggar Castle", "Atal Tunnel viewpoints"],
                "food": ["a Himachali meal", "a cozy mountain cafe stop", "shopping for woollens"],
            },
            "udaipur": {
                "arrival": ["a Pichola lakeside walk", "Bagore Ki Haveli area", "an old city stroll"],
                "core": ["City Palace Udaipur", "Lake Pichola boat ride", "Sajjangarh Monsoon Palace", "Saheliyon Ki Bari", "Jagdish Temple", "Fateh Sagar Lake"],
                "food": ["a Rajasthani dinner", "a rooftop lake-view cafe", "shopping for handicrafts"],
            },
            "agra": {
                "arrival": ["an evening in Sadar Bazaar", "Mehtab Bagh area", "a heritage market walk"],
                "core": ["Taj Mahal", "Agra Fort", "Itmad-ud-Daulah", "Mehtab Bagh", "Fatehpur Sikri", "Kinari Bazaar"],
                "food": ["a Mughlai dinner", "a sweets tasting session", "shopping for marble craft"],
            },
            "varanasi": {
                "arrival": ["an evening ghat walk", "Dashashwamedh area", "a lane walk in old Kashi"],
                "core": ["Kashi Vishwanath Temple", "Dashashwamedh Ghat", "Assi Ghat", "Sarnath", "Ramnagar Fort", "boat ride on the Ganga"],
                "food": ["a local Banarasi meal", "a kachori and chai stop", "shopping for Banarasi textiles"],
            },
            "kolkata": {
                "arrival": ["a Park Street walk", "Prinsep Ghat sunset", "a tram-line neighborhood stroll"],
                "core": ["Victoria Memorial", "Howrah Bridge", "Dakshineswar Temple", "Indian Museum", "Kumartuli", "College Street"],
                "food": ["a Bengali dinner", "a coffee house stop", "shopping for books and local crafts"],
            },
            "chennai": {
                "arrival": ["a Marina Beach walk", "an evening in Mylapore", "a cultural district stroll"],
                "core": ["Marina Beach", "Kapaleeshwarar Temple", "Santhome Basilica", "Fort St. George", "DakshinaChitra", "Besant Nagar beach"],
                "food": ["a South Indian dinner", "a filter coffee cafe stop", "shopping in T. Nagar"],
            },
            "hyderabad": {
                "arrival": ["a Charminar area walk", "a Hussain Sagar evening", "a local market stroll"],
                "core": ["Charminar", "Golconda Fort", "Salar Jung Museum", "Chowmahalla Palace", "Hussain Sagar", "Ramoji Film City"],
                "food": ["a Hyderabadi biryani dinner", "an Irani chai break", "shopping for pearls and local crafts"],
            },
            "pune": {
                "arrival": ["an evening in Koregaon Park", "a Shaniwar Wada area walk", "a relaxed old-city market stroll"],
                "core": ["Shaniwar Wada", "Aga Khan Palace", "Sinhagad Fort", "Dagdusheth Halwai Ganpati", "Pataleshwar Cave Temple", "Khadakwasla"],
                "food": ["a Maharashtrian dinner", "a cafe stop in FC Road area", "shopping in local markets"],
            },
            "bengaluru": {
                "arrival": ["an MG Road walk", "a Cubbon Park stroll", "a cafe hop in Indiranagar"],
                "core": ["Lalbagh Botanical Garden", "Bangalore Palace", "Cubbon Park", "Vidhana Soudha", "ISKCON Temple", "Nandi Hills"],
                "food": ["a Karnataka-style dinner", "a microbrewery or cafe session", "shopping in commercial areas"],
            },
            "bangalore": {
                "arrival": ["an MG Road walk", "a Cubbon Park stroll", "a cafe hop in Indiranagar"],
                "core": ["Lalbagh Botanical Garden", "Bangalore Palace", "Cubbon Park", "Vidhana Soudha", "ISKCON Temple", "Nandi Hills"],
                "food": ["a Karnataka-style dinner", "a microbrewery or cafe session", "shopping in commercial areas"],
            },
        }

        if destination_key in highlights:
            return highlights[destination_key]

        dynamic = self._fetch_destination_highlights(destination)
        if dynamic:
            return dynamic

        city = destination if destination and destination != "your destination" else "the city"
        return {
            "arrival": [f"exploring the main market in {city}", f"a heritage or cultural stop in {city}", f"a central neighborhood walk in {city}"],
            "core": [f"a top attraction in {city}", f"a popular cultural site in {city}", f"a scenic viewpoint in {city}", f"a food street in {city}", f"a museum or fort in {city}", f"a shopping district in {city}"],
            "food": [f"a local specialty meal in {city}", f"time at a well-rated cafe in {city}", f"shopping for local souvenirs in {city}"],
        }

    def _fetch_destination_highlights(self, destination: str) -> Optional[Dict[str, list[str]]]:
        city = (destination or "").strip()
        if not city or city.lower() == "your destination":
            return None

        titles = self._wikipedia_search_titles(f"tourist attractions in {city}", limit=10)
        if len(titles) < 4:
            titles = self._wikipedia_search_titles(f"things to do in {city}", limit=10)

        attractions: list[str] = []
        ignored_fragments = (
            "district", "state", "india", "airport", "railway", "weather",
            "population", "history", "economy", "language", "demographics",
            "list of", "outline of", "index of",
        )
        for title in titles:
            title_clean = title.strip()
            title_key = title_clean.lower()
            if not title_clean:
                continue
            if city.lower() in {"goa", "delhi", "mumbai", "pune", "kolkata", "chennai", "hyderabad", "bengaluru", "bangalore"} and title_key == city.lower():
                continue
            if any(fragment in title_key for fragment in ignored_fragments):
                continue
            if title_clean not in attractions:
                attractions.append(title_clean)
            if len(attractions) >= 6:
                break

        if len(attractions) < 3:
            return None

        return {
            "arrival": [f"a gentle walk around central {city}", attractions[0], attractions[1]],
            "core": attractions + [f"a popular market in {city}", f"a scenic viewpoint in {city}"],
            "food": [f"a local specialty meal in {city}", f"a well-rated cafe in {city}", f"shopping for local souvenirs in {city}"],
        }

    def _wikipedia_search_titles(self, query: str, limit: int = 10) -> list[str]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(limit, 20)),
                "format": "json",
            }
        )
        url = f"https://en.wikipedia.org/w/api.php?{params}"
        try:
            timeout = int(getattr(config, "SEARCH_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            results = ((payload or {}).get("query") or {}).get("search") or []
            return [str(item.get("title", "")).strip() for item in results if item.get("title")]
        except Exception as exc:
            logger.info("Wikipedia search failed for '%s': %s", query, exc)
            return []

    def _trip_day_plan(
        self,
        day_number: int,
        day_count: int,
        destination: str,
        highlights: Dict[str, list[str]],
        travel_style: str,
    ) -> tuple[str, str, str]:
        arrival = highlights["arrival"]
        core = highlights["core"]
        food = highlights["food"]
        style_activity = {
            "family": "Include one kid-friendly stop and a short break in between.",
            "solo": "Keep one independent exploration window for local lanes and cafes.",
            "couple": "Reserve a scenic photo stop and a quiet sunset break.",
            "general": "Keep at least one flexible hour for rest.",
        }
        style_hint = style_activity.get(travel_style, style_activity["general"])

        if day_number == 1:
            return (
                f"Arrive in {destination}, settle in, and begin with {arrival[0]}.",
                f"Start with {arrival[1]} and then head to {core[0]} if time allows.",
                f"Unwind with {food[0]} and {food[1]}. {style_hint}"
            )

        if day_number == day_count:
            return (
                f"Keep the morning light with {core[(day_number - 1) % len(core)]}.",
                f"Use the afternoon for {food[2]} and any missed stops.",
                "Wrap up early, pack comfortably, and leave buffer time for departure."
            )

        return (
            f"Visit {core[(day_number - 1) % len(core)]} and {core[day_number % len(core)]}.",
            f"Continue with {core[(day_number + 1) % len(core)]} and a relaxed lunch break.",
            f"Spend the evening with {food[(day_number - 1) % len(food)]}. {style_hint}"
        )

    def _hotel_suggestions(self, destination: str, budget_info: Dict[str, Any], travel_style: str) -> tuple[str, str]:
        tier = str(budget_info.get("tier", "mid-range"))
        destination_label = destination if destination and destination != "your destination" else "the city center"

        tier_map = {
            "budget": (
                f"Choose clean 2-star or 3-star stays near {destination_label} market area for easier local commute.",
                "Prioritize free breakfast and strong reviews for cleanliness and safety."
            ),
            "mid-range": (
                f"Pick a well-rated 3-star or 4-star hotel close to major attractions in {destination_label}.",
                "Look for breakfast, late check-in, and flexible cancellation."
            ),
            "luxury": (
                f"Book a premium 4-star or 5-star property in a central and scenic zone of {destination_label}.",
                "Select stays with concierge support and private transfer options for smoother travel."
            ),
        }
        base_first, base_second = tier_map.get(tier, tier_map["mid-range"])

        style_note = {
            "family": "For family trips, prefer a family room, lift access, and an in-house restaurant.",
            "solo": "For solo trips, pick a stay near public transport with secure entry and 24x7 desk support.",
            "couple": "For couple trips, prefer a quieter boutique stay with good ambience and view-facing rooms.",
            "general": "Choose a location that keeps most sightseeing points within short travel time.",
        }
        return base_first, f"{base_second} {style_note.get(travel_style, style_note['general'])}"

    def _transport_suggestions(self, destination: str, budget_info: Dict[str, Any]) -> tuple[str, str, str]:
        tier = str(budget_info.get("tier", "mid-range"))
        destination_key = (destination or "").strip().lower()

        if destination_key == "jaipur":
            base = [
                "Reach Jaipur by flight or train; both are convenient for city access.",
                "Use metro, auto-rickshaw, and app cabs for local travel between nearby attractions.",
                "Keep one half-day cab block for Amber Fort and other farther spots."
            ]
        elif destination_key == "shimla":
            base = [
                "Reach via Chandigarh/Kalka and continue by road or toy train based on comfort and time.",
                "Use local cabs for point-to-point travel because hilly routes can be steep for long walks.",
                "Plan Kufri and nearby viewpoints as one combined local excursion."
            ]
        else:
            base = [
                "Choose rail or flight based on distance and total transit time.",
                "Use app cabs or trusted local taxis for major city transfers.",
                "Group nearby attractions on the same day to reduce travel time and cost."
            ]

        if tier == "budget":
            base[1] = f"{base[1]} Prefer public transport and shared cabs wherever practical."
        elif tier == "luxury":
            base[1] = f"{base[1]} Consider a dedicated private cab for full-day convenience."

        return base[0], base[1], base[2]

    def _style_tip(self, travel_style: str) -> str:
        tips = {
            "family": "Family tip: keep activity slots shorter and include hydration and snack breaks for kids.",
            "solo": "Solo tip: share live location with a trusted contact and keep one offline map ready.",
            "couple": "Couple tip: reserve one special dinner or sunset viewpoint in advance.",
            "general": "Tip: keep one attraction optional each day so the plan stays flexible.",
        }
        return tips.get(travel_style, tips["general"])

    def _budget_tip(self, day_count: int, budget_info: Dict[str, Any], travel_style: str) -> str:
        tier = str(budget_info.get("tier", "mid-range"))
        amount = budget_info.get("amount")
        traveler_factor = 1.0
        if travel_style == "family":
            traveler_factor = 2.2
        elif travel_style == "couple":
            traveler_factor = 1.7

        daily_estimate_map = {
            "budget": (2500, 4500),
            "mid-range": (4500, 8500),
            "luxury": (8500, 18000),
        }
        low, high = daily_estimate_map.get(tier, daily_estimate_map["mid-range"])
        adjusted_low = int(low * traveler_factor)
        adjusted_high = int(high * traveler_factor)

        if amount:
            return (
                f"Budget tip: with INR {amount:,} total, keep daily spending near INR {max(1, amount // max(1, day_count)):,} and pre-book major tickets."
            )
        return (
            f"Budget tip: expected daily spend is around INR {adjusted_low:,} to INR {adjusted_high:,} for this {self._trip_style_label(travel_style).lower()} plan."
        )

    def _extract_relation_question(self, query: str) -> Optional[Dict[str, str]]:
        q = query.lower().strip(" ?.,!")
        patterns = [
            (r"^(?:who\s+is\s+)?(?:the\s+)?ceo\s+of\s+(.+)$", "ceo"),
            (r"^(?:who\s+is\s+)?(?:the\s+)?founder\s+of\s+(.+)$", "founder"),
            (r"^(?:what\s+is\s+)?(?:the\s+)?capital\s+of\s+(.+)$", "capital"),
            (r"^(?:who\s+is\s+)?(?:the\s+)?president\s+of\s+(.+)$", "president"),
            (r"^(?:who\s+is\s+)?(?:the\s+)?prime\s+minister\s+of\s+(.+)$", "prime_minister"),
        ]
        for pattern, relation in patterns:
            match = re.match(pattern, q)
            if match:
                entity = match.group(1).strip(" ?.,!")
                if entity:
                    return {"relation": relation, "entity": entity}
        return None

    def _fetch_relation_answer(self, relation: str, entity_name: str) -> Optional[str]:
        property_map = {
            "ceo": ("P169", "The CEO of {entity} is {value}."),
            "founder": ("P112", "The founder of {entity} is {value}."),
            "capital": ("P36", "The capital of {entity} is {value}."),
            "president": ("P35", "The president of {entity} is {value}."),
            "prime_minister": ("P6", "The prime minister of {entity} is {value}."),
        }
        if relation not in property_map:
            return None

        entity_id = self._search_wikidata_entity_id(entity_name)
        if not entity_id:
            return None

        prop, template = property_map[relation]
        value = self._query_wikidata_property(entity_id, prop)
        if not value:
            return None
        return template.format(entity=entity_name.title(), value=value)

    def _search_wikidata_entity_id(self, entity_name: str) -> Optional[str]:
        params = urllib.parse.urlencode(
            {
                "action": "wbsearchentities",
                "search": entity_name,
                "language": "en",
                "format": "json",
                "limit": 1,
            }
        )
        url = f"https://www.wikidata.org/w/api.php?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            results = payload.get("search") or []
            if not results:
                return None
            return str(results[0].get("id", "")).strip() or None
        except Exception as exc:
            logger.info("Wikidata entity search failed for '%s': %s", entity_name, exc)
            return None

    def _query_wikidata_property(self, entity_id: str, property_id: str) -> Optional[str]:
        sparql = (
            "SELECT ?valueLabel WHERE { "
            f"wd:{entity_id} wdt:{property_id} ?value . "
            "SERVICE wikibase:label { bd:serviceParam wikibase:language 'en'. } "
            "} LIMIT 1"
        )
        params = urllib.parse.urlencode({"format": "json", "query": sparql})
        url = f"https://query.wikidata.org/sparql?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            bindings = (((payload or {}).get("results") or {}).get("bindings") or [])
            if not bindings:
                return None
            return str(bindings[0].get("valueLabel", {}).get("value", "")).strip() or None
        except Exception as exc:
            logger.info("Wikidata property query failed for %s/%s: %s", entity_id, property_id, exc)
            return None

    def _fetch_factual_answer(self, query: str) -> Optional[str]:
        """Best-effort factual answer pipeline for general questions."""
        direct = self._fetch_wikipedia_summary(query)
        if direct and self._text_matches_query_focus(direct, query):
            return direct

        # Try Wikipedia search first to resolve titles from natural questions.
        title = self._search_wikipedia_title(query)
        if title and self._text_matches_query_focus(title, query):
            by_title = self._fetch_wikipedia_summary(title)
            if by_title and self._text_matches_query_focus(by_title, query):
                return by_title

        # Try SerpAPI for web results if API key is configured.
        if getattr(config, "SERP_API_ENABLED", False) and getattr(config, "SERP_API_KEY", ""):
            serp_answer = self._fetch_serp_api_answer(query)
            if serp_answer and self._text_matches_query_focus(serp_answer, query):
                return serp_answer

        # Last fallback: DuckDuckGo instant answer (text-only).
        duck_answer = self._fetch_duckduckgo_answer(query)
        if duck_answer and self._text_matches_query_focus(duck_answer, query):
            return duck_answer
        return None

    def _extract_query_focus_terms(self, query: str) -> list[str]:
        normalized = re.sub(r"[^a-z0-9\s]", " ", (query or "").lower())
        stop_words = {
            "what", "who", "when", "where", "why", "how", "does", "do", "did",
            "is", "are", "was", "were", "the", "a", "an", "of", "for", "to",
            "and", "in", "on", "at", "about", "tell", "me", "explain", "work",
            "works", "working", "latest", "news",
        }
        terms = [token for token in normalized.split() if len(token) >= 3 and token not in stop_words]
        return list(dict.fromkeys(terms))

    def _text_matches_query_focus(self, candidate: str, query: str) -> bool:
        terms = self._extract_query_focus_terms(query)
        if not terms:
            return True

        haystack = (candidate or "").lower()
        matches = sum(1 for term in terms if term in haystack)

        if len(terms) == 1:
            return matches == 1
        return matches >= 1

    def _fetch_wikipedia_summary(self, query: str) -> Optional[str]:
        """Return a concise Wikipedia-style summary for factual questions."""
        if not query:
            return None

        title = query.replace(" ", "_")
        encoded_title = urllib.parse.quote(title)
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"

        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            extract = str(payload.get("extract", "")).strip()
            if not extract:
                return None

            max_chars = int(getattr(config, "FACT_ANSWER_MAX_CHARS", 420))
            if len(extract) > max_chars:
                cutoff = extract.rfind(".", 0, max_chars)
                if cutoff > 80:
                    extract = extract[:cutoff + 1]
                else:
                    extract = extract[:max_chars].rstrip() + "..."
            return extract
        except urllib.error.HTTPError as exc:
            logger.info("Wikipedia summary not found for '%s': %s", query, exc)
        except Exception as exc:
            logger.warning("Wikipedia summary lookup failed for '%s': %s", query, exc)
        return None

    def _search_wikipedia_title(self, query: str) -> Optional[str]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 1,
                "format": "json",
            }
        )
        url = f"https://en.wikipedia.org/w/api.php?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            items = (((payload or {}).get("query") or {}).get("search") or [])
            if not items:
                return None
            return str(items[0].get("title", "")).strip() or None
        except Exception as exc:
            logger.info("Wikipedia title search failed for '%s': %s", query, exc)
            return None

    def _fetch_duckduckgo_answer(self, query: str) -> Optional[str]:
        params = urllib.parse.urlencode(
            {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
                "no_redirect": 1,
            }
        )
        url = f"https://api.duckduckgo.com/?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            abstract = str(payload.get("AbstractText", "")).strip()
            if not abstract:
                related = payload.get("RelatedTopics") or []
                if related and isinstance(related[0], dict):
                    abstract = str(related[0].get("Text", "")).strip()

            if not abstract:
                return None

            max_chars = int(getattr(config, "FACT_ANSWER_MAX_CHARS", 420))
            if len(abstract) > max_chars:
                cutoff = abstract.rfind(".", 0, max_chars)
                if cutoff > 80:
                    abstract = abstract[:cutoff + 1]
                else:
                    abstract = abstract[:max_chars].rstrip() + "..."
            return self._clean_factual_snippet(abstract)
        except Exception as exc:
            logger.info("DuckDuckGo answer lookup failed for '%s': %s", query, exc)
            return None

    def _fetch_serp_api_answer(self, query: str) -> Optional[str]:
        """Fetch factual answer from SerpAPI (Google Search wrapper, requires API key in config)."""
        if not query:
            return None

        api_key = getattr(config, "SERP_API_KEY", "").strip()
        if not api_key:
            return None

        params = urllib.parse.urlencode(
            {
                "q": query,
                "api_key": api_key,
            }
        )
        url = f"https://serpapi.com/search?{params}"
        try:
            timeout = int(getattr(config, "SERP_API_TIMEOUT", 8))
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "NovaVoiceAssistant/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            # Extract first organic search result snippet.
            results = payload.get("organic_results") or []
            if results:
                first_result = results[0]
                snippet = str(first_result.get("snippet", "")).strip()
                if snippet:
                    max_chars = int(getattr(config, "FACT_ANSWER_MAX_CHARS", 420))
                    if len(snippet) > max_chars:
                        cutoff = snippet.rfind(".", 0, max_chars)
                        if cutoff > 80:
                            snippet = snippet[:cutoff + 1]
                        else:
                            snippet = snippet[:max_chars].rstrip() + "..."
                    return self._clean_factual_snippet(snippet)

            return None
        except urllib.error.HTTPError as exc:
            logger.info("SerpAPI search failed for '%s' (HTTP %s): %s", query, exc.code, exc.reason)
        except Exception as exc:
            logger.info("SerpAPI answer lookup failed for '%s': %s", query, exc)
        return None

    def _clean_factual_snippet(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return cleaned

        cleaned = re.sub(r"^(?:the\s+short\s+answer|short\s+answer|quick\s+answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _should_force_weather_intent(self, features: Dict[str, Any]) -> bool:
        text = (features.get("cleaned") or features.get("original", "")).lower()
        if any(word in text for word in ("recommend", "suggest", "movie", "film", "book", "song", "playlist")):
            return False

        weather_query_cues = (
            "weather", "temperature", "forecast", "humidity",
            "what's the weather", "what is the weather", "how is the weather",
        )
        if any(cue in text for cue in weather_query_cues):
            return True

        weather_terms = {
            "weather", "temperature", "forecast", "rain", "snow", "sunny",
            "cloudy", "humidity", "wind", "umbrella", "cold", "hot",
        }
        location_hint = self._infer_location_from_text(features.get("original", "") or "")
        return bool(location_hint and any(term in text for term in weather_terms))

    def _recommend_movies_by_weather(self, mood: str) -> str:
        picks = {
            "rainy": ["The Shawshank Redemption", "The Intern", "Before Sunrise"],
            "hot": ["Mad Max: Fury Road", "The Martian", "Chef"],
            "cold": ["The Grand Budapest Hotel", "The Holiday", "Klaus"],
            "windy": ["Interstellar", "The Secret Life of Walter Mitty", "Life of Pi"],
            "any": ["The Pursuit of Happyness", "Hidden Figures", "The Peanut Butter Falcon"],
        }
        selected = picks.get(mood, picks["any"])
        mood_label = mood if mood != "any" else "any"
        return (
            f"Here are movie picks for a {mood_label} day: "
            f"1) {selected[0]}, 2) {selected[1]}, 3) {selected[2]}. "
            "If you want, I can suggest by genre too."
        )

    def _recommend_music_by_weather(self, mood: str) -> str:
        picks = {
            "rainy": ["Raindrops Keep Fallin' on My Head", "Riders on the Storm", "Set Fire to the Rain"],
            "hot": ["Summer", "Watermelon Sugar", "Heat Waves"],
            "cold": ["Sweater Weather", "Winter Song", "Snowman"],
            "windy": ["Dust in the Wind", "Blowin' in the Wind", "Wind of Change"],
            "any": ["Viva La Vida", "Counting Stars", "Believer"],
        }
        selected = picks.get(mood, picks["any"])
        mood_label = mood if mood != "any" else "any"
        return (
            f"Here are music picks for a {mood_label} day: "
            f"1) {selected[0]}, 2) {selected[1]}, 3) {selected[2]}."
        )

    def _recommend_books_by_weather(self, mood: str) -> str:
        picks = {
            "rainy": ["The Night Circus", "Norwegian Wood", "The Book Thief"],
            "hot": ["Dune", "The Alchemist", "The Old Man and the Sea"],
            "cold": ["A Gentleman in Moscow", "The Snow Child", "Little Women"],
            "windy": ["The Hobbit", "Into the Wild", "The Little Prince"],
            "any": ["Atomic Habits", "Sapiens", "Man's Search for Meaning"],
        }
        selected = picks.get(mood, picks["any"])
        mood_label = mood if mood != "any" else "any"
        return (
            f"Here are book picks for a {mood_label} day: "
            f"1) {selected[0]}, 2) {selected[1]}, 3) {selected[2]}."
        )

    def _infer_location_from_text(self, text: str) -> Optional[str]:
        lowered = text.lower().strip()
        if not lowered:
            return None

        # Capture city after prepositions, including middle-of-sentence forms.
        match = re.search(r"\b(?:in|for|at)\s+([a-zA-Z][a-zA-Z\s.-]{1,50})(?:\b|$)", text.strip(), re.IGNORECASE)
        if match:
            location = match.group(1).strip(" .,!?")
            # Trim trailing common weather words if present.
            location = re.sub(
                r"\b(?:today|now|please|right now|forecast|weather|temperature)\b$",
                "",
                location,
                flags=re.IGNORECASE,
            ).strip(" .,!?")
            return location or None

        return None

    def _resolve_city_from_ip(self) -> Optional[str]:
        url = "https://ipapi.co/json/"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            city = str(payload.get("city", "")).strip()
            return city or None
        except Exception as exc:
            logger.warning("Could not resolve city from IP: %s", exc)
            return None

    def _extract_news_topic(self, text: str) -> Optional[str]:
        raw = (text or "").strip()
        if not raw:
            return None

        lowered = raw.lower()
        patterns = [
            r"^(?:what(?:'s|\s+is)\s+)?(?:the\s+)?latest\s+news(?:\s+about|\s+on)?\s+(.+)$",
            r"^(?:tell\s+me\s+)?(?:the\s+)?news\s+(?:about|on)\s+(.+)$",
            r"^(?:headlines\s+about|headlines\s+on)\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.match(pattern, lowered)
            if match:
                topic = self._clean_news_topic(match.group(1))
                return topic or None

        # Support phrases like "latest tech news" / "recent world news".
        topic_before_news = re.search(r"\b([a-zA-Z][a-zA-Z\s&-]{1,60}?)\s+news\b", lowered)
        if topic_before_news:
            topic = self._clean_news_topic(topic_before_news.group(1))
            return topic or None

        # Handle "news tech" style (less common ASR ordering).
        topic_after_news = re.search(r"\bnews\s+(?:about|on|for)?\s*([a-zA-Z][a-zA-Z\s&-]{1,60})\b", lowered)
        if topic_after_news:
            topic = self._clean_news_topic(topic_after_news.group(1))
            return topic or None

        return None

    def _clean_news_topic(self, topic: str) -> str:
        cleaned = (topic or "").lower().strip(" ?.,!")
        if not cleaned:
            return ""

        # Remove conversational/frequency fillers around the actual topic.
        cleaned = re.sub(
            r"\b(?:tell me|show me|give me|can you|could you|please|the|a|an|latest|recent|recently|current|today|now|just|about|on|for)\b",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")

        # Guard against ASR-inserted language tokens, e.g. "bengali tech".
        # Keep explicit language requests via phrases like "in bengali" untouched,
        # but when language token is merely prefixed to tech, prefer plain tech topic.
        lang_prefixed_tech = re.fullmatch(
            r"(?:bengali|hindi|tamil|telugu|kannada|marathi|gujarati|malayalam|punjabi|urdu)\s+(tech|technology)",
            cleaned,
        )
        if lang_prefixed_tech:
            cleaned = lang_prefixed_tech.group(1)

        # Normalise common synonym.
        if cleaned == "technology":
            return "tech"
        return cleaned

    def _fetch_latest_news_headlines(self, topic: Optional[str], limit: int = 3) -> Optional[list[Dict[str, str]]]:
        if limit <= 0:
            return None

        query = (topic or "").strip()
        if query:
            encoded_query = urllib.parse.quote(query)
            url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
        else:
            url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"

        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_text = resp.read().decode("utf-8", errors="ignore")

            root = ET.fromstring(xml_text)
            items = root.findall("./channel/item")
            if not items:
                return None

            headlines: list[Dict[str, str]] = []
            for item in items[:limit]:
                title_text = (item.findtext("title") or "").strip()
                source_text = (item.findtext("source") or "").strip()
                link_text = (item.findtext("link") or "").strip()
                if not title_text:
                    continue
                headlines.append(
                    {
                        "title": html.unescape(title_text),
                        "source": html.unescape(source_text),
                        "link": link_text,
                    }
                )

            return headlines or None
        except Exception as exc:
            logger.info("News fetch failed (topic=%s): %s", topic, exc)
            return None

    def _geocode_city(self, city: str) -> Optional[Dict[str, Any]]:
        params = urllib.parse.urlencode({"name": city, "count": 1, "language": "en", "format": "json"})
        url = f"https://geocoding-api.open-meteo.com/v1/search?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            results = payload.get("results") or []
            if not results:
                return None
            first = results[0]
            return {
                "name": first.get("name", city),
                "lat": float(first["latitude"]),
                "lon": float(first["longitude"]),
            }
        except Exception as exc:
            logger.warning("Geocoding failed for '%s': %s", city, exc)
            return None

    def _fetch_live_weather(self, lat: float, lon: float) -> Optional[Dict[str, Any]]:
        unit = str(getattr(config, "WEATHER_UNITS", "celsius")).lower()
        temp_unit = "celsius" if unit == "celsius" else "fahrenheit"
        params = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,weather_code",
                "temperature_unit": temp_unit,
            }
        )
        url = f"https://api.open-meteo.com/v1/forecast?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            current = payload.get("current") or {}
            if "temperature_2m" not in current or "weather_code" not in current:
                return None
            return {
                "temperature": float(current["temperature_2m"]),
                "code": int(current["weather_code"]),
            }
        except Exception as exc:
            logger.warning("Live weather fetch failed: %s", exc)
            return None

    def _weather_code_to_text(self, code: int) -> str:
        mapping = {
            0: "clear skies",
            1: "mainly clear skies",
            2: "partly cloudy skies",
            3: "overcast skies",
            45: "fog",
            48: "depositing rime fog",
            51: "light drizzle",
            53: "moderate drizzle",
            55: "dense drizzle",
            56: "light freezing drizzle",
            57: "dense freezing drizzle",
            61: "slight rain",
            63: "moderate rain",
            65: "heavy rain",
            66: "light freezing rain",
            67: "heavy freezing rain",
            71: "slight snow fall",
            73: "moderate snow fall",
            75: "heavy snow fall",
            77: "snow grains",
            80: "slight rain showers",
            81: "moderate rain showers",
            82: "violent rain showers",
            85: "slight snow showers",
            86: "heavy snow showers",
            95: "thunderstorm",
            96: "thunderstorm with slight hail",
            99: "thunderstorm with heavy hail",
        }
        return mapping.get(code, "unknown conditions")

    def _resolve_qualifier_entity(self, query: str, features: Dict[str, Any]) -> Optional[str]:
        """
        Resolve qualified entity queries like "the first prime minister of India"
        or "not the current president of France" using conversation context.
        """
        q = (query or "").strip().lower()
        if not q:
            return None

        qualifiers = {
            "first": "first",
            "last": "latest",
            "current": "current",
            "previous": "previous",
            "before": "previous",
            "next": "next",
        }

        qualifier_found = None
        for word, qual_type in qualifiers.items():
            if word in q:
                qualifier_found = qual_type
                break

        if not qualifier_found:
            return None

        # Extract the role/relation, e.g. "prime minister"
        role_match = re.search(r"\b(prime\s+minister|president|founder|ceo|capital)\b", q)
        if not role_match:
            return None

        role = role_match.group(1).strip().replace(" ", "_")
        
        # Extract entity from query or history
        entity = None
        
        # Look for "of {entity}" pattern in query, e.g. "of india"
        entity_match = re.search(r"\bof\s+([a-z\s]+?)(?:\s+(?:not|the|current|first|second)|\s*$)", q)
        if entity_match:
            entity = entity_match.group(1).strip()
        
        # If not found in query, try history
        if not entity:
            history = features.get("history") or []
            if history:
                last_user = str(history[-1][0]).lower()
                last_response = str(history[-1][1]).lower()
                
                # Try extracting from last user query first
                entity_match = re.search(r"\bof\s+([a-z\s]+?)(?:\s+(?:not|the|current|first|second)|\s*$)", last_user)
                if entity_match:
                    entity = entity_match.group(1).strip()
                
                # Try extracting from last response (e.g., "The prime minister of India is Narendra Modi.")
                if not entity:
                    entity_match = re.search(r"\b(?:of|is\s+from)\s+([a-z\s]+?)(?:\s+is\s+|\s*\.)", last_response)
                    if entity_match:
                        entity = entity_match.group(1).strip()
        
        if not entity:
            return None
        
        # Try common knowledge first (faster)
        common_answer = self._common_first_entities(role, entity, qualifier_found)
        if common_answer:
            return common_answer
        
        # Fall back to Wikidata
        answer = self._fetch_qualified_entity(role, entity, qualifier_found)
        return answer

    def _common_first_entities(self, role: str, entity: str, qualifier: str) -> Optional[str]:
        """Return hardcoded first/notable entities for common queries."""
        entity_lower = entity.strip().lower()
        
        common_map = {
            ("prime_minister", "india", "first"): "The first prime minister of India is Jawaharlal Nehru.",
            ("prime_minister", "india", "previous"): "The previous prime minister of India (before Narendra Modi) is Manmohan Singh.",
            ("president", "india", "first"): "The first president of India is Rajendra Prasad.",
            ("president", "usa", "first"): "The first president of USA is George Washington.",
            ("president", "usa", "previous"): "The previous president of USA (before Joe Biden) is Donald Trump.",
        }
        return common_map.get((role, entity_lower, qualifier))

    def _fetch_qualified_entity(self, role: str, entity: str, qualifier: str) -> Optional[str]:
        """Fetch a qualified entity (e.g. first/current/previous prime minister of India) via Wikidata."""
        role_property_map = {
            "prime_minister": "P6",
            "president": "P35",
            "founder": "P112",
            "ceo": "P169",
            "capital": "P36",
        }
        if role not in role_property_map:
            return None

        entity_id = self._search_wikidata_entity_id(entity)
        if not entity_id:
            return None

        prop = role_property_map[role]
        values = self._query_wikidata_property_list(entity_id, prop)
        if not values:
            return None

        selected = None
        if qualifier == "first" and values:
            selected = values[0]
        elif qualifier == "latest" and values:
            selected = values[-1]
        elif qualifier == "current" and values:
            selected = values[-1]
        elif qualifier == "previous" and len(values) > 1:
            selected = values[-2]

        if not selected:
            return None

        article = "The" if role != "capital" else "The"
        role_display = role.replace("_", " ").title()
        qualifier_display = {
            "first": "first",
            "latest": "current",
            "current": "current",
            "previous": "previous",
        }.get(qualifier, qualifier)
        return f"{article} {qualifier_display} {role_display} of {entity.title()} is {selected}."

    def _query_wikidata_property_list(self, entity_id: str, property_id: str) -> Optional[list]:
        """Query Wikidata for all values of a property (returns list)."""
        sparql = (
            "SELECT ?valueLabel WHERE { "
            f"wd:{entity_id} wdt:{property_id} ?value . "
            "SERVICE wikibase:label { bd:serviceParam wikibase:language 'en'. } "
            "} ORDER BY ?value"
        )
        params = urllib.parse.urlencode({"format": "json", "query": sparql})
        url = f"https://query.wikidata.org/sparql?{params}"
        try:
            timeout = int(getattr(config, "WEATHER_TIMEOUT", 8))
            req = urllib.request.Request(url, headers={"User-Agent": "NovaVoiceAssistant/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            bindings = (((payload or {}).get("results") or {}).get("bindings") or [])
            if not bindings:
                return None
            return [str(b.get("valueLabel", {}).get("value", "")).strip() for b in bindings if b.get("valueLabel")]
        except Exception as exc:
            logger.info("Wikidata property list query failed for %s/%s: %s", entity_id, property_id, exc)
            return None

    # ── response loading ───────────────────────────────────────────────────────

    def _load_responses(self) -> None:
        if not os.path.isfile(config.RESPONSES_FILE):
            logger.warning("responses.json not found; using built-in defaults.")
            return
        with open(config.RESPONSES_FILE, encoding="utf-8") as fh:
            self._responses = json.load(fh)
        logger.info("Response templates loaded.")

    def _random_response(self, category: str) -> str:
        pool = self._responses.get(category, [])
        if pool:
            return random.choice(pool)
        return _FALLBACK_RESPONSES.get(category, "I'm not sure how to respond to that.")


# ── built-in fallback responses (used when responses.json is absent) ──────────

_FALLBACK_RESPONSES: Dict[str, str] = {
    "greeting":   "Hello! How can I help you today?",
    "farewell":   "Goodbye! Have a wonderful day!",
    "joke":       "Why don't scientists trust atoms? Because they make up everything!",
    "compliment": "Thank you, that's very kind of you!",
    "error":      "Something went wrong. Please try again.",
    "unknown":    "I'm not sure I understand. Could you rephrase that?",
}
