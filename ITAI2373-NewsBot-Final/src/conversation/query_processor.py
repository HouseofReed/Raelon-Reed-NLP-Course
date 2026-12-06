"""
Natural language query processing with conversation context (Module 12).

Pipeline for each user message:
1. **Intent** from ``IntentClassifier``.
2. **Slots** (parameters) from rules: category, sentiment filter, time frame,
   entities, target language, number of results, comparison targets.
3. **Context**: follow-ups such as "what about last year?" or "only the
   negative ones" reuse the previous intent and merge the new slots into the
   previous ones.
4. **Execution** through the NewsBot system, then a natural-language answer
   from ``ResponseGenerator``.

Time expressions are resolved relative to the newest article in the data
(the "reference date"), because the news collections are historical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .intent_classifier import IntentClassifier
from .response_generator import ResponseGenerator

CATEGORY_KEYWORDS = {
    "Technology": ["tech", "technology", "software", "phone", "smartphone", "internet", "ai ", "artificial intelligence",
                   "computer", "gadget", "digital"],
    "Politics": ["politic", "election", "government", "parliament", "congress", "minister", "vote", "policy"],
    "Business": ["business", "economy", "economic", "market", "stock", "finance", "financial", "company", "companies",
                 "money", "trade"],
    "Sports": ["sport", "football", "soccer", "olympic", "tennis", "rugby", "cricket", "basketball", "athlet"],
    "Entertainment": ["entertainment", "movie", "film", "music", "celebrity", "tv ", "television", "oscar", "album"],
    "Health": ["health", "medical", "medicine", "wellness", "disease", "vaccine", "hospital"],
    "Science": ["science", "scientist", "research", "space", "nasa"],
    "World": ["world news", "international", "global news", "foreign"],
    "Environment": ["environment", "climate", "green", "pollution", "wildlife"],
}
LANGUAGE_CODES = {"spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt",
                  "english": "en"}
FOLLOW_UP_PATTERNS = re.compile(
    r"^(what about|how about|and |and\b|what of|same for|now |only |just |also |but |then |show more|more\b|"
    r"in that case|ok,? |okay,? )", re.I)
_STOP = set("show me find get give the a an of about on in for news articles article stories story please what is are "
            "how and to with from any latest some tell me list search i want read look up can you do".split())
# words that only express filters or the action, never the subject of the search
_FILTER_WORDS = set("only ones those them these positive negative good bad upbeat critical more less instead also just "
                    "now then same last this past year years month months week weeks today recent recently since between "
                    "during summarize summarise summary sum sentiment tone mood trend trends trending topics topic main "
                    "compare versus coverage over time changed change evolve evolved happened brief overview".split())


@dataclass
class ConversationState:
    """What the assistant remembers between turns."""

    history: List[dict] = field(default_factory=list)
    last_intent: Optional[str] = None
    last_slots: Dict = field(default_factory=dict)
    last_results: Optional[object] = None

    def update(self, query: str, intent: str, slots: dict, results) -> None:
        """Record one completed turn of the conversation."""
        self.history.append({"query": query, "intent": intent, "slots": dict(slots)})
        self.last_intent, self.last_slots, self.last_results = intent, dict(slots), results


class QueryProcessor:
    """Turn user messages into NewsBot actions and natural-language replies."""

    def __init__(self, newsbot_system=None, intent_classifier: Optional[IntentClassifier] = None,
                 known_entities: Optional[List[str]] = None, reference_date=None, categories=None):
        self.newsbot = newsbot_system
        self.intents = intent_classifier or IntentClassifier().train()
        self.known_entities = sorted({e.lower() for e in (known_entities or [])}, key=len, reverse=True)
        self.reference_date = pd.Timestamp(reference_date) if reference_date is not None else pd.Timestamp.today()
        self.categories = set(categories) if categories else set(CATEGORY_KEYWORDS)
        self.responder = ResponseGenerator()
        self.state = ConversationState()

    # -------------------------------------------------------------- slots
    def _time_range(self, q: str) -> Optional[dict]:
        """Resolve time expressions to a date range relative to the reference date."""
        ref = self.reference_date.normalize()
        rules = [
            (r"\btoday\b", (ref, ref)),
            (r"\bthis week\b", (ref - pd.Timedelta(days=7), ref)),
            (r"\blast week\b", (ref - pd.Timedelta(days=14), ref - pd.Timedelta(days=7))),
            (r"\bthis month\b", (ref - pd.Timedelta(days=30), ref)),
            (r"\blast month\b", (ref - pd.Timedelta(days=60), ref - pd.Timedelta(days=30))),
            (r"\b(this year|past year|last 12 months)\b", (ref - pd.Timedelta(days=365), ref)),
            (r"\blast year\b", (pd.Timestamp(ref.year - 1, 1, 1), pd.Timestamp(ref.year - 1, 12, 31))),
            (r"\brecent(ly)?\b", (ref - pd.Timedelta(days=90), ref)),
        ]
        for pattern, (start, end) in rules:
            if re.search(pattern, q):
                return {"date_from": str(start.date()), "date_to": str(end.date()),
                        "label": re.search(pattern, q).group(0)}
        m = re.search(r"\bbetween (19|20)(\d\d) and (19|20)(\d\d)\b", q)
        if m:
            return {"date_from": f"{m.group(1)}{m.group(2)}-01-01", "date_to": f"{m.group(3)}{m.group(4)}-12-31",
                    "label": m.group(0)}
        m = re.search(r"\bsince ((?:19|20)\d\d)\b", q)
        if m:
            return {"date_from": f"{m.group(1)}-01-01", "date_to": str(ref.date()), "label": m.group(0)}
        m = re.search(r"\b(?:in|during|for|from) ((?:19|20)\d\d)\b", q)
        if m:
            return {"date_from": f"{m.group(1)}-01-01", "date_to": f"{m.group(1)}-12-31", "label": m.group(0)}
        m = re.search(r"\b((?:19|20)\d\d)\b", q)  # a bare year, e.g. "what about 2018?"
        if m:
            return {"date_from": f"{m.group(1)}-01-01", "date_to": f"{m.group(1)}-12-31", "label": m.group(1)}
        return None

    def extract_query_entities(self, user_query: str) -> dict:
        """Extract parameters from a query."""
        q = " " + user_query.lower().strip() + " "
        slots: Dict = {}
        cats = [c for c, kws in CATEGORY_KEYWORDS.items() if c in self.categories and any(k in q for k in kws)]
        if cats:
            slots["category"] = cats[0]
            if len(cats) > 1:
                slots["categories"] = cats
        if re.search(r"\b(positive|good news|upbeat|optimistic)\b", q):
            slots["sentiment"] = "positive"
        elif re.search(r"\b(negative|bad news|pessimistic|critical)\b", q):
            slots["sentiment"] = "negative"
        time_range = self._time_range(q)
        if time_range:
            slots["time"] = time_range
        lang = next((code for name, code in LANGUAGE_CODES.items() if name in q), None)
        if lang:
            slots["language"] = lang
        m = re.search(r"\b(top|first|show)\s+(\d{1,2})\b", q)
        if m:
            slots["top_k"] = int(m.group(2))
        entities = [e for e in self.known_entities if re.search(r"\b" + re.escape(e) + r"\b", q)]
        # also accept capitalized phrases from the original query
        entities += [m.group(0).lower() for m in re.finditer(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*", user_query)
                     if m.group(0).lower() not in _STOP and m.start() > 0]
        seen, ordered = set(), []
        for e in entities:
            if not any(e in s for s in seen):
                seen.add(e)
                ordered.append(e)
        # relationship questions: "how is X connected to Y", "relationship between X and Y"
        m = (re.search(r"\bbetween (.+?) and (.+?)[?.!]*$", user_query.strip(), re.I) or
             re.search(r"(?:how (?:is|are|was|were) |is )?(.+?) (?:connected|related|linked|tied) (?:to|with) (.+?)[?.!]*$",
                       user_query.strip(), re.I))
        if m:
            pair = [re.sub(r"^(how (is|are|was|were)|what is the relationship|the)\s+", "", g.strip(), flags=re.I).lower()
                    for g in m.groups()]
            ordered = [p for p in pair if p] + [e for e in ordered if e not in pair]
        if ordered:
            slots["entities"] = ordered[:3]
        parts = re.split(r"\b(?:vs\.?|versus|and|with|or)\b", user_query.lower())
        if re.search(r"\b(compare|vs|versus|difference|contrast)\b", q) and len(parts) >= 2:
            targets = [re.sub(r"\b(compare|coverage|of|the|between|news|sentiment|which is more positive)\b", " ", p)
                       .strip(" ,?.") for p in parts[:2]]
            slots["compare"] = [t for t in targets if t]
        keywords = [w for w in re.findall(r"[a-z]+", q)
                    if w not in _STOP and w not in _FILTER_WORDS and len(w) > 2 and not w.isdigit()]
        if keywords:
            slots["keywords"] = " ".join(keywords)
        return slots

    # -------------------------------------------------------------- main entry
    def is_follow_up(self, user_query: str, intent_info: dict) -> bool:
        """True when a message refers back to the previous request."""
        if self.state.last_intent is None:
            return False
        short = len(user_query.split()) <= 6
        return bool(FOLLOW_UP_PATTERNS.search(user_query.strip())) or (intent_info["intent"] == "unknown" and short)

    def process_query(self, user_query: str, article_text: Optional[str] = None) -> dict:
        """Understand a query, execute it and return the answer plus the reasoning."""
        intent_info = self.intents.classify_intent(user_query)
        slots = self.extract_query_entities(user_query)
        follow_up = self.is_follow_up(user_query, intent_info)
        intent = intent_info["intent"]
        if follow_up:
            merged = dict(self.state.last_slots)
            if "category" in slots or "entities" in slots:
                merged.pop("keywords", None)  # a new subject replaces the old free-text topic
            merged.update(slots)
            slots = merged
            if intent in ("unknown", "search") or FOLLOW_UP_PATTERNS.search(user_query.strip()):
                intent = self.state.last_intent
        if article_text:
            slots["text"] = article_text
        results = self.execute(intent, slots, user_query)
        response = self.responder.generate_response(results, intent, slots)
        self.state.update(user_query, intent, slots, results)
        return {"query": user_query, "intent": intent, "intent_confidence": intent_info["confidence"],
                "follow_up": follow_up, "slots": slots, "response": response, "results": results}

    def handle_follow_up(self, follow_up_query: str) -> dict:
        """Explicit follow-up handling (same as process_query, kept for the template API)."""
        return self.process_query(follow_up_query)

    def reset(self) -> None:
        """Forget the conversation history (start a new conversation)."""
        self.state = ConversationState()

    # -------------------------------------------------------------- execution
    def _filters(self, slots: dict) -> dict:
        """Translate slots into search filters for the NewsBot system."""
        f = {}
        if slots.get("category"):
            f["category"] = slots["category"]
        if slots.get("time"):
            f["date_from"], f["date_to"] = slots["time"]["date_from"], slots["time"]["date_to"]
        if slots.get("sentiment"):
            f["sentiment"] = slots["sentiment"]
        return f

    def execute(self, intent: str, slots: dict, query: str):
        """Call the NewsBot capability that matches the intent."""
        nb = self.newsbot
        if nb is None:
            return {"error": "No NewsBot system connected"}
        k = slots.get("top_k", 5)
        topic_query = " ".join(slots.get("entities", [])) or slots.get("keywords") or query
        try:
            if intent == "search":
                return nb.search_articles(topic_query, self._filters(slots), k)
            if intent == "summarize":
                return nb.summarize_articles(topic_query, self._filters(slots))
            if intent == "sentiment":
                return nb.sentiment_summary(topic_query, self._filters(slots))
            if intent == "trends":
                return nb.trend_summary(topic_query, self._filters(slots))
            if intent == "compare":
                targets = slots.get("compare") or slots.get("entities") or slots.get("categories") or []
                return nb.compare_coverage(targets[:2], self._filters(slots))
            if intent == "entity_info":
                ents = slots.get("entities") or [slots.get("keywords", query)]
                return nb.entity_info(ents[0], ents[1] if len(ents) > 1 else None)
            if intent == "topics":
                return nb.topics_overview(self._filters(slots))
            if intent == "translate":
                text = slots.get("text")
                if not text and isinstance(self.state.last_results, dict):
                    text = self.state.last_results.get("last_text")
                return nb.translate(text or query, slots.get("language", "en"))
            if intent == "classify":
                text = slots.get("text") or re.sub(r"^.*?(this|following)\s*:?", "", query, flags=re.I).strip() or query
                return nb.classify_text(text)
            if intent == "help":
                return {"help": True}
            return {"unknown": True}
        except Exception as exc:  # keep the conversation alive on any failure
            return {"error": f"{type(exc).__name__}: {exc}"}
