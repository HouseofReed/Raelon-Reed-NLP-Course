"""
Cross-lingual analysis and cultural context (Module 11).

Articles in any supported language are translated to English (the language
the analysis models were trained on), analyzed, and compared:

* coverage overlap: how similar the articles are in embedding space
* sentiment and category differences between language versions
* entity overlap: which people, organizations and places each version names
* cultural context: culture-specific expressions and regional references

``consistency_experiment`` measures how stable NewsBot's analysis is across
languages: English articles are machine-translated into another language,
then processed as if they were foreign-language input, and the results are
compared with the analysis of the English originals.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .language_detector import LANGUAGE_NAMES, LanguageDetector
from .translator import Translator, chrf_score

# Culture-specific expressions: literal meaning would mislead a model.
CULTURAL_EXPRESSIONS = {
    "en": {"bless your heart": "Southern US expression; can be sympathetic or a polite insult",
           "hung parliament": "UK politics: no party holds a majority",
           "the city": "UK: London's financial district",
           "front bench": "UK: senior members of a party in Parliament"},
    "es": {"ponerse las pilas": "to get moving / make an effort (literally 'put in the batteries')",
           "no hay mal que por bien no venga": "every cloud has a silver lining",
           "tomar el pelo": "to tease someone (literally 'to take the hair')"},
    "fr": {"coûter les yeux de la tête": "to be very expensive (literally 'cost the eyes of the head')",
           "la rentrée": "the return to work/school after summer; a major news and political season",
           "poser un lapin": "to stand someone up"},
    "de": {"die daumen drücken": "to keep fingers crossed (literally 'press the thumbs')",
           "das ist nicht mein bier": "that is not my business",
           "schwarze null": "German fiscal policy of a balanced budget (literally 'black zero')"},
    "it": {"in bocca al lupo": "good luck (literally 'into the wolf's mouth')"},
    "pt": {"saudade": "a deep longing for something absent; often has no direct English equivalent"},
}
REGIONAL_REFERENCES = {
    "UK": ["westminster", "downing street", "nhs", "labour", "tory", "tories", "bbc", "commons", "pound"],
    "US": ["congress", "white house", "senate", "republican", "democrat", "wall street", "dollar"],
    "EU": ["brussels", "european commission", "eurozone", "euro", "european parliament"],
    "Latin America": ["mercosur", "peso", "latinoamérica", "latin america"],
}


class CrossLingualAnalyzer:
    """Compare analyses of the same story across languages."""

    def __init__(self, translator: Optional[Translator] = None, detector: Optional[LanguageDetector] = None,
                 classifier=None, sentiment_analyzer=None, entity_mapper=None, search_engine=None):
        self.translator = translator or Translator()
        self.detector = detector or LanguageDetector()
        self.classifier = classifier
        self.sentiment = sentiment_analyzer
        self.entities = entity_mapper
        self.search = search_engine

    # ---------------------------------------------------------- single text
    def process_foreign_text(self, text: str) -> dict:
        """Detect the language, translate to English when needed, and analyze."""
        lang = self.detector.detect_language(text)
        translated = (self.translator.translate_text(text, lang["language"], "en")
                      if lang["language"] not in ("en", "unknown") else
                      {"translation": text, "success": True, "model": "none (English)"})
        english = translated["translation"]
        result = {"language": lang, "translation": translated, "english_text": english,
                  "cultural_context": self.extract_cultural_context(text, lang["language"])}
        if self.classifier is not None and translated["success"]:
            result["classification"] = self.classifier.predict_with_confidence(english)
        if self.sentiment is not None and translated["success"]:
            s = self.sentiment.analyze_sentiment(english)
            result["sentiment"] = {"label": s["label"], "polarity": s["polarity"]}
        if self.entities is not None and translated["success"]:
            result["entities"] = sorted({e["canonical"] for e in self.entities.extract_entities(english)})
        return result

    def extract_cultural_context(self, text: str, source_language: str) -> dict:
        """Culture-specific expressions and regional references found in a text."""
        lower = str(text).lower()
        tokens = re.findall(r"[^\W\d_]+", lower)

        def matches(expr: str) -> bool:
            # every content word must appear, allowing inflection and word-order changes
            # ("die Daumen drücken" also matches "drücken die Daumen"; "schwarze Null" matches "schwarzen Null")
            """True when all content words of the expression occur in the text."""
            words = [w for w in re.findall(r"[^\W\d_]+", expr) if len(w) >= 3]
            return bool(words) and all(any(t.startswith(w[:max(4, len(w) - 2)]) for t in tokens) for w in words)

        expressions = {expr: meaning for expr, meaning in CULTURAL_EXPRESSIONS.get(source_language, {}).items()
                       if matches(expr)}
        regions = {region: sorted({t for t in terms if re.search(r"\b" + re.escape(t) + r"\b", lower)})
                   for region, terms in REGIONAL_REFERENCES.items()}
        return {"expressions": expressions, "regional_references": {r: t for r, t in regions.items() if t}}

    # ---------------------------------------------------------- comparison
    def analyze_cross_lingual(self, articles_by_language: Dict[str, List[str]]) -> pd.DataFrame:
        """Analyze articles grouped by language and summarize differences per language."""
        rows = []
        for lang, texts in articles_by_language.items():
            for text in texts:
                r = self.process_foreign_text(text)
                rows.append({
                    "language": LANGUAGE_NAMES.get(lang, lang),
                    "detected": r["language"]["language"],
                    "category": r.get("classification", {}).get("category"),
                    "polarity": r.get("sentiment", {}).get("polarity"),
                    "n_entities": len(r.get("entities", [])),
                    "english_text": r["english_text"],
                })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df

    def compare_versions(self, text_a: str, text_b: str) -> dict:
        """Compare two versions of a story (any languages) after translation to English."""
        a, b = self.process_foreign_text(text_a), self.process_foreign_text(text_b)
        out = {"languages": (a["language"]["language"], b["language"]["language"])}
        if "entities" in a and "entities" in b:
            ea, eb = set(a["entities"]), set(b["entities"])
            out["shared_entities"] = sorted(ea & eb)
            out["only_in_a"], out["only_in_b"] = sorted(ea - eb), sorted(eb - ea)
            out["entity_jaccard"] = round(len(ea & eb) / max(len(ea | eb), 1), 3)
        if "sentiment" in a and "sentiment" in b:
            out["sentiment_difference"] = round(a["sentiment"]["polarity"] - b["sentiment"]["polarity"], 4)
        if "classification" in a and "classification" in b:
            out["same_category"] = a["classification"]["category"] == b["classification"]["category"]
        if self.search is not None and self.search.embeddings is not None:
            va = self.search._encode_query(a["english_text"])
            vb = self.search._encode_query(b["english_text"])
            out["semantic_similarity"] = round(float(va @ vb), 4)
        return out

    def consistency_experiment(self, english_texts: List[str], target_language: str = "es") -> pd.DataFrame:
        """Translate English articles to ``target_language`` and back through the full pipeline.

        For each article: language detection on the translation, round-trip
        chrF, and whether category/sentiment/entities agree with the analysis
        of the English original.
        """
        rows = []
        for text in english_texts:
            fwd = self.translator.translate_text(text, "en", target_language)
            if not fwd["success"]:
                continue
            foreign = fwd["translation"]
            processed = self.process_foreign_text(foreign)
            row = {"detected_language": processed["language"]["language"],
                   "detection_correct": processed["language"]["language"] == target_language,
                   "round_trip_chrf": chrf_score(text, processed["english_text"])}
            if self.classifier is not None:
                row["category_original"] = self.classifier.predict_with_confidence(text)["category"]
                row["category_round_trip"] = processed.get("classification", {}).get("category")
                row["category_agrees"] = row["category_original"] == row["category_round_trip"]
            if self.sentiment is not None:
                orig = self.sentiment.analyze_sentiment(text)
                row["sentiment_original"] = orig["polarity"]
                row["sentiment_round_trip"] = processed.get("sentiment", {}).get("polarity")
                row["sentiment_label_agrees"] = orig["label"] == processed.get("sentiment", {}).get("label")
            if self.entities is not None:
                eo = {e["canonical"] for e in self.entities.extract_entities(text)}
                er = set(processed.get("entities", []))
                row["entity_jaccard"] = round(len(eo & er) / max(len(eo | er), 1), 3)
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def summarize_experiment(df: pd.DataFrame) -> dict:
        """Aggregate the consistency experiment into headline numbers."""
        if df.empty:
            return {}
        out = {"n_articles": int(len(df)),
               "detection_accuracy": round(float(df["detection_correct"].mean()), 3),
               "mean_round_trip_chrf": round(float(df["round_trip_chrf"].mean()), 2)}
        for col in ("category_agrees", "sentiment_label_agrees"):
            if col in df:
                out[col.replace("_agrees", "_agreement")] = round(float(df[col].mean()), 3)
        if "entity_jaccard" in df:
            out["mean_entity_jaccard"] = round(float(df["entity_jaccard"].mean()), 3)
        if {"sentiment_original", "sentiment_round_trip"} <= set(df.columns):
            out["sentiment_correlation"] = round(float(np.corrcoef(df["sentiment_original"],
                                                                   df["sentiment_round_trip"])[0, 1]), 3)
        return out
