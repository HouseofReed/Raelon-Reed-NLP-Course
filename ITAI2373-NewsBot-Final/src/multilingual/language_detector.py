"""
Language detection with confidence scores (Module 11).

Uses ``langdetect`` (a port of Google's language-detection library, based on
character n-gram profiles) when installed. A transparent fallback scores the
overlap of each text with high-frequency function words of six languages,
which works well for full sentences and is fully explainable.

Mixed-language text is handled by detecting each sentence separately.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import optional_import

LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
                  "pt": "Portuguese"}

_FUNCTION_WORDS = {
    "en": "the of and to in is that for it was on with as are be by this have from at not but they his her "
          "which will has would their been were said who more about".split(),
    "es": "el la de que y en los las del se por un una para con no es su al lo como más pero sus le ya o "
          "fue este ha sí porque esta son entre cuando muy sin sobre también".split(),
    "fr": "le la les de des du et en un une est que qui dans pour pas sur au aux ne se plus par avec il "
          "elle ce sont été ont mais comme nous vous leur cette".split(),
    "de": "der die das und in den von zu mit sich des auf für ist im dem nicht ein eine als auch es an "
          "werden aus er hat dass sie nach wird bei einer um am sind noch".split(),
    "it": "il la di che e in un una per non è del della con sono le si dei nel alla al lo gli da come "
          "anche più ma ha questo essere stato loro".split(),
    "pt": "o a de que e do da em um uma para com não os as dos das no na por mais se como mas foi ao "
          "ele ela tem são seu sua ou ser quando muito também".split(),
}
_FW_SETS = {lang: set(words) for lang, words in _FUNCTION_WORDS.items()}


class LanguageDetector:
    """Detect the language of a text, a sentence, or each sentence of a text."""

    def __init__(self, supported=("en", "es", "fr", "de", "it", "pt"), min_confidence: float = 0.5):
        self.supported = tuple(supported)
        self.min_confidence = min_confidence
        self._langdetect = optional_import("langdetect")
        if self._langdetect is not None:
            self._langdetect.DetectorFactory.seed = 0  # deterministic results
        self.backend = "langdetect" if self._langdetect else "function-word profiles"
        self.preprocessor = TextPreprocessor(use_lemmatizer=False)

    def _fallback_scores(self, text: str) -> Dict[str, float]:
        """Language probabilities from function-word overlap and accented characters."""
        tokens = re.findall(r"[a-zà-öø-ÿ]+", text.lower())
        if not tokens:
            return {}
        counts = Counter(tokens)
        raw = {lang: sum(counts[w] for w in _FW_SETS[lang]) for lang in self.supported if lang in _FW_SETS}
        # accented characters help separate close languages
        if re.search(r"[ñ¿¡]", text):
            raw["es"] = raw.get("es", 0) + 2
        if re.search(r"[ßäöü]", text.lower()):
            raw["de"] = raw.get("de", 0) + 2
        if re.search(r"[çèêàù]", text.lower()) and "fr" in raw:
            raw["fr"] += 1
        if re.search(r"[ãõ]", text.lower()) and "pt" in raw:
            raw["pt"] += 2
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()} if total else {}

    def detect_language(self, text: str) -> dict:
        """Most likely language with confidence and alternatives."""
        text = str(text).strip()
        if len(text) < 3:
            return {"language": "unknown", "name": "Unknown", "confidence": 0.0, "alternatives": [],
                    "reliable": False, "backend": self.backend}
        probs: Dict[str, float] = {}
        if self._langdetect is not None:
            try:
                probs = {r.lang: r.prob for r in self._langdetect.detect_langs(text)}
            except Exception:
                probs = {}
        if not probs:
            probs = self._fallback_scores(text)
        if not probs:
            return {"language": "unknown", "name": "Unknown", "confidence": 0.0, "alternatives": [],
                    "reliable": False, "backend": self.backend}
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        lang, conf = ranked[0]
        # short texts are unreliable: scale confidence by length
        length_factor = min(1.0, len(text.split()) / 8)
        conf = conf * (0.6 + 0.4 * length_factor)
        return {"language": lang, "name": LANGUAGE_NAMES.get(lang, lang), "confidence": round(conf, 4),
                "alternatives": [{"language": l, "probability": round(p, 4)} for l, p in ranked[1:4]],
                "reliable": conf >= self.min_confidence, "backend": self.backend}

    def detect_by_sentence(self, text: str) -> List[dict]:
        """Per-sentence detection for mixed-language or code-switched text."""
        return [{"sentence": s, **self.detect_language(s)} for s in self.preprocessor.split_sentences(text)]

    def language_mix(self, text: str) -> Dict[str, float]:
        """Share of sentences in each language."""
        results = self.detect_by_sentence(text)
        counts = Counter(r["language"] for r in results)
        total = sum(counts.values()) or 1
        return {k: round(v / total, 3) for k, v in counts.most_common()}
