"""
Translation with quality assessment (Module 11).

Uses open-source MarianMT models from the Helsinki-NLP OPUS-MT project
(for example ``Helsinki-NLP/opus-mt-es-en``) through Hugging Face
transformers, so no paid translation API or key is needed.

Quality assessment without a human reference uses **round-trip
translation**: text is translated to the target language and back, and the
result is compared with the original using chrF (character n-gram F-score)
and BLEU-style word overlap. Low scores flag translations for review.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import logger, optional_import


def chrf_score(reference: str, hypothesis: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF: character n-gram F-score (0-100). Robust for morphologically rich languages."""
    def grams(text, k):
        """Character n-gram counts of normalized text."""
        text = re.sub(r"\s+", " ", text.strip().lower())
        return Counter(text[i:i + k] for i in range(len(text) - k + 1))

    precisions, recalls = [], []
    for k in range(1, n + 1):
        r, h = grams(reference, k), grams(hypothesis, k)
        if not r or not h:
            continue
        overlap = sum((r & h).values())
        precisions.append(overlap / sum(h.values()))
        recalls.append(overlap / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    return round(100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r), 2)


def word_overlap_bleu1(reference: str, hypothesis: str) -> float:
    """Clipped unigram precision with brevity penalty (a simple BLEU-1), 0-100."""
    ref = re.findall(r"\w+", reference.lower())
    hyp = re.findall(r"\w+", hypothesis.lower())
    if not ref or not hyp:
        return 0.0
    overlap = sum((Counter(ref) & Counter(hyp)).values())
    precision = overlap / len(hyp)
    bp = 1.0 if len(hyp) > len(ref) else pow(2.718281828, 1 - len(ref) / len(hyp))
    return round(100 * bp * precision, 2)


class Translator:
    """MarianMT translation between English and other languages."""

    def __init__(self, model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}", use_transformers: bool = True,
                 max_chars_per_chunk: int = 400):
        self.model_template = model_template
        self.max_chars = max_chars_per_chunk
        self.preprocessor = TextPreprocessor(use_lemmatizer=False)
        self._transformers = optional_import("transformers") if use_transformers else None
        self._models: Dict[str, tuple] = {}
        self.available = self._transformers is not None
        self.backend = "MarianMT (Helsinki-NLP OPUS-MT)" if self.available else "unavailable (install transformers)"

    def _load(self, src: str, tgt: str):
        """Load (and cache) the MarianMT model for one language pair."""
        key = f"{src}-{tgt}"
        if key not in self._models:
            name = self.model_template.format(src=src, tgt=tgt)
            try:
                tok = self._transformers.MarianTokenizer.from_pretrained(name)
                model = self._transformers.MarianMTModel.from_pretrained(name)
                self._models[key] = (tok, model)
                logger.info("Loaded translation model %s", name)
            except Exception as exc:
                logger.warning("Translation model %s unavailable: %s", name, exc)
                self._models[key] = None
        return self._models[key]

    def _chunks(self, text: str) -> List[str]:
        """Split text into sentence-aligned chunks the model can translate."""
        chunks, current = [], ""
        for sent in self.preprocessor.split_sentences(text) or [text]:
            if len(current) + len(sent) > self.max_chars and current:
                chunks.append(current)
                current = sent
            else:
                current = f"{current} {sent}".strip()
        if current:
            chunks.append(current)
        return chunks

    def translate_text(self, text: str, source_language: str, target_language: str = "en") -> dict:
        """Translate text; returns the translation and the model used."""
        if source_language == target_language:
            return {"translation": text, "source": source_language, "target": target_language,
                    "model": "none (same language)", "success": True}
        if not self.available:
            return {"translation": text, "source": source_language, "target": target_language,
                    "model": None, "success": False, "error": "transformers is not installed"}
        loaded = self._load(source_language, target_language)
        if loaded is None:
            return {"translation": text, "source": source_language, "target": target_language, "model": None,
                    "success": False, "error": f"no model for {source_language}->{target_language}"}
        tok, model = loaded
        outputs = []
        for chunk in self._chunks(text):
            batch = tok([chunk], return_tensors="pt", truncation=True, max_length=512)
            generated = model.generate(**batch, max_new_tokens=512, num_beams=4)
            outputs.append(tok.decode(generated[0], skip_special_tokens=True))
        return {"translation": " ".join(outputs), "source": source_language, "target": target_language,
                "model": self.model_template.format(src=source_language, tgt=target_language), "success": True}

    def assess_quality(self, original: str, source_language: str, translation: Optional[str] = None,
                       pivot_language: str = "en") -> dict:
        """Round-trip quality: translate to the pivot and back, compare with the original."""
        if translation is None:
            translation = self.translate_text(original, source_language, pivot_language)["translation"]
        back = self.translate_text(translation, pivot_language, source_language)
        if not back["success"]:
            return {"available": False, "error": back.get("error")}
        chrf = chrf_score(original, back["translation"])
        return {"available": True, "round_trip_chrf": chrf,
                "round_trip_bleu1": word_overlap_bleu1(original, back["translation"]),
                "length_ratio": round(len(translation.split()) / max(len(original.split()), 1), 3),
                "back_translation": back["translation"],
                "quality_flag": "good" if chrf >= 60 else "review" if chrf >= 40 else "poor"}
