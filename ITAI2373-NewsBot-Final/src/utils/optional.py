"""
Helpers for optional dependencies.

NewsBot 2.0 uses large libraries (spaCy, NLTK, transformers, langdetect) when
they are installed, as they are in Google Colab after running the setup cell.
Every component also has a lightweight fallback so that the system and its
tests still run in a minimal Python environment. This module centralizes the
"is this library available?" checks and logs which backend is in use.
"""

from __future__ import annotations

import importlib
import logging
from functools import lru_cache

logger = logging.getLogger("newsbot")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


@lru_cache(maxsize=None)
def optional_import(module_name: str):
    """Import a module if it is installed, otherwise return ``None``."""
    try:
        return importlib.import_module(module_name)
    except Exception:  # ImportError, or a broken install
        logger.debug("Optional module %s is not available", module_name)
        return None


def has_module(module_name: str) -> bool:
    """Return True when ``module_name`` can be imported."""
    return optional_import(module_name) is not None


@lru_cache(maxsize=None)
def load_spacy(model_name: str = "en_core_web_sm"):
    """Load a spaCy pipeline, or return None if spaCy or the model is missing."""
    spacy = optional_import("spacy")
    if spacy is None:
        return None
    try:
        return spacy.load(model_name)
    except OSError:
        logger.warning("spaCy model %s not found. Run: python -m spacy download %s", model_name, model_name)
        return None


@lru_cache(maxsize=None)
def load_vader():
    """Return NLTK's VADER analyzer, or None when NLTK or the lexicon is missing."""
    nltk = optional_import("nltk")
    if nltk is None:
        return None
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except LookupError:
        try:
            nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment import SentimentIntensityAnalyzer

            return SentimentIntensityAnalyzer()
        except Exception:
            return None
    except Exception:
        return None


@lru_cache(maxsize=None)
def load_hf_pipeline(task: str, model: str):
    """Create a Hugging Face transformers pipeline, or return None on failure."""
    transformers = optional_import("transformers")
    if transformers is None:
        return None
    try:
        return transformers.pipeline(task, model=model)
    except Exception as exc:  # no internet, model not found, out of memory
        logger.warning("Could not load %s model %s: %s", task, model, exc)
        return None


class _Seq2SeqSummarizer:
    """Minimal stand-in for the old ``pipeline("summarization")``.

    transformers v5 removed the summarization pipeline, so this loads the
    seq2seq model directly and keeps the same call signature and output format.
    """

    def __init__(self, transformers, model: str):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        self.model = transformers.AutoModelForSeq2SeqLM.from_pretrained(model)
        torch = optional_import("torch")
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    def __call__(self, text: str, min_length: int = 30, max_length: int = 130, truncation: bool = True, **_):
        batch = self.tokenizer([text], return_tensors="pt", truncation=truncation, max_length=1024).to(self.device)
        out = self.model.generate(**batch, min_length=min_length, max_length=max_length, num_beams=4,
                                  no_repeat_ngram_size=3, early_stopping=True)
        return [{"summary_text": self.tokenizer.decode(out[0], skip_special_tokens=True)}]


@lru_cache(maxsize=None)
def load_summarizer(model: str):
    """Load an abstractive summarizer (pipeline on transformers v4, direct model on v5)."""
    transformers = optional_import("transformers")
    if transformers is None:
        return None
    try:
        return transformers.pipeline("summarization", model=model)
    except Exception:
        pass
    try:
        return _Seq2SeqSummarizer(transformers, model)
    except Exception as exc:  # no internet, model not found, out of memory
        logger.warning("Could not load summarization model %s: %s", model, exc)
        return None
