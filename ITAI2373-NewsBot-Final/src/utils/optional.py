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
