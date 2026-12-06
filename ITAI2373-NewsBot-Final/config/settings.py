"""
Configuration management for NewsBot 2.0.

All tunable settings live here so that notebooks, tests and the integrated
system share one source of truth. Values can be overridden with environment
variables (for example NEWSBOT_RANDOM_STATE=7) or by passing keyword arguments
to ``NewsBot2Config``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default):
    """Read an environment variable and cast it to the type of ``default``."""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        return default


@dataclass
class NewsBot2Config:
    """Central configuration object for every NewsBot 2.0 component."""

    # ---- Paths -------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    results_dir: Path = PROJECT_ROOT / "data" / "results"

    # Dataset file names (downloaded from Kaggle, see docs/user_guide.md)
    bbc_file: str = "BBC News Train.csv"
    huffpost_file: str = "News_Category_Dataset_v3.json"

    # ---- General -------------------------------------------------------------
    random_state: int = field(default_factory=lambda: _env("NEWSBOT_RANDOM_STATE", 42))
    max_articles: int = field(default_factory=lambda: _env("NEWSBOT_MAX_ARTICLES", 2000))
    huffpost_sample_size: int = field(default_factory=lambda: _env("NEWSBOT_HUFFPOST_SAMPLE", 8000))

    # ---- Classification ------------------------------------------------------
    tfidf_max_features: int = 10000
    tfidf_ngram_range: tuple = (1, 2)
    tfidf_sublinear_tf: bool = True          # best setting found in the midterm
    confidence_threshold: float = 0.60       # below this, flag for human review
    secondary_label_threshold: float = 0.25  # multi-label: secondary category cut-off

    # ---- Topic modeling ------------------------------------------------------
    n_topics: int = 10
    topic_candidate_range: tuple = (6, 8, 10, 12, 15)
    topic_top_words: int = 10

    # ---- Sentiment -----------------------------------------------------------
    strong_sentiment_threshold: float = 0.5
    anomaly_z_threshold: float = 2.0

    # ---- Language models (used when the libraries are available) --------------
    summarizer_model: str = "sshleifer/distilbart-cnn-12-6"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    translation_model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}"
    use_transformers: bool = field(default_factory=lambda: bool(_env("NEWSBOT_USE_TRANSFORMERS", 1)))

    # ---- Multilingual ----------------------------------------------------------
    supported_languages: tuple = ("en", "es", "fr", "de", "it", "pt")

    # ---- Conversation ----------------------------------------------------------
    intent_confidence_threshold: float = 0.35
    default_top_k: int = 5

    def ensure_dirs(self) -> None:
        """Create the data directories if they do not exist yet."""
        for path in (self.raw_data_dir, self.processed_data_dir, self.models_dir, self.results_dir):
            Path(path).mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        """Return the configuration as a plain dictionary (useful for logging)."""
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()}


DEFAULT_CONFIG = NewsBot2Config()
