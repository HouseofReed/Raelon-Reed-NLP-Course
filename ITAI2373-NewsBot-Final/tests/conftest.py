"""Shared test fixtures: a small synthetic, dated news corpus.

The synthetic articles are only used to test that the code works; all
reported results in the notebooks and documents come from the real datasets.
"""

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VOCAB = {
    "Business": ["company", "market", "shares", "profit", "bank", "investors", "growth", "economy", "sales", "firm"],
    "Sports": ["match", "team", "player", "goal", "coach", "season", "championship", "victory", "league", "cup"],
    "Politics": ["election", "government", "minister", "party", "vote", "parliament", "policy", "campaign", "tax", "law"],
    "Technology": ["software", "phone", "internet", "users", "computer", "digital", "online", "chip", "app", "network"],
}
NAMES = ["Alice Morgan", "Brian Patel", "Carla Diaz", "Daniel Kim", "Acme Corp", "Globex", "London", "Paris"]
POSITIVE = ["great", "success", "strong", "record", "win"]
NEGATIVE = ["crisis", "loss", "weak", "fear", "decline"]


def make_corpus(n_per_class=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for cat, words in VOCAB.items():
        for i in range(n_per_class):
            sentences = []
            for _ in range(5):
                body = " ".join(rng.choice(words) for _ in range(8))
                tone = rng.choice(POSITIVE if rng.random() < 0.5 else NEGATIVE)
                name = rng.choice(NAMES)
                sentences.append(f"{name} said the {body} showed {tone} results.")
            text = " ".join(sentences)
            rows.append({"article_id": f"{cat}_{i}", "title": sentences[0][:60], "content": text, "text": text,
                         "category": cat, "date": pd.Timestamp(2015 + i % 4, 1 + i % 12, 1),
                         "source": "synthetic", "language": "en"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def corpus():
    return make_corpus()


@pytest.fixture(scope="session")
def bbc_path():
    for p in (ROOT / "data" / "raw" / "BBC News Train.csv", Path("BBC News Train.csv")):
        if p.exists():
            return p
    return None


@pytest.fixture(scope="session")
def built_system(corpus):
    from config.settings import NewsBot2Config
    from src.newsbot_system import NewsBot2System

    config = NewsBot2Config(use_transformers=False, n_topics=4)
    system = NewsBot2System(config)
    system.build(corpus)
    return system
