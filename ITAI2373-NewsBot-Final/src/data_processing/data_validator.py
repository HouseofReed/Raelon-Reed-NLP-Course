"""
Data loading and data quality checks for NewsBot 2.0.

Two Kaggle datasets are used:

* **BBC News Classification** (``BBC News Train.csv``): 1,490 full-length,
  labeled articles in five categories. Used for classification, NER and
  summarization, continuing from the midterm.
* **News Category Dataset** (``News_Category_Dataset_v3.json``, HuffPost,
  2012-2022): about 210,000 headlines and short descriptions with publication
  dates. Used for everything that needs time: topic evolution and sentiment
  trends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..utils.optional import logger

BBC_CATEGORY_NAMES = {
    "business": "Business",
    "entertainment": "Entertainment",
    "politics": "Politics",
    "sport": "Sports",
    "tech": "Technology",
}

# HuffPost categories mapped to NewsBot categories (unmapped categories are dropped)
HUFFPOST_CATEGORY_MAP = {
    "POLITICS": "Politics",
    "BUSINESS": "Business",
    "MONEY": "Business",
    "TECH": "Technology",
    "SCIENCE": "Science",
    "SPORTS": "Sports",
    "ENTERTAINMENT": "Entertainment",
    "COMEDY": "Entertainment",
    "WELLNESS": "Health",
    "HEALTHY LIVING": "Health",
    "WORLD NEWS": "World",
    "THE WORLDPOST": "World",
    "WORLDPOST": "World",
    "GREEN": "Environment",
    "ENVIRONMENT": "Environment",
}


def _find_column(columns, candidates):
    """First column whose lowercase name is in ``candidates``."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def load_bbc(path: str | Path, min_words: int = 50, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load the BBC News dataset into a standard NewsBot data frame.

    Returns columns: article_id, title, content, text, category, date, source, language.
    The Kaggle text has no separate title, so the first sentence-like chunk
    (first 10 words) is stored as an approximate title.
    """
    raw = pd.read_csv(path)
    text_col = _find_column(raw.columns, ("text", "content", "article"))
    cat_col = _find_column(raw.columns, ("category", "label", "class"))
    id_col = _find_column(raw.columns, ("articleid", "article_id", "id"))
    if text_col is None or cat_col is None:
        raise ValueError(f"Could not find text/category columns in {list(raw.columns)}")

    df = pd.DataFrame({
        "article_id": raw[id_col].astype(str) if id_col else [f"bbc_{i}" for i in range(len(raw))],
        "content": raw[text_col].astype(str).str.strip(),
    })
    labels = raw[cat_col].astype(str).str.strip()
    df["category"] = labels.str.lower().map(BBC_CATEGORY_NAMES).fillna(labels.str.title())
    df["title"] = df["content"].str.split().str[:10].str.join(" ")
    df["text"] = df["content"]
    df["date"] = pd.NaT
    df["source"] = "BBC News"
    df["language"] = "en"

    df = df[df["content"].str.split().str.len() >= min_words]
    if drop_duplicates:
        df = df.drop_duplicates(subset="content")
    return df.reset_index(drop=True)


def load_huffpost(path: str | Path, sample_size: Optional[int] = 8000, random_state: int = 42,
                  category_map: dict | None = None) -> pd.DataFrame:
    """Load the HuffPost News Category dataset (JSON lines) with dates.

    A sample is drawn evenly across years so that topic and sentiment trends
    are not dominated by the busiest years.
    """
    category_map = category_map or HUFFPOST_CATEGORY_MAP
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    raw = pd.DataFrame(records)
    raw["category"] = raw["category"].map(category_map)
    raw = raw.dropna(subset=["category"])
    raw["title"] = raw["headline"].fillna("").astype(str).str.strip()
    raw["content"] = raw["short_description"].fillna("").astype(str).str.strip()
    raw["text"] = (raw["title"] + ". " + raw["content"]).str.strip(". ")
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date"])
    raw = raw[raw["text"].str.split().str.len() >= 8]
    raw = raw.drop_duplicates(subset="text")

    if sample_size and len(raw) > sample_size:
        raw["year"] = raw["date"].dt.year
        per_year = int(np.ceil(sample_size / raw["year"].nunique()))
        raw = (pd.concat([g.sample(n=min(len(g), per_year), random_state=random_state)
                          for _, g in raw.groupby("year")])
               .drop(columns="year"))

    df = pd.DataFrame({
        "article_id": [f"hp_{i}" for i in range(len(raw))],
        "title": raw["title"].values,
        "content": raw["content"].values,
        "text": raw["text"].values,
        "category": raw["category"].values,
        "date": raw["date"].values,
        "source": "HuffPost",
        "language": "en",
        "link": raw.get("link", pd.Series([""] * len(raw))).values,
    })
    return df.sort_values("date").reset_index(drop=True)


def find_dataset(filename: str, search_dirs=None) -> Optional[Path]:
    """Look for a dataset file in the usual places (data/raw, cwd, Colab content)."""
    search_dirs = search_dirs or []
    candidates = [Path(d) / filename for d in search_dirs] + [
        Path(filename),
        Path("data/raw") / filename,
        Path("/content") / filename,
        Path("/content/data") / filename,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


class DataValidator:
    """Data quality checks run before any model is trained."""

    def __init__(self, min_words: int = 8, max_imbalance_ratio: float = 3.0):
        self.min_words = min_words
        self.max_imbalance_ratio = max_imbalance_ratio

    def validate(self, df: pd.DataFrame, text_col: str = "text", label_col: str = "category") -> dict:
        """Return a dictionary report of data quality issues."""
        report = {"n_rows": int(len(df)), "issues": []}
        if len(df) == 0:
            report["issues"].append("Dataset is empty")
            return report

        missing = df[[text_col, label_col]].isna().sum().to_dict()
        report["missing_values"] = {k: int(v) for k, v in missing.items()}
        if any(missing.values()):
            report["issues"].append("Missing text or labels")

        words = df[text_col].astype(str).str.split().str.len()
        report["avg_words"] = round(float(words.mean()), 1)
        report["median_words"] = float(words.median())
        report["short_texts"] = int((words < self.min_words).sum())
        if report["short_texts"]:
            report["issues"].append(f"{report['short_texts']} texts shorter than {self.min_words} words")

        report["duplicates"] = int(df[text_col].duplicated().sum())
        if report["duplicates"]:
            report["issues"].append(f"{report['duplicates']} duplicate texts")

        counts = df[label_col].value_counts()
        report["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        report["imbalance_ratio"] = round(float(counts.max() / counts.min()), 2)
        if report["imbalance_ratio"] > self.max_imbalance_ratio:
            report["issues"].append(f"Class imbalance ratio {report['imbalance_ratio']}")

        sample = "".join(df[text_col].astype(str).head(300))
        letters = [c for c in sample if c.isalpha()]
        report["uppercase_share"] = round(sum(c.isupper() for c in letters) / max(len(letters), 1), 4)
        if report["uppercase_share"] < 0.01:
            report["issues"].append("Text is lowercased: NER and proper-noun tagging will be weaker")

        if "date" in df.columns and df["date"].notna().any():
            report["date_range"] = (str(pd.Timestamp(df["date"].min()).date()),
                                    str(pd.Timestamp(df["date"].max()).date()))
        else:
            report["date_range"] = None

        report["passed"] = len(report["issues"]) == 0
        logger.info("Validation: %d rows, %d issue(s)", report["n_rows"], len(report["issues"]))
        return report
