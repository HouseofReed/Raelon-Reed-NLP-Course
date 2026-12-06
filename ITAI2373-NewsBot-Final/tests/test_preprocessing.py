"""Tests for text preprocessing and data validation."""

import pandas as pd

from src.data_processing.data_validator import DataValidator
from src.data_processing.feature_extractor import FeatureExtractor
from src.data_processing.text_preprocessor import TextPreprocessor


def test_clean_text_removes_noise():
    tp = TextPreprocessor()
    cleaned = tp.clean_text("Visit https://example.com NOW! <b>Great</b> deal @user #news 2024")
    assert "http" not in cleaned and "<b>" not in cleaned and "@user" not in cleaned
    assert cleaned == cleaned.lower()
    assert "2024" not in cleaned


def test_negations_are_kept_and_reporting_words_removed():
    tp = TextPreprocessor()
    tokens = tp.preprocess("The minister said the plan is not working").split()
    assert "not" in tokens
    assert "said" not in tokens
    assert "the" not in tokens


def test_sentence_split_and_tokenize():
    tp = TextPreprocessor()
    sentences = tp.split_sentences("First sentence here. Second one! Is this the third? Yes.")
    assert len(sentences) == 4
    assert tp.tokenize("Shares rose 3.5% to $10") == ["Shares", "rose", "3.5", "to", "10"]


def test_empty_and_none_inputs():
    tp = TextPreprocessor()
    assert tp.clean_text(None) == ""
    assert tp.preprocess("") == ""
    assert tp.split_sentences("") == []


def test_preprocessing_stats(corpus):
    tp = TextPreprocessor()
    processed = tp.preprocess_batch(corpus["text"].head(20))
    stats = tp.stats(corpus["text"].head(20).tolist(), processed)
    assert stats["avg_words_after"] < stats["avg_words_before"]
    assert 0 < stats["length_reduction_pct"] < 100


def test_validator_reports_issues(corpus):
    df = pd.concat([corpus, corpus.head(3)])  # add duplicates
    report = DataValidator().validate(df)
    assert report["duplicates"] == 3
    assert report["imbalance_ratio"] >= 1
    assert report["date_range"] is not None


def test_feature_extractor_embeddings_are_normalized(corpus):
    fe = FeatureExtractor(max_features=500, lsa_components=20)
    emb = fe.fit_embeddings(TextPreprocessor().preprocess_batch(corpus["text"]))
    norms = (emb ** 2).sum(axis=1) ** 0.5
    assert emb.shape[0] == len(corpus)
    assert abs(norms.mean() - 1) < 1e-6
    stats = FeatureExtractor.text_statistics("One two three. Four five.")
    assert stats["word_count"] == 5 and stats["sentence_count"] == 2


def test_load_huffpost_format(tmp_path):
    import json

    from src.data_processing.data_validator import load_huffpost

    rows = [{"link": "x", "headline": f"Headline number {i} about markets", "category": cat,
             "short_description": "A short description with enough words to keep", "authors": "A",
             "date": f"{2013 + i % 5}-0{1 + i % 9}-15"} for i, cat in enumerate(["POLITICS", "TECH", "WELLNESS",
                                                                                 "STYLE", "SPORTS"] * 4)]
    path = tmp_path / "hp.json"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    df = load_huffpost(path, sample_size=None)
    assert set(df["category"]) == {"Politics", "Technology", "Health", "Sports"}  # STYLE is not mapped
    assert df["date"].notna().all() and df["date"].is_monotonic_increasing
    assert df["text"].str.contains("Headline").all()
