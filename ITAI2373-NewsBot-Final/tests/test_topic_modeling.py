"""Tests for topic modeling, summarization, search and multilingual utilities."""

import numpy as np
import pytest

from src.analysis.topic_modeler import TopicModeler
from src.language_models.embeddings import SemanticSearchEngine
from src.language_models.summarizer import IntelligentSummarizer, rouge_scores
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import chrf_score


@pytest.mark.parametrize("method", ["lda", "nmf"])
def test_topic_model_fits(corpus, method):
    tm = TopicModeler(n_topics=4, method=method, min_df=2)
    doc_topic = tm.fit_transform(corpus["text"])
    assert doc_topic.shape == (len(corpus), 4)
    assert np.allclose(doc_topic.sum(axis=1), 1)
    assert len(tm.get_topic_words(0, 5)) == 5
    coherence = tm.coherence_npmi()["mean"]
    assert -1 <= coherence <= 1
    assert 0 < tm.topic_diversity() <= 1


def test_topic_trends_and_clusters(corpus):
    tm = TopicModeler(n_topics=4, method="nmf", min_df=2)
    tm.fit_transform(corpus["text"])
    trends = tm.topic_trends(corpus["date"], freq="YS")
    assert len(trends) == 4
    emerging = tm.emerging_topics(trends, top_n=2)
    assert len(emerging["emerging"]) == 2
    clusters = tm.cluster_articles(4)
    assert sum(clusters["sizes"].values()) == len(corpus)
    assert tm.get_article_topics("the team won the cup")[0]["weight"] > 0


def test_extractive_summary_is_shorter():
    s = IntelligentSummarizer(use_transformers=False)
    text = " ".join(f"Sentence number {i} talks about the economy and markets today." for i in range(12))
    out = s.summarize_article(text, "brief")
    assert out["method"] == "extractive"
    assert len(out["summary"].split()) < len(text.split())
    assert out["quality"]["compression_ratio"] < 1
    assert s.generate_headlines(text)["informative"]


def test_multi_document_summary(corpus):
    s = IntelligentSummarizer(use_transformers=False)
    summary = s.summarize_multiple_articles(corpus["text"].head(10).tolist(), focus_topic="election", n_sentences=3)
    assert summary


def test_rouge_and_chrf_identity():
    assert rouge_scores("the cat sat", "the cat sat")["rougeL"] == 1.0
    assert rouge_scores("the cat sat", "dogs run fast")["rouge1"] == 0.0
    assert chrf_score("hola mundo", "hola mundo") == 100.0


def test_semantic_search_ranks_relevant_documents(corpus):
    engine = SemanticSearchEngine(embedding_model=None)
    engine.encode_documents(corpus["text"].tolist(), corpus[["title", "category", "date"]])
    hits = engine.semantic_search("election vote parliament government", top_k=5)
    assert sum(h["category"] == "Politics" for h in hits) >= 4
    filtered = engine.semantic_search("goal", top_k=3, filters={"category": "Sports"})
    assert all(h["category"] == "Sports" for h in filtered)
    assert engine.expand_query("election vote")


@pytest.mark.parametrize("text,lang", [
    ("El gobierno anunció que la economía crecerá más de lo esperado este año", "es"),
    ("Le gouvernement a annoncé que l'économie va croître plus que prévu cette année", "fr"),
    ("Die Regierung hat angekündigt, dass die Wirtschaft in diesem Jahr stärker wächst", "de"),
    ("The government announced that the economy will grow faster than expected this year", "en"),
])
def test_language_detection(text, lang):
    assert LanguageDetector().detect_language(text)["language"] == lang
