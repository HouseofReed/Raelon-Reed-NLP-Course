"""Tests for the enhanced classifier, sentiment analysis and NER."""

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.analysis.classifier import NewsClassifier, expected_calibration_error
from src.analysis.ner_extractor import EntityRelationshipMapper, normalize_entity
from src.analysis.sentiment_analyzer import SentimentAnalyzer


@pytest.fixture(scope="module")
def trained(corpus):
    train, test = train_test_split(corpus, test_size=0.25, stratify=corpus["category"], random_state=0)
    clf = NewsClassifier(max_features=2000).train(train["text"], train["category"])
    return clf, test


def test_probabilities_are_valid_and_consistent(trained):
    clf, test = trained
    probs = clf.predict_proba(test["text"])
    assert np.allclose(probs.sum(axis=1), 1)
    # predicted labels must always match the highest probability (midterm bug)
    assert (clf.predict(test["text"]) == clf.classes_[probs.argmax(axis=1)]).all()


def test_accuracy_on_separable_data(trained):
    clf, test = trained
    assert clf.evaluate(test["text"], test["category"])["accuracy"] >= 0.9


def test_confidence_output_structure(trained):
    clf, _ = trained
    result = clf.predict_with_confidence("The team scored a late goal to win the cup final")
    assert result["category"] == "Sports"
    assert set(result) >= {"confidence", "alternatives", "labels", "needs_review", "is_multi_topic"}
    assert len(result["alternatives"]) == len(clf.classes_) - 1


def test_unrelated_text_is_flagged_for_review(trained):
    clf, _ = trained
    assert clf.predict_with_confidence("purple elephants sing quietly under the moon")["needs_review"]


def test_explanation_lists_terms(trained):
    clf, _ = trained
    exp = clf.explain_prediction("Investors pushed company shares higher as bank profit grew")
    assert exp["key_terms"] and exp["similar_articles"]


def test_ece_bounds():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert 0 <= expected_calibration_error(probs, ["a", "b"], np.array(["a", "b"])) <= 1


def test_sentiment_direction_and_negation():
    sa = SentimentAnalyzer(use_transformers=False)
    pos = sa.analyze_sentiment("The company reported a record profit. Investors celebrated the great success.")
    neg = sa.analyze_sentiment("The crisis caused heavy losses. Officials warned of further decline.")
    assert pos["polarity"] > 0 > neg["polarity"]
    assert sa.score_sentence("This is not a success") < sa.score_sentence("This is a success")


def test_aspect_sentiment_and_time_tracking(corpus):
    sa = SentimentAnalyzer(use_transformers=False)
    aspects = sa.aspect_sentiment("Acme had a great year. Globex suffered a crisis.", ["Acme", "Globex"])
    assert aspects["Acme"]["polarity"] > aspects["Globex"]["polarity"]
    df = corpus.assign(polarity=sa.analyze_corpus(corpus["text"].tolist())["polarity"].values)
    timeline = sa.track_sentiment_over_time(df, freq="YS")
    assert len(timeline) == 4
    flagged = sa.detect_sentiment_anomalies(timeline, window=2)
    assert "is_anomaly" in flagged


def test_entity_normalization_and_graph(corpus):
    assert normalize_entity("Mr. Blair's") == "blair"
    mapper = EntityRelationshipMapper()
    graph = mapper.build_knowledge_graph(corpus["text"].head(60).tolist(), corpus["category"].head(60).tolist())
    assert graph.number_of_nodes() > 0
    a, b = list(graph.edges())[0]
    assert mapper.find_entity_connections(a, b)["connected"]
    assert not mapper.find_entity_connections("nobody here", a)["connected"]
