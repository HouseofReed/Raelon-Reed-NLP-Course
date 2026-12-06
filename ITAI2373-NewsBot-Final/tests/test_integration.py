"""End-to-end tests of the integrated NewsBot 2.0 system and its conversation interface."""

from src.conversation.intent_classifier import IntentClassifier

HAND_WRITTEN_QUERIES = [
    ("show me the latest football stories", "search"),
    ("give me a quick summary of election news", "summarize"),
    ("are people positive about the new phone?", "sentiment"),
    ("how did business coverage change between 2015 and 2018", "trends"),
    ("compare politics with technology coverage", "compare"),
    ("who is Alice Morgan", "entity_info"),
    ("what themes appear most often", "topics"),
    ("translate this article to French", "translate"),
    ("which category does this text fall into", "classify"),
    ("hey, what can you do?", "help"),
]


def test_intent_classifier_accuracy():
    ic = IntentClassifier().train()
    assert ic.evaluation_["accuracy"] >= 0.9
    result = ic.evaluate_on([q for q, _ in HAND_WRITTEN_QUERIES], [i for _, i in HAND_WRITTEN_QUERIES])
    assert result["accuracy"] >= 0.7, result["errors"]


def test_comprehensive_analysis_returns_all_sections(built_system):
    text = ("Alice Morgan said Acme Corp shares rose after a record profit. Investors welcomed the strong growth. "
            "The bank expects the market to keep improving in London.")
    result = built_system.comprehensive_analysis(text)
    for key in ("language", "classification", "sentiment", "entities", "topics", "summary", "headlines",
                "enhancements", "processing_seconds"):
        assert key in result, key
    assert result["classification"]["category"] == "Business"
    assert "errors" not in result


def test_edge_cases(built_system):
    assert "error" in built_system.comprehensive_analysis("")
    assert "error" in built_system.comprehensive_analysis("too short")
    long_text = "The team won the match. " * 2000
    assert built_system.comprehensive_analysis(long_text)["classification"]["category"] == "Sports"
    batch = built_system.batch_analysis(["The team won the cup final easily today", None, 12345])
    assert len(batch) == 3


def test_non_english_input_is_detected(built_system):
    result = built_system.comprehensive_analysis(
        "El gobierno anunció nuevas medidas para la economía y el mercado de trabajo este año")
    assert result["language"]["language"] == "es"
    assert "cultural_context" in result


def test_conversation_with_follow_up(built_system):
    built_system.conversation.reset()
    first = built_system.query_interface("show me positive technology news")
    assert first["intent"] == "search"
    assert first["slots"]["category"] == "Technology"
    follow = built_system.query_interface("what about sports?")
    assert follow["follow_up"] and follow["intent"] == "search"
    assert follow["slots"]["category"] == "Sports"
    assert follow["slots"]["sentiment"] == "positive"  # remembered from the first turn


def test_query_types_produce_answers(built_system):
    for query in ("summarize politics coverage", "what is the sentiment of business news",
                  "how has politics coverage changed over time", "compare sports and politics",
                  "what are the main topics", "classify this: the striker scored in the cup final", "help"):
        response = built_system.query_interface(query)["response"]
        assert isinstance(response, str) and len(response) > 10
        assert "problem" not in response.lower(), (query, response)


def test_insights_report(built_system):
    report = built_system.generate_insights_report("comprehensive")
    assert report["insights"]
    assert "topic_trends" in report
