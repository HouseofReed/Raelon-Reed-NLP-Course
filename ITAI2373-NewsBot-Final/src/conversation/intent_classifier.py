"""
Intent classification for user queries (Modules 7 and 12).

A labeled set of example queries is generated from templates and slot
values, then a TF-IDF (word + character n-gram) logistic regression model
is trained on it. Character n-grams make the model tolerant of typos and
word variants. Queries below the confidence threshold are labeled
"unknown", which triggers a clarification response.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

INTENTS = ("search", "summarize", "sentiment", "trends", "compare", "entity_info", "topics",
           "translate", "classify", "help")

_SLOTS = {
    "topic": ["technology", "tech", "politics", "the economy", "sports", "football", "elections", "climate change",
              "health", "movies", "music", "the stock market", "artificial intelligence", "brexit", "the olympics",
              "smartphones", "taxes", "immigration", "business", "entertainment"],
    "entity": ["Microsoft", "Apple", "Google", "Tony Blair", "Gordon Brown", "Chelsea", "the BBC", "Sony",
               "Donald Trump", "Barack Obama", "Facebook", "Amazon", "the EU", "China"],
    "time": ["this week", "last month", "in 2016", "this year", "recently", "last year", "in 2014", "since 2018", ""],
    "lang": ["Spanish", "French", "German", "Italian", "Portuguese"],
}

_TEMPLATES = {
    "search": ["show me {topic} news {time}", "find articles about {topic}", "any news on {entity} {time}?",
               "search for {topic} stories", "I want to read about {topic}", "get me the latest on {entity}",
               "what's new with {entity}", "list articles mentioning {entity}", "show positive {topic} news {time}",
               "find negative stories about {topic}", "news about {topic} {time} please", "look up {entity}"],
    "summarize": ["summarize {topic} news {time}", "give me a summary of {entity} coverage",
                  "what happened with {topic} {time}? sum it up", "brief me on {topic}",
                  "tl;dr of {entity} articles", "can you summarise the {topic} stories",
                  "short overview of {topic} news", "key points about {entity}", "recap {topic} {time}"],
    "sentiment": ["what is the sentiment of {topic} news", "how positive is {entity} coverage",
                  "is coverage of {topic} negative {time}?", "tone of {entity} articles",
                  "how do people feel about {entity}", "mood of {topic} news {time}",
                  "is {topic} news mostly good or bad", "emotional tone of {topic} coverage"],
    "trends": ["how has {topic} coverage changed over time", "trend of {topic} news since 2014",
               "is {topic} becoming more popular", "show the timeline of {entity} mentions",
               "what topics are emerging {time}", "how did sentiment about {topic} evolve",
               "{topic} news over the years", "rising and falling topics {time}", "trending topics {time}"],
    "compare": ["compare {entity} and Google coverage", "{entity} vs Apple", "compare {topic} and sports news",
                "difference between {entity} and Microsoft coverage", "which is more positive, {topic} or politics",
                "contrast coverage of {entity} with Amazon", "compare sentiment of {topic} versus business"],
    "entity_info": ["who is {entity}", "tell me about {entity}", "how is {entity} connected to Microsoft",
                    "what is the relationship between {entity} and the EU", "who is linked to {entity}",
                    "what do we know about {entity}", "connections of {entity}", "how are {entity} and China related"],
    "topics": ["what topics are in the news", "what are the main themes {time}", "list the main topics",
               "what are people writing about {time}", "show topic clusters", "main subjects in {topic} news",
               "which themes dominate the coverage", "discover hidden topics"],
    "translate": ["translate this to {lang}", "translate the article into {lang}", "what does this mean in English",
                  "can you translate {topic} news to {lang}", "show it in {lang}", "{lang} version please",
                  "convert this text from {lang}"],
    "classify": ["what category is this article", "classify this: {entity} reported record profits",
                 "which section does this story belong to", "is this article about {topic}",
                 "categorize the following text", "what kind of news is this"],
    "help": ["help", "what can you do", "how do I use this", "what questions can I ask", "hi", "hello",
             "show me the commands", "what are your features", "thanks"],
}


def generate_training_queries(n_per_template: int = 6, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Expand templates with random slot values into a labeled query set."""
    rng = random.Random(seed)
    queries, labels = [], []
    for intent, templates in _TEMPLATES.items():
        for template in templates:
            for _ in range(n_per_template):
                q = template.format(**{k: rng.choice(v) for k, v in _SLOTS.items()})
                q = " ".join(q.split())
                if rng.random() < 0.3:
                    q = q.lower()
                if rng.random() < 0.2:
                    q = q.capitalize()
                queries.append(q)
                labels.append(intent)
    return queries, labels


class IntentClassifier:
    """Classify a user query into one of the NewsBot intents."""

    def __init__(self, confidence_threshold: float = 0.35, random_state: int = 42):
        self.confidence_threshold = confidence_threshold
        self.random_state = random_state
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
        ])
        self.pipeline = Pipeline([("features", features),
                                  ("clf", LogisticRegression(C=10, max_iter=3000, random_state=random_state))])
        self.evaluation_: Dict = {}

    def train(self, queries: List[str] | None = None, labels: List[str] | None = None,
              evaluate: bool = True) -> "IntentClassifier":
        """Train the intent model (on generated queries by default) and store a held-out evaluation."""
        if queries is None:
            queries, labels = generate_training_queries(seed=self.random_state)
        if evaluate:
            X_tr, X_te, y_tr, y_te = train_test_split(queries, labels, test_size=0.2, stratify=labels,
                                                      random_state=self.random_state)
            self.pipeline.fit(X_tr, y_tr)
            preds = self.pipeline.predict(X_te)
            self.evaluation_ = {"accuracy": round(float(accuracy_score(y_te, preds)), 4),
                                "report": classification_report(y_te, preds, output_dict=True, zero_division=0),
                                "n_train": len(X_tr), "n_test": len(X_te)}
        self.pipeline.fit(queries, labels)
        return self

    def classify_intent(self, user_query: str) -> dict:
        """Most likely intent with confidence; 'unknown' below the confidence threshold."""
        probs = self.pipeline.predict_proba([user_query])[0]
        classes = self.pipeline.classes_
        order = np.argsort(probs)[::-1]
        intent, conf = classes[order[0]], float(probs[order[0]])
        return {"intent": intent if conf >= self.confidence_threshold else "unknown",
                "raw_intent": intent, "confidence": round(conf, 4),
                "alternatives": [(classes[i], round(float(probs[i]), 4)) for i in order[1:3]]}

    def evaluate_on(self, queries: List[str], labels: List[str]) -> dict:
        """Accuracy on a separate, hand-written query set."""
        preds = [self.classify_intent(q)["raw_intent"] for q in queries]
        return {"accuracy": round(float(accuracy_score(labels, preds)), 4),
                "errors": [(q, l, p) for q, l, p in zip(queries, labels, preds) if l != p]}
