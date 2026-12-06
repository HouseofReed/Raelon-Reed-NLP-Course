"""
NewsBot 2.0 integrated system (orchestrator).

``NewsBot2System`` owns every component and exposes:

* ``build(...)``: train/fit all components on the article collections
* ``comprehensive_analysis(text)``: full analysis of one article in any
  supported language
* ``batch_analysis(texts)``: many articles with per-article error handling
* ``query_interface(question)``: conversational access in natural language
* ``generate_insights_report(...)``: collection-level business insights

It also implements the capabilities the conversational interface calls
(search, summaries, sentiment, trends, comparisons, entity information,
topics, translation and classification).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import NewsBot2Config

from .analysis.classifier import NewsClassifier
from .analysis.ner_extractor import EntityRelationshipMapper, normalize_entity
from .analysis.sentiment_analyzer import SentimentAnalyzer
from .analysis.topic_modeler import TopicModeler
from .conversation.intent_classifier import IntentClassifier
from .conversation.query_processor import QueryProcessor
from .data_processing.data_validator import DataValidator
from .data_processing.text_preprocessor import TextPreprocessor
from .language_models.embeddings import SemanticSearchEngine
from .language_models.generator import ContentEnhancer
from .language_models.summarizer import IntelligentSummarizer
from .multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from .multilingual.language_detector import LanguageDetector
from .multilingual.translator import Translator
from .utils.optional import logger


class NewsBot2System:
    """Complete NewsBot 2.0 system with all components integrated."""

    def __init__(self, config: Optional[NewsBot2Config] = None):
        self.config = config or NewsBot2Config()
        c = self.config
        self.preprocessor = TextPreprocessor()
        self.validator = DataValidator()
        self.classifier = NewsClassifier(max_features=c.tfidf_max_features, ngram_range=c.tfidf_ngram_range,
                                         confidence_threshold=c.confidence_threshold,
                                         secondary_threshold=c.secondary_label_threshold,
                                         random_state=c.random_state, preprocessor=self.preprocessor)
        self.sentiment = SentimentAnalyzer(strong_threshold=c.strong_sentiment_threshold,
                                           use_transformers=c.use_transformers, emotion_model=c.emotion_model)
        self.entities = EntityRelationshipMapper()
        self.topics = TopicModeler(n_topics=c.n_topics, method="nmf", random_state=c.random_state,
                                   preprocessor=self.preprocessor)
        self.summarizer = IntelligentSummarizer(use_transformers=c.use_transformers, model_name=c.summarizer_model)
        self.search = SemanticSearchEngine(embedding_model=c.embedding_model if c.use_transformers else None,
                                           random_state=c.random_state)
        self.detector = LanguageDetector(supported=c.supported_languages)
        self.translator = Translator(model_template=c.translation_model_template, use_transformers=c.use_transformers)
        self.cross_lingual = CrossLingualAnalyzer(self.translator, self.detector, self.classifier, self.sentiment,
                                                  self.entities, self.search)
        self.enhancer: Optional[ContentEnhancer] = None
        self.conversation: Optional[QueryProcessor] = None
        self.collection: Optional[pd.DataFrame] = None
        self.build_report: Dict = {}
        self.is_built = False

    # ================================================================ building
    def build(self, labeled_df: pd.DataFrame, collection_df: Optional[pd.DataFrame] = None,
              kg_max_articles: int = 3000, select_topics: bool = False) -> dict:
        """Fit every component.

        labeled_df:    articles with text/category used to train the classifier (BBC).
        collection_df: the searchable collection (for example BBC + HuffPost with dates).
                       Defaults to ``labeled_df``.
        """
        report: Dict = {"timings": {}}
        collection = (collection_df if collection_df is not None else labeled_df).reset_index(drop=True).copy()

        t = time.time()
        report["validation"] = self.validator.validate(collection)
        self.classifier.train(labeled_df["text"], labeled_df["category"])
        report["timings"]["classifier"] = round(time.time() - t, 1)

        t = time.time()
        sent = self.sentiment.analyze_corpus(collection["text"].tolist())
        collection["polarity"] = sent["polarity"].values
        collection["sentiment_label"] = sent["label"].values
        report["timings"]["sentiment"] = round(time.time() - t, 1)

        t = time.time()
        if select_topics:
            report["topic_selection"] = self.topics.select_n_topics(collection["text"],
                                                                    self.config.topic_candidate_range).to_dict("records")
        else:
            self.topics.fit_transform(collection["text"])
        dominant = self.topics.doc_topic_.argmax(axis=1)
        labels = self.topics.topic_labels()
        collection["topic"] = [labels[i] for i in dominant]
        report["topic_coherence"] = self.topics.coherence_npmi()["mean"]
        report["timings"]["topics"] = round(time.time() - t, 1)

        t = time.time()
        meta_cols = [c for c in ("title", "category", "date", "source") if c in collection]
        self.search.encode_documents(collection["text"].tolist(), collection[meta_cols])
        report["timings"]["embeddings"] = round(time.time() - t, 1)

        t = time.time()
        kg_rows = collection.sample(n=min(kg_max_articles, len(collection)), random_state=self.config.random_state) \
            if len(collection) > kg_max_articles else collection
        self.entities.build_knowledge_graph(kg_rows["text"].tolist(), kg_rows["category"].tolist())
        entity_lists = [[] for _ in range(len(collection))]
        for row_idx, ents in zip(kg_rows.index, self.entities.doc_entities_):
            entity_lists[row_idx] = [dict(e, canonical=self.entities.alias_map.get(e["normalized"], e["normalized"]))
                                     for e in ents]
        report["timings"]["knowledge_graph"] = round(time.time() - t, 1)

        self.collection = collection
        self.enhancer = ContentEnhancer(self.search, self.entities, self.sentiment, collection)
        self.enhancer.index_entities(entity_lists)

        reference_date = pd.to_datetime(collection["date"]).max() if "date" in collection and \
            collection["date"].notna().any() else None
        self.conversation = QueryProcessor(
            self,
            IntentClassifier(self.config.intent_confidence_threshold, self.config.random_state).train(),
            known_entities=[n for n, _ in self.entities.entity_counts.most_common(500)],
            reference_date=reference_date,
            categories=collection["category"].unique().tolist(),
        )
        report["n_labeled"], report["n_collection"] = int(len(labeled_df)), int(len(collection))
        report["backends"] = self.backends()
        self.build_report = report
        self.is_built = True
        logger.info("NewsBot 2.0 built: %s", report["timings"])
        return report

    def backends(self) -> dict:
        """Which implementation each component is using (full models or fallbacks)."""
        return {"sentiment": self.sentiment.backend, "emotions": self.sentiment.emotion_backend,
                "ner": self.entities.backend, "summarizer": self.summarizer.backend,
                "embeddings": self.search.backend, "language_detection": self.detector.backend,
                "translation": self.translator.backend}

    # ======================================================= single article
    def comprehensive_analysis(self, article_text: str, title: str = "", translate: bool = True) -> dict:
        """Full analysis of one article; non-English text is translated first."""
        if not self.is_built:
            raise RuntimeError("Call build() before analyzing articles")
        text = str(article_text or "").strip()
        if len(text.split()) < 5:
            return {"error": "Please provide at least a sentence of article text (5+ words)."}
        start = time.time()
        result: Dict = {"input_words": len(text.split())}
        lang = self.detector.detect_language(text)
        result["language"] = lang
        english = text
        if translate and lang["language"] not in ("en", "unknown") and lang["reliable"]:
            tr = self.translator.translate_text(text, lang["language"], "en")
            result["translation"] = {k: tr[k] for k in ("success", "model") if k in tr}
            if tr["success"]:
                english = tr["translation"]
                result["translation"]["english_text"] = english
            result["cultural_context"] = self.cross_lingual.extract_cultural_context(text, lang["language"])

        full = f"{title}. {english}" if title else english
        steps = {
            "classification": lambda: self.classifier.explain_prediction(full),
            "sentiment": lambda: self.sentiment.analyze_sentiment(english),
            "entities": lambda: self.entities.extract_entities(english),
            "relationships": lambda: [r for r in self.entities.extract_relationships(english)
                                      if r["type"] != "cooccurrence"],
            "topics": lambda: self.topics.get_article_topics(full),
            "summary": lambda: self.summarizer.summarize_article(english, "balanced"),
            "headlines": lambda: self.summarizer.generate_headlines(english),
        }
        for name, fn in steps.items():
            try:
                result[name] = fn()
            except Exception as exc:  # one failing component must not break the whole analysis
                logger.warning("%s failed: %s", name, exc)
                result[name] = None
                result.setdefault("errors", {})[name] = str(exc)
        try:
            ents = result.get("entities") or []
            if ents:
                result["aspect_sentiment"] = self.sentiment.aspect_sentiment(
                    english, list({e["text"] for e in ents})[:8])
            result["enhancements"] = self.enhancer.enhance_article(
                full, ents, (result.get("classification") or {}).get("category"),
                (result.get("sentiment") or {}).get("polarity"))
        except Exception as exc:
            result.setdefault("errors", {})["enhancements"] = str(exc)
        result["processing_seconds"] = round(time.time() - start, 3)
        return result

    def batch_analysis(self, articles: List[str], light: bool = True) -> pd.DataFrame:
        """Analyze many articles; failures are recorded per article instead of stopping the batch."""
        rows = []
        for i, text in enumerate(articles):
            try:
                if not isinstance(text, str) or len(text.split()) < 3:
                    rows.append({"index": i, "error": "invalid input: expected article text of 3+ words"})
                    continue
                if light:
                    cls = self.classifier.predict_with_confidence(text)
                    sent = self.sentiment.analyze_sentiment(text, include_emotions=False)
                    rows.append({"index": i, "category": cls["category"], "confidence": cls["confidence"],
                                 "needs_review": cls["needs_review"], "sentiment": sent["label"],
                                 "polarity": sent["polarity"], "language": self.detector.detect_language(text)["language"],
                                 "error": None})
                else:
                    a = self.comprehensive_analysis(text)
                    rows.append({"index": i, "category": (a.get("classification") or {}).get("category"),
                                 "sentiment": (a.get("sentiment") or {}).get("label"),
                                 "n_entities": len(a.get("entities") or []), "error": a.get("error")})
            except Exception as exc:
                rows.append({"index": i, "error": f"{type(exc).__name__}: {exc}"})
        return pd.DataFrame(rows)

    # =================================================== conversation entry
    def query_interface(self, user_query: str, article_text: Optional[str] = None) -> dict:
        """Answer a natural-language question through the conversational interface."""
        if self.conversation is None:
            raise RuntimeError("Call build() first")
        return self.conversation.process_query(user_query, article_text)

    # ============================================= capabilities for queries
    def _filtered(self, filters: Optional[dict]) -> pd.DataFrame:
        """Collection rows that satisfy category, date and sentiment filters."""
        df = self.collection
        if not filters:
            return df
        mask = pd.Series(True, index=df.index)
        if filters.get("category"):
            mask &= df["category"].str.lower() == filters["category"].lower()
        if filters.get("date_from") or filters.get("date_to"):
            dates = pd.to_datetime(df["date"])
            if filters.get("date_from"):
                mask &= (dates >= pd.Timestamp(filters["date_from"])).fillna(False)
            if filters.get("date_to"):
                mask &= (dates <= pd.Timestamp(filters["date_to"])).fillna(False)
        if filters.get("sentiment") == "positive":
            mask &= df["polarity"] >= 0.05
        elif filters.get("sentiment") == "negative":
            mask &= df["polarity"] <= -0.05
        return df[mask]

    def _matching(self, query: str, filters: Optional[dict], k: int = 50, min_score: float = 0.15) -> pd.DataFrame:
        """Collection rows ranked by semantic similarity to ``query`` (after filters)."""
        sub = self._filtered(filters)
        if sub.empty:
            return sub
        q = self.search._encode_query(query)
        scores = self.search.embeddings[sub.index.values] @ q
        sub = sub.assign(score=scores).sort_values("score", ascending=False)
        generic = not query.strip() or query.strip().lower() in {"news", "articles", "all"}
        return sub.head(k) if generic else sub[sub["score"] >= min_score].head(k)

    def search_articles(self, query: str, filters: Optional[dict] = None, k: int = 5) -> dict:
        """Top ``k`` articles for a query, with metadata and relevance scores."""
        hits = self._matching(query, filters, k=k, min_score=0.0)
        results = []
        for idx, row in hits.iterrows():
            results.append({"index": int(idx), "score": round(float(row["score"]), 4),
                            "title": row.get("title"), "category": row.get("category"),
                            "date": str(pd.Timestamp(row["date"]).date()) if pd.notna(row.get("date")) else None,
                            "polarity": round(float(row["polarity"]), 3), "preview": str(row["text"])[:160]})
        return {"results": results, "last_text": hits["text"].iloc[0] if len(hits) else None}

    def summarize_articles(self, query: str, filters: Optional[dict] = None, k: int = 15) -> dict:
        """Multi-document summary of the articles that match a query."""
        hits = self._matching(query, filters, k=k)
        if hits.empty:
            return {"summary": "", "n_articles": 0}
        summary = self.summarizer.summarize_multiple_articles(hits["text"].tolist(), focus_topic=query, n_sentences=4)
        return {"summary": summary, "n_articles": int(len(hits)), "last_text": summary}

    def sentiment_summary(self, query: str, filters: Optional[dict] = None, k: int = 200) -> dict:
        """Average sentiment, label distribution and main emotion of matching articles."""
        hits = self._matching(query, filters, k=k)
        if hits.empty:
            return {"n_articles": 0}
        avg = float(hits["polarity"].mean())
        dist = hits["sentiment_label"].value_counts(normalize=True).to_dict()
        emotions = self.sentiment.detect_emotions(" ".join(hits["text"].head(30)))
        return {"n_articles": int(len(hits)), "avg_polarity": round(avg, 4),
                "label": "positive" if avg >= 0.05 else "negative" if avg <= -0.05 else "neutral",
                "distribution": {k2: round(v, 3) for k2, v in dist.items()},
                "top_emotion": next(iter(emotions), None)}

    def trend_summary(self, query: str, filters: Optional[dict] = None, freq: str = "YS", k: int = 2000) -> dict:
        """Article counts and sentiment per period, peaks, anomalies and emerging topics."""
        generic = not query or any(w in query.lower() for w in ("topic", "trending", "emerging"))
        hits = self._filtered(filters) if generic else self._matching(query, filters, k=k, min_score=0.2)
        hits = hits.dropna(subset=["date"]) if "date" in hits else hits.iloc[0:0]
        if hits.empty:
            return {"periods": []}
        timeline = self.sentiment.track_sentiment_over_time(hits, freq=freq)
        periods = [{"period": str(pd.Timestamp(r["date"]).year) if freq == "YS" else str(pd.Timestamp(r["date"]).date()),
                    "count": int(r["n_articles"]), "sentiment": round(float(r["avg_sentiment"]), 3)}
                   for _, r in timeline.iterrows()]
        anomalies = self.sentiment.detect_sentiment_anomalies(timeline, z_threshold=self.config.anomaly_z_threshold,
                                                              window=3)
        out = {"periods": periods, "n_articles": int(len(hits)),
               "peak": max(periods, key=lambda p: p["count"])["period"],
               "anomalies": [str(pd.Timestamp(d).year) for d in anomalies.loc[anomalies["is_anomaly"], "date"]]}
        if generic:
            trends = self.topics.topic_trends(self.collection["date"], freq="YS")
            out["emerging"] = [t for t, _ in self.topics.emerging_topics(trends)["emerging"]]
        return out

    def compare_coverage(self, targets: List[str], filters: Optional[dict] = None) -> dict:
        """Compare coverage volume, tone and category of two subjects or categories."""
        comparison, indices = [], []
        for target in targets[:2]:
            cat = next((c for c in self.collection["category"].unique() if c.lower() == target.lower()), None)
            hits = self._filtered(dict(filters or {}, category=cat)) if cat else self._matching(target, filters, k=200,
                                                                                                  min_score=0.25)
            indices.append(set(hits.index))
            comparison.append({"target": target, "n_articles": int(len(hits)),
                               "avg_polarity": round(float(hits["polarity"].mean()), 4) if len(hits) else 0.0,
                               "top_category": hits["category"].mode().iloc[0] if len(hits) else None})
        shared = len(indices[0] & indices[1]) if len(indices) == 2 else 0
        return {"comparison": comparison, "shared_articles": shared}

    def entity_info(self, entity: str, other: Optional[str] = None) -> dict:
        """Background on one entity, or how two entities are connected."""
        name = self.entities.alias_map.get(normalize_entity(entity), normalize_entity(entity))
        if other:
            return {"connection": self.entities.find_entity_connections(entity, other)}
        background = self.enhancer.entity_background(name)
        neighbors = []
        if name in self.entities.graph:
            neighbors = [n for n, _ in sorted(self.entities.graph[name].items(), key=lambda kv: -kv[1]["weight"])]
        return {"background": background, "neighbors": neighbors}

    def topics_overview(self, filters: Optional[dict] = None) -> dict:
        """Topic shares within the filtered collection."""
        sub = self._filtered(filters)
        if sub.empty:
            return {"topics": []}
        shares = self.topics.doc_topic_[sub.index.values].mean(axis=0)
        labels = self.topics.topic_labels()
        order = np.argsort(shares)[::-1]
        return {"topics": [{"label": labels[i], "share": float(shares[i])} for i in order]}

    def translate(self, text: str, target_language: str = "en") -> dict:
        """Translate text into ``target_language`` (source language is detected)."""
        lang = self.detector.detect_language(text)["language"]
        source = lang if lang != "unknown" else "en"
        if source == target_language:
            target_language = "en" if source != "en" else "es"
        return self.translator.translate_text(text, source, target_language)

    def classify_text(self, text: str) -> dict:
        """Category, confidence and explanation for a piece of text."""
        return self.classifier.explain_prediction(text)

    # ================================================== insights report
    def generate_insights_report(self, report_type: str = "comprehensive") -> dict:
        """Collection-level insights. report_type: summary, comprehensive, trends."""
        df = self.collection
        report: Dict = {"report_type": report_type, "n_articles": int(len(df))}
        trends = emerging = None
        if "date" in df and df["date"].notna().any():
            trends = self.topics.topic_trends(df["date"], freq="YS")
            emerging = self.topics.emerging_topics(trends)
        report["insights"] = ContentEnhancer.generate_insights(df, trends, emerging, self.entities.top_entities(10))
        if report_type in ("comprehensive", "trends") and trends is not None:
            report["topic_trends"] = trends.round(4)
            timeline = self.sentiment.track_sentiment_over_time(df, freq="YS", group_col="category")
            report["sentiment_by_year"] = timeline
        if report_type == "comprehensive":
            report["category_sentiment"] = df.groupby("category")["polarity"].agg(["mean", "count"]).round(3)
            report["topics"] = self.topics.topic_labels(4)
            report["top_entities"] = self.entities.top_entities(15)
        return report
