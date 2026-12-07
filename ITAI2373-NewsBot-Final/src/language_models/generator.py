"""
Content enhancement and insight generation (Modules 10-12).

``ContentEnhancer`` adds context to an article using the rest of the
collection as a knowledge source (no paid APIs):

* background on each key entity: how often and in which categories it is
  covered, and the overall tone of that coverage
* related articles found by semantic search
* statistical context: how the article compares with typical articles in its
  category (length, sentiment)
* information gaps: entities and terms that related coverage mentions but
  this article does not
* cross-referencing: numbers and claims about an entity that other articles
  report differently, as a prompt for human fact-checking (not an automatic
  verdict)

``generate_insights`` turns collection-level statistics into plain-language
findings for business users.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import pandas as pd

from ..data_processing.text_preprocessor import TextPreprocessor

_NUMBER_RE = re.compile(r"(\$|£|€)?\b\d[\d,.]*\s?(%|percent|bn|billion|million|m|k|trillion)?", re.I)


class ContentEnhancer:
    """Add contextual information and generate insights from a collection."""

    def __init__(self, search_engine=None, entity_mapper=None, sentiment_analyzer=None,
                 corpus: Optional[pd.DataFrame] = None):
        self.search = search_engine
        self.entities = entity_mapper
        self.sentiment = sentiment_analyzer
        self.corpus = corpus.reset_index(drop=True) if corpus is not None else None
        self.preprocessor = TextPreprocessor()
        self._entity_index: Dict[str, List[int]] = {}

    def index_entities(self, entity_lists: List[List[dict]]) -> None:
        """Map each canonical entity to the corpus rows that mention it."""
        index = defaultdict(list)
        for row, ents in enumerate(entity_lists):
            for name in {e.get("canonical", e["normalized"]) for e in ents}:
                index[name].append(row)
        self._entity_index = dict(index)

    # ---------------------------------------------------------- single article
    def entity_background(self, name: str) -> Optional[dict]:
        """Coverage statistics for one entity across the collection."""
        rows = self._entity_index.get(name)
        if not rows or self.corpus is None:
            return None
        sub = self.corpus.iloc[rows]
        info = {"entity": name, "articles": len(rows),
                "categories": sub["category"].value_counts().head(3).to_dict() if "category" in sub else {}}
        if "polarity" in sub:
            info["avg_coverage_sentiment"] = round(float(sub["polarity"].mean()), 3)
        if "date" in sub and sub["date"].notna().any():
            dates = pd.to_datetime(sub["date"])
            info["first_seen"], info["last_seen"] = str(dates.min().date()), str(dates.max().date())
        return info

    def enhance_article(self, article_text: str, entities: Optional[List[dict]] = None,
                        category: Optional[str] = None, polarity: Optional[float] = None,
                        top_k: int = 3) -> dict:
        """Context for one article: entity background, related coverage, statistics and gaps."""
        enhancement: dict = {}
        if entities:
            names = [n for n, _ in Counter(e.get("canonical", e["normalized"]) for e in entities).most_common(5)]
            enhancement["entity_background"] = [b for b in (self.entity_background(n) for n in names) if b]
        related = []
        if self.search is not None and self.search.embeddings is not None:
            related = [r for r in self.search.find_similar_articles(article_text, top_k=top_k + 1)
                       if r["score"] < 0.999][:top_k]
            enhancement["related_articles"] = related
        if self.corpus is not None and category and "category" in self.corpus:
            same = self.corpus[self.corpus["category"] == category]
            if len(same):
                words = len(str(article_text).split())
                typical = same["text"].str.split().str.len()
                ctx = {"category": category, "length_percentile": round(float((typical < words).mean() * 100), 1)}
                if polarity is not None and "polarity" in same:
                    ctx["sentiment_percentile"] = round(float((same["polarity"] < polarity).mean() * 100), 1)
                    ctx["category_avg_sentiment"] = round(float(same["polarity"].mean()), 3)
                enhancement["statistical_context"] = ctx
        if related:
            enhancement["information_gaps"] = self.detect_information_gaps(
                article_text, [self.search.documents[r["index"]] for r in related])
        return enhancement

    def detect_information_gaps(self, article_text: str, related_texts: List[str], top_n: int = 6) -> List[str]:
        """Terms that are prominent in related coverage but absent from this article."""
        own = set(self.preprocessor.preprocess(article_text).split())
        counts = Counter()
        for t in related_texts:
            counts.update(set(self.preprocessor.preprocess(t).split()))
        gaps = [w for w, c in counts.most_common() if w not in own and c >= max(2, len(related_texts) // 2)]
        return gaps[:top_n]

    def cross_reference_facts(self, article_text: str, entity: str, max_items: int = 5) -> dict:
        """Compare numbers reported near an entity with other articles mentioning it.

        This highlights potential inconsistencies for a human fact-checker; it
        does not decide which source is correct.
        """
        def numbers_near(text, name):
            """Numbers in sentences that mention ``name``."""
            found = []
            for sent in self.preprocessor.split_sentences(text):
                if name.lower() in sent.lower():
                    found += [m.group(0).strip() for m in _NUMBER_RE.finditer(sent) if len(m.group(0).strip()) > 1]
            return found

        own = numbers_near(article_text, entity)
        others = []
        for row in self._entity_index.get(entity.lower(), [])[:50]:
            text = self.corpus.iloc[row]["text"]
            nums = numbers_near(text, entity)
            if nums:
                others.append({"row": int(row), "numbers": nums[:5], "preview": text[:120]})
        return {"entity": entity, "numbers_in_article": own[:max_items], "other_reports": others[:max_items],
                "note": "Numbers are listed for human review; differences may reflect different dates or measures."}

    # ---------------------------------------------------------- collection insights
    @staticmethod
    def generate_insights(df: pd.DataFrame, topic_trends: Optional[pd.DataFrame] = None,
                          emerging: Optional[dict] = None, top_entities: Optional[List[tuple]] = None) -> List[str]:
        """Plain-language findings from a collection with category/polarity/date columns."""
        insights = []
        if "category" in df:
            counts = df["category"].value_counts()
            insights.append(f"The collection contains {len(df):,} articles across {counts.size} categories; "
                            f"{counts.index[0]} is the largest ({counts.iloc[0] / len(df):.0%}).")
        if {"category", "polarity"} <= set(df.columns):
            by_cat = df.groupby("category")["polarity"].mean().sort_values()
            insights.append(f"{by_cat.index[-1]} coverage is the most positive (average {by_cat.iloc[-1]:+.2f}) and "
                            f"{by_cat.index[0]} the most negative ({by_cat.iloc[0]:+.2f}).")
            neg_share = df.assign(neg=df["polarity"] <= -0.05).groupby("category")["neg"].mean().sort_values()
            insights.append(f"{neg_share.iloc[-1]:.0%} of {neg_share.index[-1]} articles are negative in tone, "
                            f"compared with {neg_share.iloc[0]:.0%} of {neg_share.index[0]} articles.")
        if "date" in df and df["date"].notna().any() and "polarity" in df:
            dated = df.dropna(subset=["date"])
            yearly = dated.groupby(pd.to_datetime(dated["date"]).dt.year.astype(int))["polarity"].mean()
            if len(yearly) > 1:
                insights.append(f"Average sentiment moved from {yearly.iloc[0]:+.2f} in {yearly.index[0]} to "
                                f"{yearly.iloc[-1]:+.2f} in {yearly.index[-1]}; the most negative year was "
                                f"{yearly.idxmin()} ({yearly.min():+.2f}).")
        if emerging:
            if emerging.get("emerging"):
                insights.append("Fastest-growing topics: " + "; ".join(t for t, _ in emerging["emerging"]) + ".")
            if emerging.get("declining"):
                insights.append("Declining topics: " + "; ".join(t for t, _ in emerging["declining"]) + ".")
        if top_entities:
            insights.append("Most connected entities in the knowledge graph: " +
                            ", ".join(n for n, _ in top_entities[:5]) + ".")
        return insights
