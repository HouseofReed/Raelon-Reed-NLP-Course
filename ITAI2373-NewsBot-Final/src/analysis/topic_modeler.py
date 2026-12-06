"""
Topic modeling and content discovery (Module 9).

* LDA (on word counts) and NMF (on TF-IDF), both from scikit-learn.
* Topic quality: NPMI coherence (how often a topic's top words appear together
  in documents) and topic diversity (share of unique words across topics).
* Model selection: compare several topic counts by coherence.
* Topic evolution: share of each topic per time period, with emerging and
  declining topics identified from the trend slope.
* Clustering: KMeans on document-topic distributions, scored with silhouette.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import logger


class TopicModeler:
    """LDA/NMF topic modeling with coherence evaluation and trend analysis."""

    def __init__(self, n_topics: int = 10, method: str = "lda", max_features: int = 5000,
                 min_df: int = 3, max_df: float = 0.5, random_state: int = 42,
                 preprocessor: Optional[TextPreprocessor] = None):
        if method not in ("lda", "nmf"):
            raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics = n_topics
        self.method = method
        self.random_state = random_state
        self.preprocessor = preprocessor or TextPreprocessor()
        vec_cls = CountVectorizer if method == "lda" else TfidfVectorizer
        self.vectorizer = vec_cls(max_features=max_features, min_df=min_df, max_df=max_df)
        self.model = None
        self.doc_topic_: Optional[np.ndarray] = None
        self._binary_dtm = None
        self.feature_names_: Optional[np.ndarray] = None

    # ------------------------------------------------------------- fitting
    def _make_model(self, k: int):
        """Create an LDA or NMF model with ``k`` topics."""
        if self.method == "lda":
            return LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=25,
                                             random_state=self.random_state)
        return NMF(n_components=k, init="nndsvda", max_iter=400, random_state=self.random_state)

    def fit_transform(self, documents: Sequence[str]) -> np.ndarray:
        """Train the topic model; return the document-topic matrix (rows sum to 1)."""
        processed = self.preprocessor.preprocess_batch(documents)
        dtm = self.vectorizer.fit_transform(processed)
        self.feature_names_ = self.vectorizer.get_feature_names_out()
        self._binary_dtm = (dtm > 0).astype(np.int32).tocsc()
        self.model = self._make_model(self.n_topics)
        doc_topic = self.model.fit_transform(dtm)
        self.doc_topic_ = self._normalize_rows(doc_topic)
        logger.info("%s with %d topics fitted on %d documents", self.method.upper(), self.n_topics, dtm.shape[0])
        return self.doc_topic_

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
        """Scale each row to sum to 1 (topic distributions)."""
        sums = matrix.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1
        return matrix / sums

    def transform(self, documents: Sequence[str]) -> np.ndarray:
        """Topic distributions for new documents."""
        dtm = self.vectorizer.transform(self.preprocessor.preprocess_batch(documents))
        return self._normalize_rows(self.model.transform(dtm))

    # ------------------------------------------------------------- inspection
    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[str]:
        """Top ``n_words`` words of one topic, most important first."""
        weights = self.model.components_[topic_id]
        return [self.feature_names_[i] for i in weights.argsort()[::-1][:n_words]]

    def get_topics(self, n_words: int = 10) -> Dict[int, List[str]]:
        """Top words for every topic, keyed by topic id."""
        return {k: self.get_topic_words(k, n_words) for k in range(self.model.n_components)}

    def topic_labels(self, n_words: int = 3) -> Dict[int, str]:
        """Short human-readable labels from each topic's top words."""
        return {k: " / ".join(self.get_topic_words(k, n_words)) for k in range(self.model.n_components)}

    def get_article_topics(self, article_text: str, top_n: int = 3) -> List[dict]:
        """Main topics of a single article with their weights."""
        dist = self.transform([article_text])[0]
        labels = self.topic_labels()
        return [{"topic_id": int(i), "label": labels[int(i)], "weight": round(float(dist[i]), 4)}
                for i in dist.argsort()[::-1][:top_n]]

    # ------------------------------------------------------------- quality
    def coherence_npmi(self, n_words: int = 10) -> Dict[str, float]:
        """Mean NPMI coherence per topic using document co-occurrence (range -1 to 1)."""
        n_docs = self._binary_dtm.shape[0]
        vocab_index = {w: i for i, w in enumerate(self.feature_names_)}
        per_topic = []
        for k in range(self.model.n_components):
            idx = [vocab_index[w] for w in self.get_topic_words(k, n_words)]
            cols = self._binary_dtm[:, idx]
            df = np.asarray(cols.sum(axis=0)).ravel()
            co = (cols.T @ cols).toarray()
            scores = []
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    p_ij = co[i, j] / n_docs
                    if p_ij == 0:
                        scores.append(-1.0)
                        continue
                    p_i, p_j = df[i] / n_docs, df[j] / n_docs
                    pmi = np.log(p_ij / (p_i * p_j))
                    scores.append(float(pmi / -np.log(p_ij)) if p_ij < 1 else 1.0)
            per_topic.append(float(np.mean(scores)))
        return {"mean": round(float(np.mean(per_topic)), 4),
                "per_topic": [round(s, 4) for s in per_topic]}

    def topic_diversity(self, n_words: int = 10) -> float:
        """Share of unique words among all topics' top words (1.0 = no overlap)."""
        words = [w for k in range(self.model.n_components) for w in self.get_topic_words(k, n_words)]
        return round(len(set(words)) / len(words), 4)

    def select_n_topics(self, documents: Sequence[str], candidates=(6, 8, 10, 12, 15)) -> pd.DataFrame:
        """Fit several topic counts and compare coherence and diversity."""
        rows = []
        original = self.n_topics
        for k in candidates:
            self.n_topics = k
            self.fit_transform(documents)
            rows.append({"n_topics": k, "coherence_npmi": self.coherence_npmi()["mean"],
                         "diversity": self.topic_diversity()})
        results = pd.DataFrame(rows)
        best = int(results.sort_values(["coherence_npmi", "diversity"], ascending=False).iloc[0]["n_topics"])
        self.n_topics = best if best else original
        self.fit_transform(documents)
        logger.info("Selected %d topics by NPMI coherence", self.n_topics)
        return results

    def topic_alignment(self, categories: Sequence[str]) -> pd.DataFrame:
        """Average topic weight per labeled category (how topics map to categories)."""
        df = pd.DataFrame(self.doc_topic_, columns=list(self.topic_labels().values()))
        df["category"] = list(categories)
        return df.groupby("category").mean().round(3)

    # ------------------------------------------------------------- trends
    def topic_trends(self, dates: Sequence, freq: str = "YS") -> pd.DataFrame:
        """Average share of each topic per period (rows: periods, columns: topics)."""
        df = pd.DataFrame(self.doc_topic_, columns=list(self.topic_labels().values()))
        df["date"] = pd.to_datetime(list(dates))
        df = df.dropna(subset=["date"])
        return df.groupby(pd.Grouper(key="date", freq=freq)).mean().dropna(how="all")

    @staticmethod
    def emerging_topics(trends: pd.DataFrame, top_n: int = 3) -> dict:
        """Rank topics by the slope of their share over time."""
        x = np.arange(len(trends))
        slopes = {col: float(np.polyfit(x, trends[col].values, 1)[0]) for col in trends.columns}
        ordered = sorted(slopes.items(), key=lambda kv: kv[1])
        return {
            "emerging": [(t, round(s, 5)) for t, s in ordered[::-1][:top_n]],
            "declining": [(t, round(s, 5)) for t, s in ordered[:top_n]],
        }

    # ------------------------------------------------------------- clustering
    def cluster_articles(self, n_clusters: Optional[int] = None) -> dict:
        """Group articles by topic distribution with KMeans."""
        k = n_clusters or self.model.n_components
        km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
        labels = km.fit_predict(self.doc_topic_)
        sample = min(len(labels), 3000)
        sil = silhouette_score(self.doc_topic_[:sample], labels[:sample]) if k > 1 else 0.0
        topic_names = self.topic_labels()
        centers = {int(c): topic_names[int(km.cluster_centers_[c].argmax())] for c in range(k)}
        return {"labels": labels, "silhouette": round(float(sil), 4), "cluster_main_topic": centers,
                "sizes": {int(c): int((labels == c).sum()) for c in range(k)}}

    # ------------------------------------------------------------- visualization
    def visualize_topics(self, n_words: int = 8, path: Optional[str] = None):
        """Bar chart grid of the top words for every topic."""
        import matplotlib.pyplot as plt

        k = self.model.n_components
        cols = 4
        rows = int(np.ceil(k / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows))
        axes = np.array(axes).reshape(-1)
        for t in range(k):
            weights = self.model.components_[t]
            idx = weights.argsort()[::-1][:n_words]
            axes[t].barh([self.feature_names_[i] for i in idx][::-1], weights[idx][::-1], color="#4C72B0")
            axes[t].set_title(f"Topic {t}", fontsize=10)
            axes[t].tick_params(labelsize=8)
        for ax in axes[k:]:
            ax.axis("off")
        fig.suptitle(f"{self.method.upper()} topics: top words", fontsize=13)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=120, bbox_inches="tight")
        return fig
