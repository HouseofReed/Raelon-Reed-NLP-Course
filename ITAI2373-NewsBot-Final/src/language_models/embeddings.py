"""
Semantic embeddings and semantic search (Module 10).

Documents are encoded as dense vectors so that search works on meaning, not
only on shared keywords. With ``sentence-transformers`` installed (Colab), the
pre-trained all-MiniLM-L6-v2 model is used; otherwise Latent Semantic
Analysis (TF-IDF + truncated SVD) provides the embeddings.

Capabilities: semantic search, similar-article retrieval, query expansion,
clustering and near-duplicate detection.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..data_processing.feature_extractor import FeatureExtractor
from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import logger


class SemanticSearchEngine:
    """Embedding-based search over an article collection."""

    def __init__(self, embedding_model: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2",
                 random_state: int = 42):
        self.preprocessor = TextPreprocessor()
        self.features = FeatureExtractor(max_features=20000, ngram_range=(1, 2), min_df=2, max_df=0.8,
                                         embedding_model=embedding_model, random_state=random_state)
        self.random_state = random_state
        self.embeddings: Optional[np.ndarray] = None
        self.documents: List[str] = []
        self.metadata: Optional[pd.DataFrame] = None
        self._uses_st = False

    @property
    def backend(self) -> str:
        """Name of the embedding method in use."""
        return self.features.embedding_backend or "not fitted"

    def _prep(self, texts):
        # sentence-transformers work best on natural text; LSA needs preprocessed text
        """Prepare texts for the active embedding backend."""
        return list(texts) if self._uses_st else self.preprocessor.preprocess_batch(texts)

    def encode_documents(self, documents: Sequence[str], metadata: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Embed the collection (and keep optional metadata such as title/category/date)."""
        self.documents = [str(d) for d in documents]
        self._uses_st = self.features._load_sentence_transformer() is not None
        self.embeddings = self.features.fit_embeddings(self._prep(self.documents))
        self.metadata = metadata.reset_index(drop=True) if metadata is not None else None
        logger.info("Encoded %d documents with %s", len(self.documents), self.backend)
        return self.embeddings

    def _encode_query(self, text: str) -> np.ndarray:
        """Embed a single query text."""
        return self.features.embed(self._prep([text]))[0]

    def _results(self, scores: np.ndarray, top_k: int, exclude: Optional[int] = None,
                 mask: Optional[np.ndarray] = None) -> List[dict]:
        """Format the top-scoring documents with their metadata."""
        scores = scores.copy()
        if exclude is not None:
            scores[exclude] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        idx = [i for i in scores.argsort()[::-1][:top_k] if np.isfinite(scores[i])]
        out = []
        for i in idx:
            item = {"index": int(i), "score": round(float(scores[i]), 4), "preview": self.documents[i][:160]}
            if self.metadata is not None:
                for col in ("title", "category", "date", "source"):
                    if col in self.metadata.columns:
                        val = self.metadata.iloc[i][col]
                        item[col] = str(val.date()) if hasattr(val, "date") and not pd.isna(val) else (
                            None if pd.isna(val) else val)
            out.append(item)
        return out

    def semantic_search(self, query_text: str, top_k: int = 5, filters: Optional[dict] = None) -> List[dict]:
        """Rank documents by cosine similarity to a natural-language query.

        ``filters`` may restrict results by metadata, for example
        {"category": "Technology", "date_from": "2016-01-01", "date_to": "2016-12-31"}.
        """
        if self.embeddings is None:
            raise RuntimeError("Call encode_documents first")
        scores = self.embeddings @ self._encode_query(query_text)
        return self._results(scores, top_k, mask=self._filter_mask(filters))

    def _filter_mask(self, filters: Optional[dict]) -> Optional[np.ndarray]:
        """Boolean mask of documents that satisfy metadata filters."""
        if not filters or self.metadata is None:
            return None
        mask = np.ones(len(self.documents), dtype=bool)
        md = self.metadata
        if filters.get("category") and "category" in md:
            mask &= md["category"].str.lower().eq(str(filters["category"]).lower()).values
        if "date" in md and (filters.get("date_from") or filters.get("date_to")):
            dates = pd.to_datetime(md["date"])
            if filters.get("date_from"):
                mask &= (dates >= pd.Timestamp(filters["date_from"])).fillna(False).values
            if filters.get("date_to"):
                mask &= (dates <= pd.Timestamp(filters["date_to"])).fillna(False).values
        return mask

    def find_similar_articles(self, query_article, top_k: int = 5) -> List[dict]:
        """Similar articles to an index in the collection or to a new article text."""
        if isinstance(query_article, (int, np.integer)):
            return self._results(self.embeddings @ self.embeddings[int(query_article)], top_k,
                                 exclude=int(query_article))
        return self._results(self.embeddings @ self._encode_query(str(query_article)), top_k)

    def expand_query(self, query_text: str, n_terms: int = 5, top_docs: int = 10) -> List[str]:
        """Pseudo-relevance feedback: add the most distinctive terms of the top results."""
        hits = self.semantic_search(query_text, top_k=top_docs)
        if not hits:
            return []
        tfidf = self.features.tfidf
        rows = tfidf.transform(self.preprocessor.preprocess_batch([self.documents[h["index"]] for h in hits]))
        scores = np.asarray(rows.mean(axis=0)).ravel()
        names = tfidf.get_feature_names_out()
        query_terms = set(self.preprocessor.preprocess(query_text).split())
        expanded = [names[i] for i in scores.argsort()[::-1] if names[i] not in query_terms]
        return expanded[:n_terms]

    def cluster_similar_content(self, n_clusters: int = 8) -> dict:
        """KMeans clusters of the embedding space with representative articles."""
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=self.random_state)
        labels = km.fit_predict(self.embeddings)
        reps = {}
        for c in range(n_clusters):
            members = np.where(labels == c)[0]
            centre = km.cluster_centers_[c]
            best = members[np.argmax(self.embeddings[members] @ centre)]
            reps[int(c)] = {"size": int(len(members)), "representative": self.documents[best][:140]}
        return {"labels": labels, "clusters": reps}

    def find_near_duplicates(self, threshold: float = 0.95, max_pairs: int = 50) -> List[tuple]:
        """Pairs of documents whose embeddings are almost identical."""
        sims = self.embeddings @ self.embeddings.T
        np.fill_diagonal(sims, 0)
        i_idx, j_idx = np.where(np.triu(sims) >= threshold)
        pairs = sorted(zip(i_idx, j_idx, sims[i_idx, j_idx]), key=lambda t: -t[2])[:max_pairs]
        return [(int(i), int(j), round(float(s), 4)) for i, j, s in pairs]
