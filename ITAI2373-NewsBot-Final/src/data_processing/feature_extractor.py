"""
Feature extraction: TF-IDF, dense semantic embeddings and handcrafted features.

The TF-IDF settings (unigrams + bigrams, sublinear TF, 10,000 features) are the
best configuration found by cross-validation in the midterm project.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..utils.optional import logger, optional_import


class FeatureExtractor:
    """Create TF-IDF, embedding and statistical features for news articles."""

    def __init__(self, max_features: int = 10000, ngram_range=(1, 2), sublinear_tf: bool = True,
                 min_df: int = 2, max_df: float = 0.8, embedding_model: Optional[str] = None,
                 lsa_components: int = 200, random_state: int = 42):
        self.tfidf = TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range),
                                     sublinear_tf=sublinear_tf, min_df=min_df, max_df=max_df)
        self.embedding_model_name = embedding_model
        self.lsa_components = lsa_components
        self.random_state = random_state
        self._st_model = None
        self._lsa = None
        self.embedding_backend = None

    # ------------------------------------------------------------------ TF-IDF
    def fit_tfidf(self, texts: List[str]):
        """Fit the TF-IDF vectorizer and return the document-term matrix."""
        return self.tfidf.fit_transform(texts)

    def transform_tfidf(self, texts: List[str]):
        """TF-IDF vectors for new texts with the fitted vocabulary."""
        return self.tfidf.transform(texts)

    def top_terms_per_class(self, X, labels, n: int = 10) -> dict:
        """Mean TF-IDF score of each term within each class, top ``n`` terms."""
        labels = np.asarray(labels)
        names = self.tfidf.get_feature_names_out()
        result = {}
        for label in sorted(set(labels)):
            mean_scores = np.asarray(X[labels == label].mean(axis=0)).ravel()
            idx = mean_scores.argsort()[::-1][:n]
            result[str(label)] = [(names[i], round(float(mean_scores[i]), 4)) for i in idx]
        return result

    # -------------------------------------------------------------- embeddings
    def _load_sentence_transformer(self):
        """Load the sentence-transformer model once, if available."""
        if self._st_model is None and self.embedding_model_name:
            st = optional_import("sentence_transformers")
            if st is not None:
                try:
                    self._st_model = st.SentenceTransformer(self.embedding_model_name)
                except Exception as exc:
                    logger.warning("Sentence-transformer unavailable (%s); using LSA embeddings", exc)
        return self._st_model

    def fit_embeddings(self, texts: List[str]) -> np.ndarray:
        """Dense, L2-normalized document embeddings.

        Uses a pre-trained sentence-transformer when available, otherwise
        Latent Semantic Analysis (TF-IDF reduced with truncated SVD).
        """
        model = self._load_sentence_transformer()
        if model is not None:
            self.embedding_backend = f"sentence-transformers ({self.embedding_model_name})"
            return np.asarray(model.encode(list(texts), batch_size=64, show_progress_bar=False,
                                           normalize_embeddings=True))
        X = self.tfidf.fit_transform(texts) if not hasattr(self.tfidf, "vocabulary_") else self.tfidf.transform(texts)
        n_comp = max(2, min(self.lsa_components, X.shape[1] - 1, X.shape[0] - 1))
        self._lsa = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.embedding_backend = f"LSA ({n_comp} dimensions)"
        return normalize(self._lsa.fit_transform(X))

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed new texts with the backend chosen by ``fit_embeddings``."""
        if self._st_model is not None:
            return np.asarray(self._st_model.encode(list(texts), show_progress_bar=False,
                                                    normalize_embeddings=True))
        if self._lsa is None:
            raise RuntimeError("Call fit_embeddings first")
        return normalize(self._lsa.transform(self.tfidf.transform(texts)))

    # ----------------------------------------------------------- statistics
    @staticmethod
    def text_statistics(text: str) -> dict:
        """Simple readability-style statistics for one article."""
        words = str(text).split()
        sentences = [s for s in str(text).replace("!", ".").replace("?", ".").split(".") if s.strip()]
        n_words = len(words)
        return {
            "word_count": n_words,
            "char_count": len(str(text)),
            "sentence_count": len(sentences),
            "avg_sentence_length": round(n_words / max(len(sentences), 1), 1),
            "avg_word_length": round(sum(len(w) for w in words) / max(n_words, 1), 2),
            "lexical_diversity": round(len({w.lower() for w in words}) / max(n_words, 1), 3),
        }
