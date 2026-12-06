"""
Enhanced news classification (Modules 3, 4 and 7).

Improvements over the midterm classifier:
* **Ensemble**: soft-voting ensemble of a calibrated linear SVM, logistic
  regression and complement Naive Bayes on sublinear TF-IDF features.
* **Consistent confidence**: the predicted category is always the class with
  the highest ensemble probability (the midterm exposed a mismatch between
  SVM ``predict`` and ``predict_proba``).
* **Multi-label output**: a secondary category is reported when its probability
  is high, for multi-topic articles such as technology company finances.
* **Review flag**: low-confidence predictions are flagged for human review,
  which handles articles from categories the model was never trained on.
* **Explanations**: the terms that contributed most to a decision and the most
  similar training articles.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import logger


def expected_calibration_error(probabilities: np.ndarray, y_true, classes, n_bins: int = 10) -> float:
    """Expected Calibration Error: gap between confidence and accuracy (lower is better)."""
    probabilities = np.asarray(probabilities)
    confidences = probabilities.max(axis=1)
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    correct = predictions == np.asarray(y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


class NewsClassifier:
    """Ensemble news classifier with confidence scoring and explanations."""

    MODEL_NAMES = ("svm", "logreg", "nb")

    def __init__(self, max_features: int = 10000, ngram_range=(1, 2), confidence_threshold: float = 0.60,
                 secondary_threshold: float = 0.25, random_state: int = 42,
                 preprocessor: Optional[TextPreprocessor] = None):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.confidence_threshold = confidence_threshold
        self.secondary_threshold = secondary_threshold
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range),
                                          sublinear_tf=True, min_df=2, max_df=0.8)
        # Configuration chosen by 5-fold cross-validation on BBC (see notebook 02): the calibrated
        # SVM gets double weight; Platt (sigmoid) calibration gives usable probabilities.
        ensemble = VotingClassifier(
            estimators=[
                ("svm", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=random_state), cv=5, method="sigmoid")),
                ("logreg", LogisticRegression(C=20, max_iter=2000, random_state=random_state)),
                ("nb", ComplementNB(alpha=0.1)),
            ],
            voting="soft",
            weights=[2, 1, 1],
        )
        self.pipeline = Pipeline([("tfidf", self.vectorizer), ("clf", ensemble)])
        self.classes_: Optional[np.ndarray] = None
        self._train_matrix = None
        self._train_texts: List[str] = []
        self._train_labels: Optional[np.ndarray] = None
        self.training_time_: Optional[float] = None

    # -------------------------------------------------------------- training
    def _prep(self, texts) -> List[str]:
        """Preprocess raw texts with the shared TextPreprocessor."""
        return self.preprocessor.preprocess_batch([str(t) for t in texts])

    def train(self, texts, labels) -> "NewsClassifier":
        """Fit the TF-IDF + ensemble pipeline."""
        start = time.time()
        processed = self._prep(texts)
        self.pipeline.fit(processed, labels)
        self.classes_ = self.pipeline.classes_
        self._train_matrix = self.pipeline.named_steps["tfidf"].transform(processed)
        self._train_texts = [str(t) for t in texts]
        self._train_labels = np.asarray(labels)
        self.training_time_ = round(time.time() - start, 2)
        logger.info("Classifier trained on %d articles in %.1fs", len(processed), self.training_time_)
        return self

    def cross_validate(self, texts, labels, folds: int = 5) -> Dict[str, float]:
        """Stratified k-fold accuracy of the full pipeline (vectorizer refit per fold)."""
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(self.pipeline, self._prep(texts), labels, cv=cv, scoring="accuracy")
        return {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4),
                "folds": [round(float(s), 4) for s in scores]}

    # ------------------------------------------------------------ prediction
    def predict_proba(self, texts) -> np.ndarray:
        """Class probabilities for each text (columns follow ``classes_``)."""
        return self.pipeline.predict_proba(self._prep(texts))

    def predict(self, texts) -> np.ndarray:
        """Predicted labels, always consistent with ``predict_proba``."""
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]

    def predict_with_confidence(self, article_text: str) -> dict:
        """Primary category, confidence, alternatives, multi-label set and review flag."""
        if self.classes_ is None:
            raise RuntimeError("Classifier has not been trained")
        probs = self.predict_proba([article_text])[0]
        order = probs.argsort()[::-1]
        primary, confidence = self.classes_[order[0]], float(probs[order[0]])
        labels = [str(primary)]
        for idx in order[1:]:
            if probs[idx] >= self.secondary_threshold and probs[idx] >= 0.5 * confidence:
                labels.append(str(self.classes_[idx]))
        return {
            "category": str(primary),
            "confidence": round(confidence, 4),
            "alternatives": [{"category": str(self.classes_[i]), "probability": round(float(probs[i]), 4)}
                             for i in order[1:]],
            "labels": labels,
            "is_multi_topic": len(labels) > 1,
            "needs_review": confidence < self.confidence_threshold,
        }

    # ------------------------------------------------------------ explanation
    def explain_prediction(self, article_text: str, top_n: int = 8, similar_k: int = 3) -> dict:
        """Explain a prediction with contributing terms and similar training articles.

        Term contributions come from the logistic regression member of the
        ensemble: TF-IDF value x class coefficient for every term in the article.
        """
        result = self.predict_with_confidence(article_text)
        tfidf = self.pipeline.named_steps["tfidf"]
        vec = tfidf.transform(self._prep([article_text]))
        logreg = self.pipeline.named_steps["clf"].named_estimators_["logreg"]
        # members are trained on label-encoded targets, in the same order as self.classes_
        class_idx = list(self.classes_).index(result["category"])
        contrib = vec.multiply(logreg.coef_[class_idx]).toarray().ravel()
        names = tfidf.get_feature_names_out()
        top = contrib.argsort()[::-1][:top_n]
        key_terms = [(names[i], round(float(contrib[i]), 4)) for i in top if contrib[i] > 0]

        sims = cosine_similarity(vec, self._train_matrix).ravel()
        nearest = sims.argsort()[::-1][:similar_k]
        similar = [{"category": str(self._train_labels[i]), "similarity": round(float(sims[i]), 3),
                    "preview": self._train_texts[i][:140]} for i in nearest]
        result.update({"key_terms": key_terms, "similar_articles": similar})
        return result

    # ------------------------------------------------------------ evaluation
    def evaluate(self, texts, labels) -> dict:
        """Accuracy, macro F1, per-class report, confusion matrix and calibration."""
        labels = np.asarray(labels)
        probs = self.predict_proba(texts)
        preds = self.classes_[probs.argmax(axis=1)]
        member_scores = {}
        processed = self._prep(texts)
        X = self.pipeline.named_steps["tfidf"].transform(processed)
        for name, est in self.pipeline.named_steps["clf"].named_estimators_.items():
            member_pred = est.predict(X)
            if np.issubdtype(np.asarray(member_pred).dtype, np.integer):
                member_pred = self.classes_[member_pred]  # VotingClassifier label-encodes targets
            member_scores[name] = round(float(accuracy_score(labels, member_pred)), 4)
        return {
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
            "member_accuracy": member_scores,
            "report": classification_report(labels, preds, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels, preds, labels=self.classes_).tolist(),
            "labels": [str(c) for c in self.classes_],
            "ece": round(expected_calibration_error(probs, labels, self.classes_), 4),
            "review_rate": round(float((probs.max(axis=1) < self.confidence_threshold).mean()), 4),
            "accuracy_when_confident": round(float(
                (preds == labels)[probs.max(axis=1) >= self.confidence_threshold].mean()), 4),
        }

    # ---------------------------------------------------------- persistence
    def save(self, path) -> None:
        """Save the trained classifier with joblib."""
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "NewsClassifier":
        """Load a classifier saved with ``save``."""
        import joblib

        return joblib.load(path)
