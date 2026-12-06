"""
Advanced sentiment analysis with temporal tracking (Modules 6/7).

Midterm finding addressed here: VADER's document-level compound score
saturates on long articles (63-76% of BBC articles scored beyond +/-0.9).
NewsBot 2.0 therefore scores each **sentence** and aggregates, producing a
polarity, an intensity measure and the share of strongly emotional sentences.

Additional dimensions:
* Emotions (joy, anger, fear, sadness, surprise, disgust) from a pre-trained
  transformer when available, otherwise from a small emotion lexicon.
* Aspect-based sentiment: the sentiment of the sentences that mention a given
  entity, rather than of the whole article.
* Temporal tracking: sentiment by month/quarter/year, per category, with
  z-score anomaly detection for unusual shifts.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import load_hf_pipeline, load_vader, logger

# Small fallback polarity lexicon (used only when NLTK's VADER is unavailable)
_FALLBACK_LEXICON = {
    **{w: 2.0 for w in ["good", "great", "excellent", "win", "wins", "won", "success", "successful", "best",
                        "improve", "improved", "growth", "gain", "gains", "record", "strong", "positive",
                        "happy", "celebrate", "award", "praised", "boost", "benefit", "hope", "love", "safe",
                        "recovery", "agree", "support", "welcome", "victory", "profit", "breakthrough"]},
    **{w: -2.0 for w in ["bad", "poor", "worst", "loss", "losses", "lose", "lost", "fail", "failed", "failure",
                         "crisis", "attack", "war", "death", "dead", "killed", "fear", "threat", "risk", "cut",
                         "cuts", "decline", "fell", "fall", "weak", "negative", "angry", "criticism", "criticised",
                         "criticized", "scandal", "fraud", "concern", "concerns", "warn", "warning", "problem",
                         "illness", "disease", "violence", "debt", "collapse", "ban", "protest", "strike"]},
}
_NEGATORS = {"not", "no", "never", "n't", "without", "hardly"}

_EMOTION_LEXICON = {
    "joy": {"happy", "joy", "celebrate", "win", "won", "success", "love", "delighted", "thrilled", "award",
            "best", "proud", "excited", "victory", "smile"},
    "anger": {"angry", "anger", "furious", "outrage", "attack", "protest", "blame", "condemn", "fight",
              "hostile", "accuse", "row", "clash", "fury"},
    "fear": {"fear", "threat", "risk", "danger", "warn", "warning", "terror", "panic", "worry", "worried",
             "alarm", "crisis", "uncertainty", "afraid"},
    "sadness": {"sad", "death", "died", "loss", "grief", "mourn", "tragic", "tragedy", "victim", "suffer",
                "decline", "lonely", "pain", "funeral"},
    "surprise": {"surprise", "surprising", "unexpected", "shock", "shocked", "sudden", "astonishing",
                 "stunning", "remarkable"},
    "disgust": {"scandal", "fraud", "corrupt", "corruption", "abuse", "disgust", "shameful", "sleaze"},
}


class SentimentAnalyzer:
    """Sentence-level sentiment, emotions, aspects and trends."""

    def __init__(self, strong_threshold: float = 0.5, use_transformers: bool = True,
                 emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"):
        self.strong_threshold = strong_threshold
        self.preprocessor = TextPreprocessor(use_lemmatizer=False)
        self.vader = load_vader()
        self.backend = "VADER (sentence-level)" if self.vader else "fallback lexicon (sentence-level)"
        self._emotion_pipe = load_hf_pipeline("text-classification", emotion_model) if use_transformers else None
        self.emotion_backend = "transformer" if self._emotion_pipe else "lexicon"
        logger.info("SentimentAnalyzer backend: %s; emotions: %s", self.backend, self.emotion_backend)

    # ---------------------------------------------------------- polarity
    def score_sentence(self, sentence: str) -> float:
        """Compound polarity of one sentence in [-1, 1]."""
        if self.vader is not None:
            return float(self.vader.polarity_scores(sentence)["compound"])
        tokens = re.findall(r"[a-z']+", sentence.lower())
        score = 0.0
        for i, tok in enumerate(tokens):
            value = _FALLBACK_LEXICON.get(tok, 0.0)
            if value and any(t in _NEGATORS for t in tokens[max(0, i - 3):i]):
                value = -value
            score += value
        return float(np.tanh(score / 4))

    def analyze_sentiment(self, article_text: str, top_k: int = 3, include_emotions: bool = True) -> dict:
        """Article-level sentiment built from sentence scores."""
        sentences = self.preprocessor.split_sentences(article_text) or [str(article_text)]
        scores = np.array([self.score_sentence(s) for s in sentences])
        polarity = float(scores.mean())
        label = "positive" if polarity >= 0.05 else "negative" if polarity <= -0.05 else "neutral"
        strong = np.abs(scores) >= self.strong_threshold
        # confidence: agreement of sentences with the overall label, scaled by strength
        if label == "neutral":
            agreement = float((np.abs(scores) < 0.05).mean())
        else:
            agreement = float((np.sign(scores) == np.sign(polarity)).mean())
        order = scores.argsort()
        return {
            "label": label,
            "polarity": round(polarity, 4),
            "confidence": round(min(1.0, 0.5 * agreement + 0.5 * min(1.0, abs(polarity) * 2)), 4),
            "intensity": round(float(np.abs(scores).mean()), 4),
            "strong_sentence_share": round(float(strong.mean()), 4),
            "positive_sentence_share": round(float((scores >= 0.05).mean()), 4),
            "negative_sentence_share": round(float((scores <= -0.05).mean()), 4),
            "n_sentences": len(sentences),
            "most_positive": [sentences[i] for i in order[::-1][:top_k] if scores[i] > 0],
            "most_negative": [sentences[i] for i in order[:top_k] if scores[i] < 0],
            "emotions": self.detect_emotions(article_text) if include_emotions else {},
            "backend": self.backend,
        }

    # ---------------------------------------------------------- emotions
    def detect_emotions(self, text: str) -> Dict[str, float]:
        """Distribution over basic emotions (sums to 1 when any emotion is found)."""
        if self._emotion_pipe is not None:
            try:
                sentences = self.preprocessor.split_sentences(text)[:20] or [text[:512]]
                totals: Dict[str, float] = {}
                for out in self._emotion_pipe(sentences, truncation=True, top_k=None):
                    for item in out:
                        totals[item["label"]] = totals.get(item["label"], 0.0) + item["score"]
                totals.pop("neutral", None)
                s = sum(totals.values()) or 1.0
                return {k: round(v / s, 4) for k, v in sorted(totals.items(), key=lambda kv: -kv[1])}
            except Exception as exc:  # pragma: no cover - depends on model download
                logger.warning("Emotion model failed (%s); using lexicon", exc)
        tokens = re.findall(r"[a-z]+", str(text).lower())
        counts = {emo: sum(t in words for t in tokens) for emo, words in _EMOTION_LEXICON.items()}
        total = sum(counts.values())
        if total == 0:
            return {}
        return {k: round(v / total, 4) for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v}

    # ---------------------------------------------------------- aspects
    def aspect_sentiment(self, article_text: str, aspects: Iterable[str]) -> Dict[str, dict]:
        """Sentiment toward each aspect/entity: mean score of sentences that mention it."""
        sentences = self.preprocessor.split_sentences(article_text)
        result = {}
        for aspect in aspects:
            pattern = re.compile(r"\b" + re.escape(str(aspect).lower()) + r"\b")
            hits = [s for s in sentences if pattern.search(s.lower())]
            if hits:
                scores = [self.score_sentence(s) for s in hits]
                mean = float(np.mean(scores))
                result[str(aspect)] = {
                    "polarity": round(mean, 4),
                    "label": "positive" if mean >= 0.05 else "negative" if mean <= -0.05 else "neutral",
                    "mentions": len(hits),
                }
        return result

    # ---------------------------------------------------------- batch + time
    def analyze_corpus(self, texts: List[str]) -> pd.DataFrame:
        """Sentence-level sentiment summary for many texts."""
        rows = []
        for text in texts:
            r = self.analyze_sentiment(text, include_emotions=False)  # emotions are too slow for whole corpora
            rows.append({k: r[k] for k in ("label", "polarity", "intensity", "strong_sentence_share",
                                           "positive_sentence_share", "negative_sentence_share")})
        return pd.DataFrame(rows)

    @staticmethod
    def track_sentiment_over_time(df: pd.DataFrame, date_col: str = "date", value_col: str = "polarity",
                                  freq: str = "QS", group_col: Optional[str] = None) -> pd.DataFrame:
        """Average sentiment per period (optionally per category).

        ``freq`` follows pandas offsets: "MS" monthly, "QS" quarterly, "YS" yearly.
        """
        data = df.dropna(subset=[date_col]).copy()
        data[date_col] = pd.to_datetime(data[date_col])
        grouper = [pd.Grouper(key=date_col, freq=freq)]
        if group_col:
            grouper.append(group_col)
        out = (data.groupby(grouper)[value_col]
               .agg(["mean", "count", "std"])
               .rename(columns={"mean": "avg_sentiment", "count": "n_articles", "std": "std_sentiment"})
               .reset_index())
        return out[out["n_articles"] > 0]

    @staticmethod
    def detect_sentiment_anomalies(timeline: pd.DataFrame, value_col: str = "avg_sentiment",
                                   z_threshold: float = 2.0, window: int = 6) -> pd.DataFrame:
        """Flag periods whose sentiment deviates strongly from the recent trend.

        A rolling mean/std over the previous ``window`` periods is used, so an
        anomaly means "unusual compared with recent coverage".
        """
        t = timeline.copy().reset_index(drop=True)
        rolling = t[value_col].shift(1).rolling(window, min_periods=min(3, window))
        t["rolling_mean"] = rolling.mean()
        t["rolling_std"] = rolling.std()
        t["z_score"] = (t[value_col] - t["rolling_mean"]) / t["rolling_std"].replace(0, np.nan)
        t["is_anomaly"] = t["z_score"].abs() >= z_threshold
        return t
