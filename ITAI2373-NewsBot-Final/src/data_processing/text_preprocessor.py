"""
Text preprocessing for NewsBot 2.0 (enhanced from the midterm pipeline).

Midterm lessons applied here:
* Raw text is kept alongside cleaned text, because NER, POS tagging and
  sentiment need capitalization, punctuation and negations that cleaning removes.
* Reporting words such as "said" dominated term frequencies in the midterm, so
  they are added to the stop word list used for topic modeling and TF-IDF.
* Negations ("not", "no", "never") are kept, because removing them flips meaning.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from ..utils.optional import optional_import

NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "nobody", "neither", "cannot"}
REPORTING_WORDS = {
    "said", "says", "say", "told", "according", "also", "would", "could", "mr", "mrs", "ms",
    "year", "years", "new", "one", "two", "people", "time", "like", "just", "get", "got",
}
DEFAULT_STOP_WORDS = (set(ENGLISH_STOP_WORDS) | REPORTING_WORDS) - NEGATIONS

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"[@#]\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACE_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9\"'])")
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*")


class TextPreprocessor:
    """Clean, tokenize and normalize news text.

    Parameters
    ----------
    stop_words:
        Custom stop word set. Defaults to scikit-learn's English list plus
        news reporting words, without negations.
    use_lemmatizer:
        Use NLTK's WordNet lemmatizer when NLTK is installed; otherwise a light
        rule-based suffix stripper is used.
    min_token_length:
        Tokens shorter than this are dropped by ``preprocess``.
    """

    def __init__(self, stop_words: Iterable[str] | None = None, use_lemmatizer: bool = True,
                 min_token_length: int = 2):
        self.stop_words = set(stop_words) if stop_words is not None else set(DEFAULT_STOP_WORDS)
        self.min_token_length = min_token_length
        self._lemmatizer = None
        if use_lemmatizer:
            nltk = optional_import("nltk")
            if nltk is not None:
                try:
                    from nltk.stem import WordNetLemmatizer

                    lemmatizer = WordNetLemmatizer()
                    lemmatizer.lemmatize("tests")  # raises LookupError if WordNet is missing
                    self._lemmatizer = lemmatizer
                except Exception:
                    self._lemmatizer = None

    # ------------------------------------------------------------------ cleaning
    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Normalize unicode (curly quotes, accents in English text, odd spaces)."""
        text = unicodedata.normalize("NFKC", str(text))
        return text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')

    def clean_text(self, text: str) -> str:
        """Remove HTML, URLs, emails and handles; lowercase; keep letters only."""
        if text is None:
            return ""
        text = self.normalize_unicode(text)
        text = _HTML_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = _MENTION_RE.sub(" ", text)
        text = text.lower().replace("'s ", " ")
        text = _NON_ALPHA_RE.sub(" ", text)
        return _SPACE_RE.sub(" ", text).strip()

    def light_clean(self, text: str) -> str:
        """Minimal cleaning that keeps case and punctuation (for NER, POS, sentiment)."""
        if text is None:
            return ""
        text = self.normalize_unicode(text)
        text = _HTML_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        return _SPACE_RE.sub(" ", text).strip()

    # -------------------------------------------------------------- tokenization
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split text into word and number tokens."""
        return _TOKEN_RE.findall(str(text))

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """Split text into sentences using punctuation boundaries."""
        text = _SPACE_RE.sub(" ", str(text)).strip()
        if not text:
            return []
        return [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]

    def lemmatize(self, token: str) -> str:
        """Lemmatize one lowercase token (WordNet if available, else suffix rules)."""
        if self._lemmatizer is not None:
            return self._lemmatizer.lemmatize(token)
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
        return token

    # ---------------------------------------------------------------- pipeline
    def preprocess(self, text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
        """Full pipeline: clean -> tokenize -> stop words -> lemmatize -> join."""
        tokens = self.clean_text(text).split()
        out = []
        for token in tokens:
            if len(token) < self.min_token_length:
                continue
            if remove_stopwords and token in self.stop_words:
                continue
            out.append(self.lemmatize(token) if lemmatize else token)
        return " ".join(out)

    def preprocess_batch(self, texts: Iterable[str], **kwargs) -> List[str]:
        """Apply ``preprocess`` to many texts."""
        return [self.preprocess(t, **kwargs) for t in texts]

    def stats(self, raw_texts: List[str], processed_texts: List[str]) -> dict:
        """Before/after statistics (average length and vocabulary size)."""
        raw_tokens = [str(t).lower().split() for t in raw_texts]
        proc_tokens = [str(t).split() for t in processed_texts]
        avg_before = sum(map(len, raw_tokens)) / max(len(raw_tokens), 1)
        avg_after = sum(map(len, proc_tokens)) / max(len(proc_tokens), 1)
        vocab_before = len({w for toks in raw_tokens for w in toks})
        vocab_after = len({w for toks in proc_tokens for w in toks})
        return {
            "avg_words_before": round(avg_before, 1),
            "avg_words_after": round(avg_after, 1),
            "length_reduction_pct": round(100 * (1 - avg_after / avg_before), 1) if avg_before else 0.0,
            "vocab_before": vocab_before,
            "vocab_after": vocab_after,
            "vocab_reduction_pct": round(100 * (1 - vocab_after / vocab_before), 1) if vocab_before else 0.0,
        }
