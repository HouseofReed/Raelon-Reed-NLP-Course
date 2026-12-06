"""
Intelligent summarization (Modules 10/11).

* **Extractive** (always available): TextRank over TF-IDF sentence similarity,
  with a lead bias (news puts key facts first) and redundancy removal.
* **Abstractive** (Colab): DistilBART fine-tuned on CNN/DailyMail, used when
  ``transformers`` and the model are available.
* **Multi-document**: Maximal Marginal Relevance (MMR) selection of sentences
  across articles about a topic.
* **Headlines**: abstractive when available; otherwise a keyword-guided
  compression of the most central sentence.
* **Quality**: ROUGE-1/2/L against a reference, plus reference-free checks
  (compression ratio, keyword coverage, redundancy, novel-entity check for
  possible hallucinations).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Sequence

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.optional import load_hf_pipeline, logger

SUMMARY_LENGTHS = {"brief": 2, "balanced": 3, "detailed": 5}
ABSTRACTIVE_LENGTHS = {"brief": (20, 45), "balanced": (40, 90), "detailed": (80, 160)}


def _ngrams(tokens: List[str], n: int) -> Counter:
    """Count the n-grams in a token list."""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_scores(reference: str, candidate: str) -> dict:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 (implemented directly, no extra packages)."""
    ref = re.findall(r"\w+", reference.lower())
    cand = re.findall(r"\w+", candidate.lower())
    out = {}
    for n in (1, 2):
        r, c = _ngrams(ref, n), _ngrams(cand, n)
        overlap = sum((r & c).values())
        p = overlap / max(sum(c.values()), 1)
        rc = overlap / max(sum(r.values()), 1)
        out[f"rouge{n}"] = round(2 * p * rc / (p + rc), 4) if p + rc else 0.0
    # ROUGE-L via longest common subsequence
    if ref and cand:
        dp = [0] * (len(cand) + 1)
        for x in ref:
            prev = 0
            for j, y in enumerate(cand, 1):
                cur = dp[j]
                dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
                prev = cur
        lcs = dp[-1]
        p, rc = lcs / len(cand), lcs / len(ref)
        out["rougeL"] = round(2 * p * rc / (p + rc), 4) if p + rc else 0.0
    else:
        out["rougeL"] = 0.0
    return out


class IntelligentSummarizer:
    """Extractive and abstractive summaries with quality assessment."""

    def __init__(self, use_transformers: bool = True, model_name: str = "sshleifer/distilbart-cnn-12-6",
                 lead_bias: float = 0.15):
        self.preprocessor = TextPreprocessor()
        self.lead_bias = lead_bias
        self._abstractive = load_hf_pipeline("summarization", model_name) if use_transformers else None
        self.backend = f"abstractive ({model_name}) + extractive" if self._abstractive else "extractive (TextRank)"
        logger.info("Summarizer backend: %s", self.backend)

    # ------------------------------------------------------------- extractive
    def _rank_sentences(self, sentences: List[str]) -> np.ndarray:
        """TextRank centrality plus a lead bias for each sentence."""
        if len(sentences) == 1:
            return np.array([1.0])
        processed = [self.preprocessor.preprocess(s) or s.lower() for s in sentences]
        try:
            X = TfidfVectorizer().fit_transform(processed)
            sim = cosine_similarity(X)
        except ValueError:  # empty vocabulary
            sim = np.ones((len(sentences), len(sentences)))
        np.fill_diagonal(sim, 0)
        graph = nx.from_numpy_array(sim)
        pr = nx.pagerank(graph, max_iter=200) if graph.number_of_edges() else {i: 1.0 for i in range(len(sentences))}
        scores = np.array([pr[i] for i in range(len(sentences))])
        scores = scores / (scores.max() or 1)
        position = np.array([1.0 / (1 + i) for i in range(len(sentences))])
        return (1 - self.lead_bias) * scores + self.lead_bias * position

    def extractive_summary(self, text: str, n_sentences: int = 3, redundancy_threshold: float = 0.6) -> str:
        """Top-ranked, non-redundant sentences in their original order."""
        sentences = [s for s in self.preprocessor.split_sentences(text) if len(s.split()) >= 4]
        if len(sentences) <= n_sentences:
            return " ".join(sentences) if sentences else str(text)[:300]
        scores = self._rank_sentences(sentences)
        vec = TfidfVectorizer().fit(sentences)
        chosen: List[int] = []
        for i in scores.argsort()[::-1]:
            if len(chosen) == n_sentences:
                break
            if chosen:
                sim = cosine_similarity(vec.transform([sentences[i]]), vec.transform([sentences[j] for j in chosen])).max()
                if sim > redundancy_threshold:
                    continue
            chosen.append(int(i))
        return " ".join(sentences[i] for i in sorted(chosen))  # keep original order for readability

    # ------------------------------------------------------------- main API
    def summarize_article(self, article_text: str, summary_type: str = "balanced",
                          method: str = "auto") -> dict:
        """Summarize one article. ``method`` is 'auto', 'extractive' or 'abstractive'."""
        if summary_type not in SUMMARY_LENGTHS:
            raise ValueError(f"summary_type must be one of {list(SUMMARY_LENGTHS)}")
        text = str(article_text).strip()
        words = len(text.split())
        use_abstractive = self._abstractive is not None and method in ("auto", "abstractive") and words > 60
        if use_abstractive:
            lo, hi = ABSTRACTIVE_LENGTHS[summary_type]
            try:
                summary = self._abstractive(" ".join(text.split()[:700]), min_length=lo, max_length=hi,
                                            truncation=True)[0]["summary_text"].strip()
                used = "abstractive"
            except Exception as exc:  # pragma: no cover
                logger.warning("Abstractive summarization failed (%s); using extractive", exc)
                summary, used = self.extractive_summary(text, SUMMARY_LENGTHS[summary_type]), "extractive"
        else:
            summary, used = self.extractive_summary(text, SUMMARY_LENGTHS[summary_type]), "extractive"
        return {"summary": summary, "method": used, "summary_type": summary_type,
                "quality": self.assess_summary_quality(text, summary)}

    def summarize_multiple_articles(self, articles: Sequence[str], focus_topic: Optional[str] = None,
                                    n_sentences: int = 5, diversity: float = 0.7) -> str:
        """Multi-document summary using Maximal Marginal Relevance.

        Sentences are scored by relevance to the focus topic (or to the
        collection centroid) minus redundancy with already-selected sentences.
        """
        sentences = [s for a in articles for s in self.preprocessor.split_sentences(a) if len(s.split()) >= 6]
        if not sentences:
            return ""
        vec = TfidfVectorizer(stop_words="english").fit(sentences + ([focus_topic] if focus_topic else []))
        S = vec.transform(sentences)
        target = vec.transform([focus_topic]) if focus_topic else np.asarray(S.mean(axis=0))
        relevance = cosine_similarity(S, target).ravel()
        chosen: List[int] = []
        candidates = list(range(len(sentences)))
        while candidates and len(chosen) < n_sentences:
            if chosen:
                redundancy = cosine_similarity(S[candidates], S[chosen]).max(axis=1)
            else:
                redundancy = np.zeros(len(candidates))
            mmr = diversity * relevance[candidates] - (1 - diversity) * redundancy
            best = candidates[int(np.argmax(mmr))]
            chosen.append(best)
            candidates.remove(best)
        return " ".join(sentences[i] for i in chosen)

    def generate_headlines(self, article_text: str) -> dict:
        """Informative headline (abstractive if possible) and a keyword-style headline."""
        text = str(article_text).strip()
        headlines = {}
        if self._abstractive is not None and len(text.split()) > 40:
            try:
                headlines["informative"] = self._abstractive(" ".join(text.split()[:400]), min_length=6,
                                                             max_length=18, truncation=True)[0]["summary_text"].strip()
            except Exception:  # pragma: no cover
                pass
        if "informative" not in headlines:
            first = self.extractive_summary(text, 1)
            words = first.split()
            headlines["informative"] = " ".join(words[:14]).rstrip(",;:") + ("..." if len(words) > 14 else "")
        keywords = [w for w, _ in Counter(self.preprocessor.preprocess(text).split()).most_common(4)]
        headlines["keyword"] = " | ".join(w.title() for w in keywords)
        return headlines

    # ------------------------------------------------------------- quality
    def assess_summary_quality(self, original_text: str, summary: str, reference: Optional[str] = None) -> dict:
        """Reference-free quality checks (plus ROUGE when a reference is given)."""
        orig_words = len(str(original_text).split())
        summ_words = len(str(summary).split())
        orig_terms = Counter(self.preprocessor.preprocess(original_text).split())
        key_terms = [w for w, _ in orig_terms.most_common(10)]
        summ_terms = set(self.preprocessor.preprocess(summary).split())
        sents = self.preprocessor.split_sentences(summary)
        redundancy = 0.0
        if len(sents) > 1:
            try:
                sim = cosine_similarity(TfidfVectorizer().fit_transform(sents))
                np.fill_diagonal(sim, 0)
                redundancy = float(sim.max())
            except ValueError:
                pass
        # capitalized words in the summary that never occur in the source may be hallucinated
        source_lower = str(original_text).lower()
        novel = sorted({w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", str(summary)) if w.lower() not in source_lower})
        quality = {
            "compression_ratio": round(summ_words / max(orig_words, 1), 3),
            "keyword_coverage": round(sum(k in summ_terms for k in key_terms) / max(len(key_terms), 1), 3),
            "redundancy": round(redundancy, 3),
            "novel_capitalized_words": novel,
        }
        if reference:
            quality.update(rouge_scores(reference, summary))
        return quality
