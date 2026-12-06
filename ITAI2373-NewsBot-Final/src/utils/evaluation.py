"""
Evaluation utilities shared by notebooks, tests and the evaluator.

Includes timing helpers, classification metrics tables, summary metrics
(ROUGE) and translation metrics (chrF), plus ``NewsBot2Evaluator`` which
collects component metrics into one report.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from contextlib import contextmanager
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from ..language_models.summarizer import rouge_scores
from ..multilingual.translator import chrf_score


@contextmanager
def timer(results: Dict, key: str):
    """Context manager that stores elapsed seconds in ``results[key]``."""
    start = time.perf_counter()
    yield
    results[key] = round(time.perf_counter() - start, 3)


def measure_performance(func: Callable, inputs: List, label: str = "") -> dict:
    """Run ``func`` over ``inputs``; report throughput and peak memory."""
    tracemalloc.start()
    start = time.perf_counter()
    errors = 0
    for item in inputs:
        try:
            func(item)
        except Exception:
            errors += 1
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"label": label, "n_inputs": len(inputs), "total_seconds": round(elapsed, 3),
            "avg_ms_per_item": round(1000 * elapsed / max(len(inputs), 1), 2),
            "items_per_second": round(len(inputs) / elapsed, 2) if elapsed else None,
            "peak_memory_mb": round(peak / 1e6, 2), "errors": errors}


def classification_table(report: dict) -> pd.DataFrame:
    """Turn an sklearn classification_report dict into a tidy table."""
    rows = {k: v for k, v in report.items() if isinstance(v, dict)}
    return pd.DataFrame(rows).T.round(3)


def evaluate_summaries(references: List[str], candidates: List[str]) -> dict:
    """Average ROUGE scores over many summaries."""
    scores = [rouge_scores(r, c) for r, c in zip(references, candidates)]
    return {k: round(float(np.mean([s[k] for s in scores])), 4) for k in ("rouge1", "rouge2", "rougeL")}


def evaluate_translations(references: List[str], hypotheses: List[str]) -> dict:
    """Average chrF of translations against references."""
    return {"chrf": round(float(np.mean([chrf_score(r, h) for r, h in zip(references, hypotheses)])), 2)}


class NewsBot2Evaluator:
    """Collect evaluation results for every component into one report."""

    def __init__(self):
        self.results: Dict[str, dict] = {}

    def add(self, component: str, metrics: dict) -> None:
        """Store the metrics of one component."""
        self.results[component] = metrics

    def generate_evaluation_report(self) -> pd.DataFrame:
        """Numeric metrics of all components as a tidy table."""
        rows = []
        for component, metrics in self.results.items():
            for name, value in metrics.items():
                if isinstance(value, (int, float, np.floating, np.integer)):
                    rows.append({"component": component, "metric": name, "value": round(float(value), 4)})
        return pd.DataFrame(rows)

    def save(self, path: str) -> None:
        """Write all stored results to a JSON file."""
        def convert(o):
            """Make numpy values JSON-serializable."""
            if isinstance(o, (np.integer, np.floating)):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            return str(o)

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.results, fh, indent=2, default=convert)
