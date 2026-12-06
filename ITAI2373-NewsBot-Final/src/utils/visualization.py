"""
Plotting helpers used by the notebooks (matplotlib/seaborn, plus optional plotly).

Every function returns the figure and can save it to ``path`` for reports.
"""

from __future__ import annotations

from typing import List, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PALETTE = ["#2E5A88", "#E07B39", "#3B9C6E", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
           "#CCB974", "#64B5CD"]


def _save(fig, path: Optional[str]):
    """Save the figure when a path is given and return it."""
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion_matrix(matrix, labels: List[str], title: str = "Confusion matrix", path=None):
    """Heatmap of a confusion matrix."""
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(np.asarray(matrix), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_reliability(probabilities, y_true, classes, n_bins: int = 10, path=None):
    """Reliability diagram: predicted confidence vs observed accuracy."""
    probabilities = np.asarray(probabilities)
    conf = probabilities.max(axis=1)
    correct = np.asarray(classes)[probabilities.argmax(axis=1)] == np.asarray(y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            centers.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(centers, accs, "o-", color=PALETTE[0], label="NewsBot ensemble")
    for x, y, n in zip(centers, accs, counts):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Confidence calibration")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_topic_trends(trends: pd.DataFrame, top_n: int = 6, title: str = "Topic share over time", path=None):
    """Line chart of the most prevalent topics' shares over time."""
    cols = trends.mean().sort_values(ascending=False).index[:top_n]
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, col in enumerate(cols):
        ax.plot(trends.index, trends[col], marker="o", label=col, color=PALETTE[i % len(PALETTE)])
    ax.set_ylabel("Average topic share")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_sentiment_timeline(timeline: pd.DataFrame, date_col: str = "date", value_col: str = "avg_sentiment",
                            group_col: Optional[str] = None, anomalies: Optional[pd.DataFrame] = None,
                            title: str = "Sentiment over time", path=None):
    """Sentiment over time, optionally per group, with anomalies highlighted."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    if group_col:
        for i, (g, sub) in enumerate(timeline.groupby(group_col)):
            ax.plot(sub[date_col], sub[value_col], label=g, color=PALETTE[i % len(PALETTE)])
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    else:
        ax.plot(timeline[date_col], timeline[value_col], color=PALETTE[0], marker="o")
    if anomalies is not None and "is_anomaly" in anomalies:
        a = anomalies[anomalies["is_anomaly"]]
        ax.scatter(a[date_col], a[value_col], color=PALETTE[3], s=80, zorder=5, label="Anomaly")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("Average sentence-level sentiment")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_knowledge_graph(graph: nx.Graph, top_n: int = 35, title: str = "Entity knowledge graph", path=None):
    """Network plot of the most connected entities, colored by entity type."""
    nodes = sorted(graph.degree(weight="weight"), key=lambda kv: -kv[1])[:top_n]
    sub = graph.subgraph([n for n, _ in nodes])
    type_colors = {"PERSON": PALETTE[0], "ORG": PALETTE[1], "GPE": PALETTE[2], "LOC": PALETTE[2],
                   "NORP": PALETTE[4], "EVENT": PALETTE[3], "PRODUCT": PALETTE[5]}
    fig, ax = plt.subplots(figsize=(12, 9))
    pos = nx.spring_layout(sub, k=0.9, seed=42, weight="weight")
    sizes = [60 + 12 * sub.nodes[n].get("mentions", 1) for n in sub.nodes]
    colors = [type_colors.get(sub.nodes[n].get("type"), PALETTE[7]) for n in sub.nodes]
    widths = [0.3 + 0.15 * sub[u][v]["weight"] for u, v in sub.edges]
    nx.draw_networkx_edges(sub, pos, width=widths, alpha=0.35, ax=ax)
    nx.draw_networkx_nodes(sub, pos, node_size=sizes, node_color=colors, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(sub, pos, font_size=8, ax=ax)
    for t, c in type_colors.items():
        ax.scatter([], [], color=c, label=t)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_bar(series: pd.Series, title: str, xlabel: str = "", ylabel: str = "", color=PALETTE[0], path=None,
             horizontal: bool = False):
    """Simple bar chart of a pandas Series."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    (series.plot.barh if horizontal else series.plot.bar)(ax=ax, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if not horizontal:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return _save(fig, path)


def plot_architecture(path=None):
    """Diagram of the NewsBot 2.0 architecture (used in the documentation)."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        """Draw a labeled box on the architecture diagram."""
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333333", linewidth=1.2, alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, wrap=True)

    box(0.02, 0.42, 0.14, 0.16, "Input\narticles / queries\n(any language)", "#E8EEF5")
    box(0.21, 0.42, 0.15, 0.16, "Data processing\npreprocess, validate,\nfeatures", "#D6E4F0")
    modules = [
        (0.42, 0.74, "A. Content Analysis\nclassifier, topics,\nsentiment, entities", "#CFE8D6"),
        (0.42, 0.52, "B. Language Models\nsummaries, semantic\nsearch, enhancement", "#F7DCC6"),
        (0.42, 0.30, "C. Multilingual\ndetect, translate,\ncross-lingual", "#E3DAF0"),
        (0.42, 0.08, "D. Conversation\nintents, slots,\ncontext, responses", "#F6D3D3"),
    ]
    for x, y, t, c in modules:
        box(x, y, 0.2, 0.17, t, c)
        ax.annotate("", xy=(x, y + 0.085), xytext=(0.36, 0.5), arrowprops=dict(arrowstyle="->", color="#555555"))
    box(0.69, 0.42, 0.13, 0.16, "NewsBot2System\norchestrator", "#FFF2B3")
    box(0.86, 0.42, 0.12, 0.16, "Outputs\nreports, insights,\nanswers", "#E8EEF5")
    for x, y, _, _ in modules:
        ax.annotate("", xy=(0.69, 0.5), xytext=(x + 0.2, y + 0.085), arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.annotate("", xy=(0.21, 0.5), xytext=(0.16, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.86, 0.5), xytext=(0.82, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_title("NewsBot 2.0 system architecture", fontsize=13)
    return _save(fig, path)


def interactive_topic_map(topic_model, title: str = "Intertopic map (hover for top words)"):
    """Interactive plotly map of topics: position from PCA of topic-word weights,
    bubble size from topic prevalence. Returns None if plotly is unavailable."""
    try:
        import plotly.express as px
    except ImportError:
        return None
    from sklearn.decomposition import PCA

    comps = topic_model.model.components_
    comps = comps / comps.sum(axis=1, keepdims=True)
    coords = PCA(n_components=2, random_state=0).fit_transform(comps)
    prevalence = topic_model.doc_topic_.mean(axis=0)
    labels = topic_model.topic_labels(3)
    df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "prevalence": prevalence,
                       "topic": [f"Topic {k}: {labels[k]}" for k in range(len(labels))],
                       "top_words": [", ".join(topic_model.get_topic_words(k, 10)) for k in range(len(labels))]})
    fig = px.scatter(df, x="x", y="y", size="prevalence", text="topic", hover_data={"top_words": True,
                     "prevalence": ":.1%", "x": False, "y": False}, title=title, size_max=60)
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, height=600)
    return fig


def interactive_topic_trends(trends: pd.DataFrame, title: str = "Topic share by year (click legend to filter)"):
    """Interactive plotly line chart of topic shares over time."""
    try:
        import plotly.express as px
    except ImportError:
        return None
    long = trends.reset_index().melt(id_vars=trends.index.name or "date", var_name="topic", value_name="share")
    xcol = trends.index.name or "date"
    fig = px.line(long, x=xcol, y="share", color="topic", markers=True, title=title)
    fig.update_layout(height=520, yaxis_tickformat=".0%")
    return fig
