"""
Report export: analysis results to JSON, Markdown and standalone HTML.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np


def _default(o):
    """Make numpy values JSON-serializable."""
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def export_json(data: dict, path: str | Path) -> Path:
    """Write a dictionary to a JSON file (creating folders as needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_default), encoding="utf-8")
    return path


def analysis_to_markdown(analysis: dict, title: str = "NewsBot 2.0 article analysis") -> str:
    """Readable Markdown report for one ``comprehensive_analysis`` result."""
    lines = [f"# {title}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    lang = analysis.get("language") or {}
    if lang:
        lines.append(f"**Language:** {lang.get('name', lang.get('language'))} "
                     f"(confidence {lang.get('confidence', 0):.0%})")
    cls = analysis.get("classification") or {}
    if cls:
        lines.append(f"**Category:** {cls['category']} ({cls['confidence']:.0%})"
                     + (" - review recommended" if cls.get("needs_review") else ""))
    sent = analysis.get("sentiment") or {}
    if sent:
        lines.append(f"**Sentiment:** {sent['label']} ({sent['polarity']:+.2f}), intensity {sent['intensity']:.2f}")
        if sent.get("emotions"):
            lines.append("**Emotions:** " + ", ".join(f"{k} {v:.0%}" for k, v in list(sent["emotions"].items())[:3]))
    summ = analysis.get("summary") or {}
    if summ:
        lines += ["", "## Summary", summ.get("summary", "")]
    if analysis.get("headlines"):
        lines += ["", "## Suggested headline", analysis["headlines"].get("informative", "")]
    ents = analysis.get("entities") or []
    if ents:
        lines += ["", "## Key entities"]
        seen = set()
        for e in ents:
            if e["canonical"] not in seen:
                seen.add(e["canonical"])
                lines.append(f"- {e['text']} ({e['label']})")
    topics = analysis.get("topics") or []
    if topics:
        lines += ["", "## Topics"] + [f"- {t['label']} ({t['weight']:.0%})" for t in topics]
    enh = analysis.get("enhancements") or {}
    if enh.get("related_articles"):
        lines += ["", "## Related coverage"] + [f"- {r.get('title') or r['preview'][:80]} ({r['score']:.2f})"
                                                for r in enh["related_articles"]]
    if enh.get("information_gaps"):
        lines += ["", "**Possible information gaps:** " + ", ".join(enh["information_gaps"])]
    return "\n".join(lines)


def markdown_to_html(markdown_text: str, title: str = "NewsBot 2.0 report") -> str:
    """Minimal Markdown to HTML conversion for headings, bold text and bullets."""
    body = []
    for line in markdown_text.splitlines():
        esc = html.escape(line)
        while "**" in esc:
            esc = esc.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
        if line.startswith("## "):
            body.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("- "):
            body.append(f"<li>{esc[2:]}</li>")
        elif line.strip():
            body.append(f"<p>{esc}</p>")
    style = ("body{font-family:Arial,sans-serif;max-width:820px;margin:40px auto;line-height:1.5;color:#222}"
             "h1{color:#2E5A88}h2{color:#2E5A88;border-bottom:1px solid #ddd}li{margin:3px 0}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>" \
           f"<style>{style}</style></head><body>{''.join(body)}</body></html>"


def export_report(analysis: dict, path: str | Path, fmt: str = "md") -> Path:
    """Save one article analysis as a Markdown or HTML report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    md = analysis_to_markdown(analysis)
    path.write_text(markdown_to_html(md) if fmt == "html" else md, encoding="utf-8")
    return path


def insights_to_markdown(insights: List[str], title: str = "NewsBot 2.0 insights report",
                         extra_sections: Optional[dict] = None) -> str:
    """Markdown report from a list of insights and optional extra sections."""
    lines = [f"# {title}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", "", "## Key findings"]
    lines += [f"- {i}" for i in insights]
    for heading, content in (extra_sections or {}).items():
        lines += ["", f"## {heading}", str(content)]
    return "\n".join(lines)
