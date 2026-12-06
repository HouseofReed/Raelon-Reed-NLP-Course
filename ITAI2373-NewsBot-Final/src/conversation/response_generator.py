"""
Natural-language response generation (Module 12).

Template-based generation keeps answers factual: every number in a response
comes directly from the analysis results, so the assistant cannot invent
facts. Templates vary by intent and by whether results were found, and every
answer ends with a suggested next question to keep the conversation useful.
"""

from __future__ import annotations

from typing import List

HELP_TEXT = (
    "I can help you explore the news collection. Try:\n"
    "- \"Show me positive technology news from 2016\"\n"
    "- \"Summarize politics coverage last year\"\n"
    "- \"What is the sentiment of health news?\"\n"
    "- \"How has climate coverage changed over time?\"\n"
    "- \"Compare Microsoft and Apple coverage\"\n"
    "- \"How is Tony Blair connected to Gordon Brown?\"\n"
    "- \"What are the main topics?\"\n"
    "- \"Classify this: <paste an article>\"\n"
    "You can ask follow-ups such as \"what about 2018?\" or \"only the negative ones\"."
)


def _describe_filters(slots: dict) -> str:
    """Human-readable description of the active filters."""
    parts = []
    if slots.get("sentiment"):
        parts.append(slots["sentiment"])
    if slots.get("category"):
        parts.append(slots["category"])
    text = " ".join(parts)
    if slots.get("time"):
        text += f" ({slots['time']['label']})"
    return text.strip()


class ResponseGenerator:
    """Format NewsBot results as conversational answers."""

    def generate_response(self, results, intent: str, slots: dict) -> str:
        """Answer text for the given intent, or a helpful error message."""
        if isinstance(results, dict) and results.get("error"):
            return ("Sorry, I ran into a problem answering that (" + results["error"] + "). "
                    "Could you rephrase or try a simpler question?")
        handler = getattr(self, f"_{intent}", None)
        if handler is None:
            return ("I'm not sure what you're asking. " + HELP_TEXT)
        return handler(results, slots)

    # --------------------------------------------------------------- intents
    def _help(self, results, slots):
        return HELP_TEXT

    def _unknown(self, results, slots):
        return "I didn't quite understand that. " + HELP_TEXT

    def _search(self, results, slots):
        hits: List[dict] = results.get("results", []) if isinstance(results, dict) else []
        desc = _describe_filters(slots)
        if not hits:
            return (f"I couldn't find {desc + ' ' if desc else ''}articles matching that. "
                    "Try a broader topic or a different time period.")
        lines = [f"Here are the top {len(hits)} {desc + ' ' if desc else ''}articles I found:"]
        for i, h in enumerate(hits, 1):
            meta = ", ".join(str(x) for x in (h.get("category"), h.get("date")) if x)
            title = h.get("title") or h.get("preview", "")[:90]
            lines.append(f"{i}. {title} [{meta}] (relevance {h['score']:.2f})")
        lines.append("Want a summary of these, or their overall sentiment?")
        return "\n".join(lines)

    def _summarize(self, results, slots):
        if not results.get("summary"):
            return "There weren't enough matching articles to summarize. Try a broader request."
        return (f"Summary of {results.get('n_articles', 0)} {_describe_filters(slots)} articles:\n"
                f"{results['summary']}\n\nWould you like to see the individual articles?")

    def _sentiment(self, results, slots):
        if not results.get("n_articles"):
            return "I couldn't find matching articles to measure sentiment."
        dist = results.get("distribution", {})
        dist_text = ", ".join(f"{k} {v:.0%}" for k, v in dist.items())
        return (f"Across {results['n_articles']} matching articles, the average tone is "
                f"{results['label']} (score {results['avg_polarity']:+.2f}). Breakdown: {dist_text}. "
                + (f"Most common emotion: {results['top_emotion']}. " if results.get("top_emotion") else "")
                + "Ask \"how has this changed over time?\" to see the trend.")

    def _trends(self, results, slots):
        if not results.get("periods"):
            return "There isn't enough dated data to show a trend for that request."
        first, last = results["periods"][0], results["periods"][-1]
        text = (f"Coverage trend ({results.get('n_articles', 0)} articles): {first['period']} had "
                f"{first['count']} articles (sentiment {first['sentiment']:+.2f}); {last['period']} had "
                f"{last['count']} (sentiment {last['sentiment']:+.2f}).")
        if results.get("peak"):
            text += f" Coverage peaked in {results['peak']}."
        if results.get("anomalies"):
            text += " Unusual sentiment shifts: " + ", ".join(results["anomalies"]) + "."
        if results.get("emerging"):
            text += " Emerging topics: " + "; ".join(results["emerging"]) + "."
        return text

    def _compare(self, results, slots):
        items = results.get("comparison", [])
        if len(items) < 2:
            return "Please name two things to compare, for example \"compare Microsoft and Apple coverage\"."
        a, b = items[0], items[1]
        more_pos = a if a["avg_polarity"] > b["avg_polarity"] else b
        return (f"{a['target'].title()}: {a['n_articles']} articles, average sentiment {a['avg_polarity']:+.2f}, "
                f"mostly {a.get('top_category', 'mixed')}.\n"
                f"{b['target'].title()}: {b['n_articles']} articles, average sentiment {b['avg_polarity']:+.2f}, "
                f"mostly {b.get('top_category', 'mixed')}.\n"
                f"Coverage of {more_pos['target'].title()} is more positive."
                + (f" They appear together in {results['shared_articles']} articles." if results.get("shared_articles") else ""))

    def _entity_info(self, results, slots):
        if results.get("connection"):
            c = results["connection"]
            if not c.get("connected"):
                return f"I couldn't connect those entities ({c.get('reason', 'no link found')})."
            if c.get("direct"):
                rel = ", ".join(c.get("relations", {}).keys()) or "appear together"
                return (f"They are directly connected: they appear together in {c['shared_articles']} articles "
                        f"(relations: {rel}).")
            path = " -> ".join(c["paths"][0])
            return f"They are connected through {c['degrees_of_separation'] - 1} intermediary: {path}."
        info = results.get("background")
        if not info:
            return "I don't have information about that entity in this collection."
        cats = ", ".join(f"{k} ({v})" for k, v in info.get("categories", {}).items())
        neighbors = ", ".join(results.get("neighbors", [])[:5])
        return (f"{info['entity'].title()} appears in {info['articles']} articles, mainly {cats}."
                + (f" Average coverage sentiment: {info['avg_coverage_sentiment']:+.2f}." if "avg_coverage_sentiment" in info else "")
                + (f" Most connected to: {neighbors}." if neighbors else ""))

    def _topics(self, results, slots):
        topics = results.get("topics", [])
        if not topics:
            return "No topics are available yet."
        lines = [f"The main topics{(' in ' + _describe_filters(slots)) if _describe_filters(slots) else ''} are:"]
        for t in topics[:8]:
            lines.append(f"- {t['label']} ({t['share']:.0%} of coverage)")
        return "\n".join(lines)

    def _translate(self, results, slots):
        if not results.get("success"):
            return "Translation isn't available right now (" + results.get("error", "model not loaded") + ")."
        return f"Translation ({results['source']} -> {results['target']}):\n{results['translation']}"

    def _classify(self, results, slots):
        alt = results.get("alternatives", [{}])[0]
        msg = (f"This looks like a {results['category']} article ({results['confidence']:.0%} confidence).")
        if results.get("is_multi_topic"):
            msg += " It also has strong " + ", ".join(results["labels"][1:]) + " content."
        if results.get("needs_review"):
            msg += f" Confidence is low (next best: {alt.get('category')}), so a human should review it."
        if results.get("key_terms"):
            msg += " Key terms: " + ", ".join(t for t, _ in results["key_terms"][:5]) + "."
        return msg
