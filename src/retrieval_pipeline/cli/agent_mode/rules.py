"""Routing and answer-shaping helpers for agent-mode queries."""

from __future__ import annotations

import html
import re

_DELIVERY_ONLY_MAX_CHARS = 320
_SEARCH_SUMMARY_FALLBACK_MAX_CHARS = 600


def sanitize_non_email_output(output: str) -> str:
    """Remove email-delivery artifacts from non-email answers."""
    cleaned = output
    cleaned = re.sub(r"(?im)^email delivery status:.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^delivery status:.*$", "", cleaned)
    cleaned = re.sub(r"^SUCCESS:\s*", "", cleaned).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned if cleaned else output


def is_email_request(question: str) -> bool:
    """Return ``True`` if the prompt explicitly requests email delivery."""
    lowered = question.lower()
    return "email" in lowered or "e-mail" in lowered


def is_explicit_web_search_request(question: str) -> bool:
    """Return ``True`` when prompt explicitly asks to search the web."""
    lowered = question.lower()
    return "search the web" in lowered


def asks_for_top_three(question: str) -> bool:
    """Return ``True`` when prompt asks for top-3 style results."""
    lowered = question.lower()
    return "top 3" in lowered or "top three" in lowered


def contains_email_address(text: str) -> bool:
    """Return ``True`` when *text* contains at least one email address."""
    return re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text) is not None


def is_explicit_email_delivery_request(question: str) -> bool:
    """Return ``True`` only when prompt asks to email and includes recipient address."""
    return is_email_request(question) and contains_email_address(question)


def is_local_dataset_question(question: str) -> bool:
    """Heuristically detect questions that should use local retrieval, not web search."""
    lowered = question.lower()
    triggers = (
        "local dataset",
        "documents provided",
        "our dataset",
        "in the documents",
    )
    return any(trigger in lowered for trigger in triggers)


def is_delivery_only_answer(output: str) -> bool:
    """Detect low-value final answers that only acknowledge email delivery."""
    lowered = output.lower()
    if "email body is truncated" in lowered:
        return True
    if "truncated to stay within the model's token budget" in lowered:
        return True

    delivery_markers = (
        "email was sent",
        "no need to call the send_email",
        "email sent successfully",
        "email delivery status",
        "delivery status:",
    )
    has_marker = any(marker in lowered for marker in delivery_markers)
    return has_marker and len(output.strip()) < _DELIVERY_ONLY_MAX_CHARS


def derive_web_query(question: str) -> str:
    """Derive a clean web query from email-style prompts."""
    match = re.search(
        r"search the web for\s+(.*?)(?:,\s*and\s+email|\s+and\s+email|$)",
        question,
        flags=re.IGNORECASE,
    )
    if match is None:
        return question

    query = match.group(1).strip().rstrip(".")
    return query if query else question


def extract_search_summary(search_output: str) -> str:
    """Extract the highest-value summary snippet from ``web_search`` output."""
    if search_output.lower().startswith("error:"):
        return "I could not build a web summary because the search request failed."

    summary_match = re.search(
        r"\[summary\]\s*(.*?)(?:\n\n|$)",
        search_output,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if summary_match is not None:
        summary = summary_match.group(1).strip()
        if summary:
            return html.unescape(summary)

    fallback = search_output.strip()
    if len(fallback) > _SEARCH_SUMMARY_FALLBACK_MAX_CHARS:
        fallback = f"{fallback[:_SEARCH_SUMMARY_FALLBACK_MAX_CHARS].rstrip()}..."
    return html.unescape(fallback)


def extract_top_result_titles(search_output: str, *, limit: int = 3) -> list[str]:
    """Extract top result titles from ``web_search`` formatted output."""
    titles: list[str] = []
    for line in search_output.splitlines():
        match = re.match(r"^\[(\d+)\]\s+(.+)$", line.strip())
        if match is None:
            continue

        rank = int(match.group(1))
        title = html.unescape(match.group(2).strip())
        if 1 <= rank <= limit and title:
            titles.append(title)

    return titles


def compose_web_search_answer(search_output: str, question: str) -> str:
    """Compose a concise answer from raw ``web_search`` tool output."""
    summary = extract_search_summary(search_output)
    lowered = question.lower()

    if "top 3" in lowered or "top three" in lowered:
        top_titles = extract_top_result_titles(search_output, limit=3)
        if top_titles:
            lines = [f"{idx}. {title}" for idx, title in enumerate(top_titles, start=1)]
            bullets = "\n".join(lines)
            return f"{summary}\n\nTop 3 references:\n{bullets}"

    return summary


def compose_email_task_answer(search_output: str) -> str:
    """Build a substantive final answer for email tasks."""
    summary = extract_search_summary(search_output)
    return f"{summary}\n\nDelivery status: Email sent successfully."
