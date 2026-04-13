"""Fallback helpers for agent-mode tool-calling failures."""

from __future__ import annotations

import json
import re
from typing import Any

from retrieval_pipeline.agent.tools import web_search
from retrieval_pipeline.cli.agent_mode.rules import compose_web_search_answer, extract_search_summary

_RATE_LIMIT_DEFAULT_WAIT_SECONDS = 2.0


def extract_groq_error_payload(exc: Exception) -> dict[str, Any]:
    """Return Groq ``error`` payload dictionary from exception body."""
    body: Any = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return {}

    error_payload = body.get("error")
    return error_payload if isinstance(error_payload, dict) else {}


def extract_retry_wait_seconds(message: str) -> float:
    """Parse recommended retry wait from Groq rate-limit error text."""
    match = re.search(r"Please try again in\s+([0-9]+(?:\.[0-9]+)?)s", message)
    if match is None:
        return _RATE_LIMIT_DEFAULT_WAIT_SECONDS

    try:
        return max(float(match.group(1)), _RATE_LIMIT_DEFAULT_WAIT_SECONDS)
    except ValueError:
        return _RATE_LIMIT_DEFAULT_WAIT_SECONDS


def _extract_failed_function_payload(
    failed_generation: str,
    *,
    function_name: str,
) -> dict[str, Any] | None:
    """Extract JSON payload for a failed function call from generation text."""
    match = re.search(
        rf"<function={function_name}>(\{{.*\}})",
        failed_generation,
        flags=re.DOTALL,
    )
    if match is None:
        return None

    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None

    return payload if isinstance(payload, dict) else None


def _fallback_from_send_email_payload(payload: dict[str, Any], *, allow_email: bool) -> str:
    """Build fallback answer when a ``send_email`` tool call payload is available."""
    body = payload.get("body")
    if not isinstance(body, str):
        return ""

    cleaned_body = body.strip()
    if not cleaned_body:
        return ""

    if not allow_email:
        return extract_search_summary(cleaned_body)

    return f"{cleaned_body}\n\n" "Delivery status: Unable to confirm because send_email tool call failed."


def _extract_web_search_inputs(payload: dict[str, Any]) -> tuple[str, int] | None:
    """Extract and validate ``web_search`` inputs from a failed-call payload."""
    query = payload.get("query")
    if not isinstance(query, str):
        return None

    max_results = payload.get("max_results", 3)
    if not isinstance(max_results, int):
        max_results = 3

    return query, max_results


def _fallback_from_web_search_payload(
    payload: dict[str, Any],
    *,
    allow_email: bool,
    question: str,
) -> str:
    """Build fallback answer when a ``web_search`` tool call payload is available."""
    query_inputs = _extract_web_search_inputs(payload)
    if query_inputs is None:
        return ""

    query, max_results = query_inputs
    search_output = web_search.invoke({"query": query, "max_results": max_results})
    synthesized = compose_web_search_answer(search_output, question)

    if allow_email:
        return (
            f"{synthesized}\n\n"
            "Delivery status: Not sent because the send_email tool call did not complete."
        )

    return synthesized


def fallback_from_failed_generation(
    failed_generation: str,
    *,
    allow_email: bool,
    question: str,
) -> str:
    """Run conservative fallbacks for failed tool-calling generations."""
    send_email_payload = _extract_failed_function_payload(
        failed_generation,
        function_name="send_email",
    )
    if send_email_payload is not None:
        return _fallback_from_send_email_payload(send_email_payload, allow_email=allow_email)

    web_search_payload = _extract_failed_function_payload(
        failed_generation,
        function_name="web_search",
    )
    if web_search_payload is None:
        return ""

    return _fallback_from_web_search_payload(
        web_search_payload,
        allow_email=allow_email,
        question=question,
    )
