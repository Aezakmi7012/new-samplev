"""Agent tools for the retrieval pipeline.

Provides utility :func:`~langchain_core.tools.tool`-decorated callables that
extend the pipeline with live, query-time capabilities:

Tools
-----
web_search
    Performs a semantic web search via the Tavily Search API and returns a
    formatted context string of ranked results with optional AI summary.

send_email
    Sends a plain-text or HTML email through any SMTP server using
    credentials supplied via ``PipelineConfig`` / ``.env``.

Usage
-----
Import the tool objects and pass them to :func:`build_agent`::

    from retrieval_pipeline.agent import send_email, web_search
    from retrieval_pipeline.agent import build_agent

    agent_executor = build_agent(pipeline, config)
    result = agent_executor.invoke({"input": "Search for RAG best practices"})
"""

from __future__ import annotations

import hashlib
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import httpx
from langchain_core.tools import tool
from loguru import logger
from pydantic import Field

from retrieval_pipeline.config import PipelineConfig

# ---------------------------------------------------------------------------
# Module-level config — loaded once; tools share a single instance.
# ---------------------------------------------------------------------------

_cfg = PipelineConfig()
_sent_email_fingerprints: set[str] = set()

_WEB_SEARCH_SNIPPET_MAX_CHARS = 220
_WEB_SEARCH_RESPONSE_MAX_CHARS = 1800


def get_sent_email_count() -> int:
    """Return the number of unique email payloads sent in this process."""
    return len(_sent_email_fingerprints)


# ---------------------------------------------------------------------------
# Tool 1 — web_search  (Tavily)
# ---------------------------------------------------------------------------


@tool
def web_search(
    query: str = Field(description="The search query derived from the user's question"),
    max_results: int = Field(
        default=5,
        description="Number of results to return (1-10). Default is 5.",
    ),
) -> str:
    """Search the web using the Tavily Search API and return ranked results.

    Use this tool when:
    - The retrieved document context is empty or insufficient.
    - The user asks about recent events, live data, or topics not in the docs.
    - The ``query_type`` is ``'general'`` and the LLM needs grounded context.
    - The intent is ``'factual'`` and the answer cannot be found in documents.

    Requires ``TAVILY_API_KEY`` in ``.env`` / environment.

    Parameters
    ----------
    query : str
        The search query derived from the user's question.
    max_results : int
        Number of results to return (1-10). Default is 5.

    Returns
    -------
    str
        A formatted string containing an AI-generated summary (when available)
        followed by numbered results (title, URL, snippet). Returns an error
        message string if the API call fails — never raises.
    """
    logger.info("web_search | query='{}' max_results={}", query, max_results)

    if not _cfg.tavily_api_key:
        logger.error("web_search | TAVILY_API_KEY is not set")
        return "Error: TAVILY_API_KEY is not configured. Add it to your .env file."

    clamped_results: int = max(1, min(max_results, 10))

    payload: dict = {
        "api_key": _cfg.tavily_api_key,
        "query": query,
        "search_depth": "advanced",
        "max_results": clamped_results,
        "include_answer": True,
        "include_raw_content": False,
        "include_images": False,
    }

    try:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json=payload,
            timeout=20,
        )
        resp.raise_for_status()
        data: dict = resp.json()

    except httpx.HTTPStatusError as exc:
        logger.error(
            "web_search | Tavily HTTP error {} for query='{}'",
            exc.response.status_code,
            query,
        )
        return f"Error: Tavily API returned HTTP {exc.response.status_code}."
    except httpx.RequestError as exc:
        logger.error("web_search | network error for query='{}': {}", query, exc)
        return f"Error: Network failure reaching Tavily API — {exc}."

    lines: list[str] = []

    if data.get("answer"):
        lines.append(f"[Summary] {data['answer']}\n")

    results: list[dict] = data.get("results", [])
    for i, result in enumerate(results, 1):
        title: str = result.get("title", "No title")
        url: str = result.get("url", "")
        snippet: str = result.get("content", "")[:_WEB_SEARCH_SNIPPET_MAX_CHARS]
        lines.append(f"[{i}] {title}\n    URL: {url}\n    {snippet}")

    if not lines:
        logger.warning("web_search | no results returned for query='{}'", query)
        return f"No results found for query: '{query}'."

    formatted: str = "\n\n".join(lines)
    if len(formatted) > _WEB_SEARCH_RESPONSE_MAX_CHARS:
        formatted = (
            f"{formatted[:_WEB_SEARCH_RESPONSE_MAX_CHARS]}\n\n"
            "[Truncated] Search context shortened to stay within model token budget."
        )
    logger.success(
        "web_search | {} result(s) returned for query='{}'",
        len(results),
        query,
    )
    return formatted


# ---------------------------------------------------------------------------
# Tool 2 — send_email
# ---------------------------------------------------------------------------


def _collect_missing_smtp_settings() -> list[str]:
    """Return missing required SMTP setting names."""
    required_settings = {
        "SMTP_HOST": _cfg.smtp_host,
        "SMTP_USER": _cfg.smtp_user,
        "SMTP_PASSWORD": _cfg.smtp_password,
    }
    return [name for name, value in required_settings.items() if not value]


def _normalize_mime_subtype(content_type: str) -> str:
    """Normalize MIME subtype to supported values."""
    return content_type if content_type in {"plain", "html"} else "plain"


def _build_mime_message(
    *,
    to_address: str,
    subject: str,
    body: str,
    mime_subtype: str,
) -> MIMEMultipart:
    """Build MIME multipart message for SMTP delivery."""
    mime_msg = MIMEMultipart("alternative")
    mime_msg["From"] = _cfg.smtp_user
    mime_msg["To"] = to_address
    mime_msg["Subject"] = subject
    mime_msg.attach(MIMEText(body, mime_subtype, "utf-8"))
    return mime_msg


def _build_email_fingerprint(
    *,
    to_address: str,
    subject: str,
    body: str,
    mime_subtype: str,
) -> str:
    """Create stable email fingerprint for duplicate-send prevention."""
    body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return f"{to_address}|{subject}|{mime_subtype}|{body_hash}"


def _build_duplicate_email_message(to_address: str, subject: str) -> str:
    """Build duplicate-email response text."""
    return (
        f"SUCCESS: Email already sent earlier in this process to '{to_address}' "
        f"with subject '{subject}'. Do not call send_email again; provide the final response now."
    )


def _send_smtp_message(mime_msg: MIMEMultipart, to_address: str) -> None:
    """Send prepared MIME message using configured SMTP server."""
    with smtplib.SMTP(_cfg.smtp_host, _cfg.smtp_port, timeout=15) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(_cfg.smtp_user, _cfg.smtp_password)
        server.sendmail(_cfg.smtp_user, to_address, mime_msg.as_string())


def _format_send_email_error(exc: Exception, *, to_address: str) -> str:
    """Map SMTP exceptions to user-facing error messages."""
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return f"ERROR: SMTP authentication failed - check SMTP_USER and SMTP_PASSWORD. ({exc})"

    if isinstance(exc, smtplib.SMTPConnectError):
        return f"ERROR: Could not connect to SMTP server '{_cfg.smtp_host}:{_cfg.smtp_port}'. ({exc})"

    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        return f"ERROR: Recipient address '{to_address}' was refused by the server. ({exc})"

    if isinstance(exc, TimeoutError):
        return f"ERROR: Connection to SMTP server timed out - {exc}."

    return f"ERROR: SMTP failure - {exc}."


@tool
def send_email(
    to_address: str = Field(description="Recipient email address"),
    subject: str = Field(description="Email subject line"),
    body: str = Field(description="Email body text"),
    content_type: str = Field(default="plain", description="MIME subtype — 'plain' or 'html'"),
) -> str:
    """Send an email via SMTP using credentials from the pipeline configuration.

    Use this tool when the user explicitly asks to email a result, summary,
    answer, or report to a recipient — e.g. "email this to me" or
    "send this summary to team@example.com".

    Requires the following keys in ``.env`` / environment:
        SMTP_HOST     — SMTP server hostname  (e.g. ``smtp.gmail.com``)
        SMTP_PORT     — SMTP port             (e.g. ``587`` for STARTTLS)
        SMTP_USER     — Sender email address
        SMTP_PASSWORD — Sender password / app password

    Parameters
    ----------
    to_address : str
        Recipient email address.
    subject : str
        Email subject line.
    body : str
        Email body text. Set ``content_type='html'`` for HTML emails.
    content_type : str
        MIME subtype — ``'plain'`` (default) or ``'html'``.

    Returns
    -------
    str
        A success confirmation string, or a descriptive error message.
        Never raises — all exceptions are caught and returned as strings.
    """
    logger.info(
        "send_email | to='{}' subject='{}' content_type='{}'",
        to_address,
        subject,
        content_type,
    )

    missing = _collect_missing_smtp_settings()

    if missing:
        msg = f"ERROR: Missing SMTP configuration — {', '.join(missing)}. Add to .env."
        logger.error("send_email | {}", msg)
        return msg

    mime_subtype = _normalize_mime_subtype(content_type)
    mime_msg = _build_mime_message(
        to_address=to_address,
        subject=subject,
        body=body,
        mime_subtype=mime_subtype,
    )
    fingerprint = _build_email_fingerprint(
        to_address=to_address,
        subject=subject,
        body=body,
        mime_subtype=mime_subtype,
    )

    if fingerprint in _sent_email_fingerprints:
        logger.warning(
            "send_email | duplicate payload detected; skipping resend | to='{}' subject='{}'",
            to_address,
            subject,
        )
        return _build_duplicate_email_message(to_address, subject)

    logger.debug(
        "send_email | SMTP host='{}' port={} user='{}'",
        _cfg.smtp_host,
        _cfg.smtp_port,
        _cfg.smtp_user,
    )

    try:
        _send_smtp_message(mime_msg, to_address)
    except (
        smtplib.SMTPAuthenticationError,
        smtplib.SMTPConnectError,
        smtplib.SMTPRecipientsRefused,
        smtplib.SMTPException,
        TimeoutError,
    ) as exc:
        logger.error("send_email | SMTP send failed: {}", exc)
        return _format_send_email_error(exc, to_address=to_address)
    else:
        _sent_email_fingerprints.add(fingerprint)
        logger.success(
            "send_email | email sent | to='{}' subject='{}'",
            to_address,
            subject,
        )
        return f"SUCCESS: Email sent successfully to '{to_address}' with subject '{subject}'."
