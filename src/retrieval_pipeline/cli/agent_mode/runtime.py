"""Agent-mode orchestrator for CLI workflows."""

from __future__ import annotations

import time
from dataclasses import dataclass

from loguru import logger

from retrieval_pipeline.agent.builder import build_agent
from retrieval_pipeline.agent.tools import get_sent_email_count, web_search
from retrieval_pipeline.cli.agent_mode.fallbacks import (
    extract_groq_error_payload,
    extract_retry_wait_seconds,
    fallback_from_failed_generation,
)
from retrieval_pipeline.cli.agent_mode.rules import (
    asks_for_top_three,
    compose_email_task_answer,
    compose_web_search_answer,
    derive_web_query,
    is_delivery_only_answer,
    is_explicit_email_delivery_request,
    is_explicit_web_search_request,
    is_local_dataset_question,
    sanitize_non_email_output,
)
from retrieval_pipeline.cli.queries import AGENT_QUERIES
from retrieval_pipeline.config import PipelineConfig
from retrieval_pipeline.llm.chain import answer as llm_answer
from retrieval_pipeline.retrieval.pipeline import RetrievalPipeline

_MAX_AGENT_RETRIES = 2
_AGENT_MAX_ITERATIONS = 6


@dataclass(frozen=True)
class AttemptOutcome:
    """Result of handling a failed agent attempt."""

    completed: bool = False
    answer: str = ""
    should_retry: bool = False
    wait_seconds: float = 0.0


def run_agent_mode(pipeline: RetrievalPipeline, config: PipelineConfig) -> None:
    """Run predefined agent queries and continue past per-question failures."""
    logger.info("Agent mode | {} question(s) to run", len(AGENT_QUERIES))
    for question in AGENT_QUERIES:
        _run_agent_question(pipeline, config, question)


def _run_agent_question(
    pipeline: RetrievalPipeline,
    config: PipelineConfig,
    question: str,
) -> None:
    """Route and execute a single agent-mode question."""
    logger.info("Agent mode | question='{}'", question)

    if _handle_local_dataset_question(pipeline, question):
        return

    allow_email = is_explicit_email_delivery_request(question)
    if _handle_direct_web_search_question(question, allow_email):
        return

    _run_agent_executor_with_retries(
        pipeline=pipeline,
        config=config,
        question=question,
        allow_email=allow_email,
    )


def _handle_local_dataset_question(pipeline: RetrievalPipeline, question: str) -> bool:
    """Answer local-dataset questions directly via retrieval + chain."""
    if not is_local_dataset_question(question):
        return False

    logger.info("Agent mode | local-dataset question detected; using retrieval pipeline")
    docs = pipeline.retrieve(question)
    local_answer = llm_answer(question, docs)
    logger.success("Agent mode | answer='{}'", local_answer)
    return True


def _handle_direct_web_search_question(question: str, allow_email: bool) -> bool:
    """Handle explicit web-search prompts when email delivery is not requested."""
    if allow_email or not is_explicit_web_search_request(question):
        return False

    logger.info("Agent mode | explicit web-search question detected; using direct web_search")
    query = derive_web_query(question)
    max_results = 10 if asks_for_top_three(question) else 5
    search_output = web_search.invoke({"query": query, "max_results": max_results})
    synthesized_output = compose_web_search_answer(search_output, question)
    logger.success("Agent mode | answer='{}'", synthesized_output)
    return True


def _run_agent_executor_with_retries(
    *,
    pipeline: RetrievalPipeline,
    config: PipelineConfig,
    question: str,
    allow_email: bool,
) -> None:
    """Execute agent calls with retries and structured Groq error handling."""
    agent_executor = build_agent(
        pipeline=pipeline,
        config=config,
        max_iterations=_AGENT_MAX_ITERATIONS,
        include_send_email=allow_email,
    )
    sent_email_count_before = get_sent_email_count()

    for attempt in range(1, _MAX_AGENT_RETRIES + 1):
        try:
            output = _invoke_agent_output(agent_executor, question, allow_email)
        except Exception as exc:  # noqa: BLE001
            outcome = _resolve_attempt_exception(
                exc=exc,
                question=question,
                attempt=attempt,
                allow_email=allow_email,
                sent_email_count_before=sent_email_count_before,
            )
            if outcome.completed:
                logger.success("Agent mode | answer='{}'", outcome.answer)
                return

            if outcome.should_retry and attempt < _MAX_AGENT_RETRIES:
                if outcome.wait_seconds > 0:
                    time.sleep(outcome.wait_seconds)
                continue

            break

        logger.success("Agent mode | answer='{}'", output)
        return

    logger.error(
        "Agent mode | question failed after {} attempt(s) | q='{}'",
        _MAX_AGENT_RETRIES,
        question,
    )


def _invoke_agent_output(agent_executor: object, question: str, allow_email: bool) -> str:
    """Invoke the agent once and normalize the answer."""
    result = agent_executor.invoke({"input": question})
    output = str(result.get("output", ""))

    if not allow_email:
        return sanitize_non_email_output(output)

    if is_delivery_only_answer(output):
        fallback_query = derive_web_query(question)
        fallback_summary = web_search.invoke({"query": fallback_query, "max_results": 5})
        return compose_email_task_answer(fallback_summary)

    return output


def _resolve_attempt_exception(
    *,
    exc: Exception,
    question: str,
    attempt: int,
    allow_email: bool,
    sent_email_count_before: int,
) -> AttemptOutcome:
    """Handle one failed attempt and return a retry/completion decision."""
    if not exc.__class__.__module__.startswith("groq"):
        logger.error(
            "Agent mode | unexpected failure | question='{}' | attempt={}/{} | error='{}'",
            question,
            attempt,
            _MAX_AGENT_RETRIES,
            exc,
        )
        return AttemptOutcome(should_retry=False)

    error_payload = extract_groq_error_payload(exc)
    code = str(error_payload.get("code", ""))
    message = str(error_payload.get("message", ""))
    failed_generation = str(error_payload.get("failed_generation", ""))

    if code == "tool_use_failed" and failed_generation:
        logger.warning(
            "Agent mode | Groq tool-call failure | question='{}' | attempt={}/{} | failed_generation='{}'",
            question,
            attempt,
            _MAX_AGENT_RETRIES,
            failed_generation,
        )
        fallback_answer = fallback_from_failed_generation(
            failed_generation,
            allow_email=allow_email,
            question=question,
        )
        if fallback_answer:
            return AttemptOutcome(completed=True, answer=fallback_answer)

    if code == "rate_limit_exceeded":
        return _handle_rate_limit(
            question=question,
            attempt=attempt,
            message=message,
            allow_email=allow_email,
            sent_email_count_before=sent_email_count_before,
        )

    logger.error(
        "Agent mode | Groq failure | question='{}' | attempt={}/{} | code='{}' | message='{}'",
        question,
        attempt,
        _MAX_AGENT_RETRIES,
        code,
        message,
    )
    return AttemptOutcome(should_retry=True)


def _handle_rate_limit(
    *,
    question: str,
    attempt: int,
    message: str,
    allow_email: bool,
    sent_email_count_before: int,
) -> AttemptOutcome:
    """Handle Groq rate-limit failures and decide retry behavior."""
    wait_seconds = extract_retry_wait_seconds(message)
    logger.warning(
        "Agent mode | Groq rate limited | question='{}' | attempt={}/{} | wait={}s",
        question,
        attempt,
        _MAX_AGENT_RETRIES,
        wait_seconds,
    )

    email_done = get_sent_email_count() > sent_email_count_before
    if allow_email and email_done:
        fallback_query = derive_web_query(question)
        fallback_summary = web_search.invoke({"query": fallback_query, "max_results": 5})
        synthesized_output = compose_email_task_answer(fallback_summary)
        logger.warning(
            "Agent mode | skipping retry after rate-limit because email side effect is complete | q='{}'",
            question,
        )
        return AttemptOutcome(completed=True, answer=synthesized_output)

    return AttemptOutcome(should_retry=True, wait_seconds=wait_seconds)
