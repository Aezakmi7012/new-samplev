"""LangSmith observability configuration helpers.

LangChain and LangGraph tracing reads settings from process environment
variables. Since :class:`PipelineConfig` loads values from ``.env`` without
exporting them globally, this module mirrors relevant config values into
``os.environ`` once at runtime.
"""

from __future__ import annotations

import os

from loguru import logger

from retrieval_pipeline.config import PipelineConfig

_langsmith_initialised: bool = False


def configure_langsmith(config: PipelineConfig | None = None) -> bool:
    """Configure LangSmith tracing for the current process.

    Parameters
    ----------
    config : PipelineConfig | None
        Runtime configuration source. If omitted, a fresh
        :class:`PipelineConfig` instance is created.

    Returns
    -------
    bool
        ``True`` when tracing is enabled, otherwise ``False``.

    Notes
    -----
    Sets both modern ``LANGSMITH_*`` and legacy ``LANGCHAIN_*`` variable
    names for compatibility across LangChain/LangGraph releases.
    """
    global _langsmith_initialised  # noqa: PLW0603

    cfg = config or PipelineConfig()

    if _langsmith_initialised:
        return os.getenv("LANGSMITH_TRACING", "false").lower() == "true"

    if not cfg.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.info("LangSmith tracing disabled")
        _langsmith_initialised = True
        return False

    if not cfg.langsmith_api_key:
        logger.warning(
            "LangSmith tracing requested but LANGSMITH_API_KEY is missing; tracing disabled",
        )
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        _langsmith_initialised = True
        return False

    endpoint = cfg.langsmith_endpoint.rstrip("/")
    project = cfg.langsmith_project.strip()

    os.environ.setdefault("LANGSMITH_API_KEY", cfg.langsmith_api_key)
    os.environ.setdefault("LANGCHAIN_API_KEY", cfg.langsmith_api_key)
    os.environ.setdefault("LANGSMITH_ENDPOINT", endpoint)
    os.environ.setdefault("LANGCHAIN_ENDPOINT", endpoint)

    if project:
        os.environ.setdefault("LANGSMITH_PROJECT", project)
        os.environ.setdefault("LANGCHAIN_PROJECT", project)

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

    logger.info(
        "LangSmith tracing enabled | project='{}' endpoint='{}'",
        project or "<default>",
        endpoint,
    )

    _langsmith_initialised = True
    return True
