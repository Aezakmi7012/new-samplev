"""Agent package for tool-calling assistant workflows."""

from __future__ import annotations

from retrieval_pipeline.agent.builder import AgentBuilder, build_agent
from retrieval_pipeline.agent.tools import send_email, web_search

__all__ = [
    "AgentBuilder",
    "build_agent",
    "send_email",
    "web_search",
]
