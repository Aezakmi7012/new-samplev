"""LangChain tool-calling agent builder for the retrieval pipeline.

Builds an agent via :func:`langchain.agents.create_agent` and returns a
small adapter that preserves the existing runtime invoke contract:

``invoke({"input": "..."}) -> {"output": "..."}``

This allows CLI/runtime call sites to remain unchanged while migrating from
classic ``AgentExecutor`` wiring to the modern LangChain agent API.
"""

from __future__ import annotations

from typing import Protocol

from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from loguru import logger

from retrieval_pipeline.agent.tools import send_email, web_search
from retrieval_pipeline.config import PipelineConfig
from retrieval_pipeline.llm.prompts import get_agent_system_prompt
from retrieval_pipeline.observability import configure_langsmith
from retrieval_pipeline.retrieval.pipeline import RetrievalPipeline

# ---------------------------------------------------------------------------
# Agent builder
# ---------------------------------------------------------------------------


class AgentRunner(Protocol):
    """Minimal invoke contract consumed by agent-mode runtime."""

    def invoke(self, payload: dict[str, str]) -> dict[str, str]:
        """Execute one call and return output text under ``output``."""


class _CreateAgentAdapter:
    """Expose a stable ``invoke({'input': ...})`` API over ``create_agent``."""

    _RECURSION_LIMIT_MULTIPLIER = 4
    _RECURSION_LIMIT_FLOOR = 20

    def __init__(self, agent: object, max_iterations: int) -> None:
        """Store the compiled agent and iteration guardrails."""
        self._agent = agent
        self._max_iterations = max_iterations

    def invoke(self, payload: dict[str, str]) -> dict[str, str]:
        """Invoke the underlying agent and normalize result shape."""
        user_input = payload.get("input", "")
        if not isinstance(user_input, str):
            user_input = str(user_input)

        if not user_input.strip():
            return {"output": ""}

        recursion_limit = max(
            self._max_iterations * self._RECURSION_LIMIT_MULTIPLIER,
            self._RECURSION_LIMIT_FLOOR,
        )
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"recursion_limit": recursion_limit},
        )
        return {"output": self._extract_text(result)}

    @classmethod
    def _extract_text(cls, result: object) -> str:
        """Extract final model text from create_agent state output."""
        if isinstance(result, dict):
            direct_output = result.get("output")
            if isinstance(direct_output, str) and direct_output.strip():
                return direct_output

            messages = result.get("messages")
            if isinstance(messages, list):
                for message in reversed(messages):
                    text = cls._message_to_text(message)
                    if text:
                        return text

        return str(result)

    @classmethod
    def _message_to_text(cls, message: object) -> str:
        """Convert a message-like object to plain text."""
        content = cls._get_message_content(message)
        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            return cls._content_list_to_text(content)

        return str(content).strip()

    @staticmethod
    def _get_message_content(message: object) -> object:
        """Extract message content payload from dict/object message wrappers."""
        if isinstance(message, dict):
            return message.get("content", "")
        if hasattr(message, "content"):
            return message.content
        return str(message).strip()

    @classmethod
    def _content_list_to_text(cls, content: list[object]) -> str:
        """Flatten structured content blocks into a plain-text response."""
        parts = [text for block in content if (text := cls._content_block_to_text(block))]
        return "\n".join(parts).strip()

    @staticmethod
    def _content_block_to_text(block: object) -> str:
        """Convert one structured content block to text when possible."""
        if isinstance(block, str):
            return block.strip()

        if not isinstance(block, dict):
            return ""

        block_text = block.get("text")
        if isinstance(block_text, str) and block_text.strip():
            return block_text.strip()

        alt_text = block.get("content")
        if isinstance(alt_text, str) and alt_text.strip():
            return alt_text.strip()

        return ""


class AgentBuilder:
    """Construct and configure a tool-calling agent runner.

    Parameters
    ----------
    pipeline : RetrievalPipeline
        Fully initialised retrieval pipeline (bi-encoder + reranker).
        Held as an instance attribute for potential future tool injection.
    config : PipelineConfig
        Pipeline configuration used to initialise the Groq LLM.
    extra_tools : list[BaseTool] | None
        Additional tools to include alongside the built-in tools.
        Allows callers to extend the agent without modifying this module.
    verbose : bool
        When ``True``, agent debug mode is enabled.
    max_iterations : int
        Soft iteration cap translated to graph recursion limit.
    include_send_email : bool
        Whether to expose the ``send_email`` tool to the agent.
    """

    def __init__(
        self,
        pipeline: RetrievalPipeline,
        config: PipelineConfig | None = None,
        extra_tools: list[BaseTool] | None = None,
        verbose: bool = True,
        max_iterations: int = 10,
        include_send_email: bool = True,
    ) -> None:
        """Initialise the builder, storing pipeline and config references."""
        self._pipeline = pipeline
        self._config = config or PipelineConfig()
        self._extra_tools = extra_tools or []
        self._verbose = verbose
        self._max_iterations = max_iterations
        self._include_send_email = include_send_email

        logger.debug(
            "AgentBuilder init | model='{}' verbose={} max_iterations={} include_send_email={}",
            self._config.groq_model,
            verbose,
            max_iterations,
            include_send_email,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> AgentRunner:
        """Assemble and return the compiled agent runner.

        Returns
        -------
        AgentRunner
            Ready-to-invoke runner with stable ``invoke`` contract.
        """
        llm = self._build_llm()
        tools = self._collect_tools()
        system_prompt = get_agent_system_prompt(include_send_email=self._include_send_email)

        logger.info(
            "AgentBuilder.build | binding {} tool(s) to LLM: {}",
            len(tools),
            [t.name for t in tools],
        )

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt,
        )
        runner: AgentRunner = _CreateAgentAdapter(agent=agent, max_iterations=self._max_iterations)

        logger.success(
            "create_agent runner ready | tools={} | model='{}'",
            [t.name for t in tools],
            self._config.groq_model,
        )
        return runner

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_llm(self) -> ChatGroq:
        """Instantiate the Groq LLM from config.

        Returns
        -------
        ChatGroq
            Configured Groq chat model.

        Raises
        ------
        ValueError
            If ``GROQ_API_KEY`` is not set.
        """
        if not self._config.groq_api_key:
            msg = "GROQ_API_KEY is not set. Add it to .env or export as environment variable."
            raise ValueError(msg)

        configure_langsmith(self._config)

        logger.debug(
            "_build_llm | model='{}' temperature={} max_tokens={}",
            self._config.groq_model,
            self._config.llm_temperature,
            self._config.llm_max_tokens,
        )
        return ChatGroq(
            model=self._config.groq_model,
            api_key=self._config.groq_api_key,
            temperature=self._config.llm_temperature,
            max_tokens=self._config.llm_max_tokens,
            disable_streaming="tool_calling",
            model_kwargs={"parallel_tool_calls": False},
        )

    def _collect_tools(self) -> list[BaseTool]:
        """Gather built-in tools and any caller-supplied extras.

        Returns
        -------
        list[BaseTool]
            Complete tool list to bind to the agent.
        """
        built_in: list[BaseTool] = [web_search]
        if self._include_send_email:
            built_in.append(send_email)

        all_tools = built_in + self._extra_tools
        logger.debug("_collect_tools | total tools={}", len(all_tools))
        return all_tools


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------


def build_agent(
    pipeline: RetrievalPipeline,
    config: PipelineConfig | None = None,
    extra_tools: list[BaseTool] | None = None,
    verbose: bool = True,
    max_iterations: int = 10,
    include_send_email: bool = True,
) -> AgentRunner:
    """Build and return a tool-calling agent runner.

    Convenience wrapper around :class:`AgentBuilder` for callers that do not
    need to customise the builder beyond the provided parameters.

    Parameters
    ----------
    pipeline : RetrievalPipeline
        Fully initialised retrieval pipeline.
    config : PipelineConfig | None
        Pipeline configuration. Defaults to a fresh :class:`PipelineConfig`.
    extra_tools : list[BaseTool] | None
        Additional tools to register alongside the built-in tools.
    verbose : bool
        Enable step-by-step reasoning logs (default ``True``).
    max_iterations : int
        Maximum agent reasoning iterations (default ``10``).
    include_send_email : bool
        Whether to expose the ``send_email`` tool to the agent.

    Returns
    -------
    AgentRunner
        Ready-to-invoke runner exposing ``invoke({'input': ...})``.
    """
    logger.debug("build_agent | delegating to AgentBuilder")
    return AgentBuilder(
        pipeline=pipeline,
        config=config,
        extra_tools=extra_tools,
        verbose=verbose,
        max_iterations=max_iterations,
        include_send_email=include_send_email,
    ).build()
