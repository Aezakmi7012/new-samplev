"""LangChain tool-calling agent for the retrieval pipeline.

Wraps the pipeline tools (``web_search``, ``send_email``) and the existing RAG chain into a single
:class:`~langchain.agents.AgentExecutor` that the LLM can invoke
autonomously based on the user's question.

The agent is built with
:func:`~langchain.agents.create_tool_calling_agent` — the modern
LangChain pattern for tool-use with models that natively support
function/tool calling (e.g. ``llama-3.1`` via Groq).

Usage
-----
Typical integration in ``main.py`` (new ``agent`` mode)::

    from retrieval_pipeline.agent import build_agent

    agent_executor = build_agent(pipeline, cfg)
    result = agent_executor.invoke({"input": "Search for latest RAG techniques"})
    print(result["output"])

Architecture
------------
::

    User question
        │
        ▼
    AgentExecutor  (LangChain)
        │
        ├─ web_search             →  Tavily API  (live web context)
        └─ send_email             →  SMTP server (email dispatch)
        │
        ▼
    Final answer (str)
"""

from __future__ import annotations

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from loguru import logger

from retrieval_pipeline.agent.tools import send_email, web_search
from retrieval_pipeline.config import PipelineConfig
from retrieval_pipeline.llm.prompts import get_agent_system_prompt
from retrieval_pipeline.retrieval.pipeline import RetrievalPipeline

# ---------------------------------------------------------------------------
# Agent builder
# ---------------------------------------------------------------------------


class AgentBuilder:
    """Construct and configure a tool-calling :class:`AgentExecutor`.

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
        When ``True``, the ``AgentExecutor`` logs each reasoning step to
        stdout. Useful during development; disable in production.
    max_iterations : int
        Maximum tool-call / reasoning iterations before the agent gives up.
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

    def build(self) -> AgentExecutor:
        """Assemble and return the compiled :class:`AgentExecutor`.

        Returns
        -------
        AgentExecutor
            Ready-to-invoke agent with all tools bound.
        """
        llm = self._build_llm()
        tools = self._collect_tools()
        prompt = self._build_prompt()

        logger.info(
            "AgentBuilder.build | binding {} tool(s) to LLM: {}",
            len(tools),
            [t.name for t in tools],
        )

        agent = create_tool_calling_agent(
            llm=llm,
            tools=tools,
            prompt=prompt,
        )

        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=self._verbose,
            max_iterations=self._max_iterations,
            handle_parsing_errors=True,
            return_intermediate_steps=False,
        )

        logger.success(
            "AgentExecutor ready | tools={} | model='{}'",
            [t.name for t in tools],
            self._config.groq_model,
        )
        return executor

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

    def _build_prompt(self) -> ChatPromptTemplate:
        """Build the agent's :class:`ChatPromptTemplate`.

        The prompt must include:
        - A system message with agent instructions.
        - A ``{chat_history}`` placeholder (required by LangChain agent internals).
        - A ``{input}`` variable for the user question.
        - An ``{agent_scratchpad}`` placeholder for intermediate tool calls.

        Returns
        -------
        ChatPromptTemplate
            Assembled prompt template.
        """
        system_prompt = get_agent_system_prompt(include_send_email=self._include_send_email)
        return ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )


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
) -> AgentExecutor:
    """Build and return a tool-calling :class:`AgentExecutor`.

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
    AgentExecutor
        Ready-to-invoke agent executor.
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
