"""Prompt templates for the retrieval pipeline.

All system and human prompt strings live here so they can be found,
read, and edited in one place without touching any logic files.

Prompts
-------
RAG chain (used in ``chain.py``)
    :data:`RAG_SYSTEM_PROMPT` — instructs the LLM to answer from context only.
    :data:`RAG_HUMAN_PROMPT`  — passes the user question.

Query classifier (used in ``graph.py``)
    :data:`CLASSIFY_SYSTEM_PROMPT` — instructs the LLM to label the query type.
    :data:`CLASSIFY_HUMAN_PROMPT`  — passes the user question.

General fallback (used in ``graph.py``)
    :data:`GENERAL_SYSTEM_PROMPT` — instructs the LLM to answer freely.
    :data:`GENERAL_HUMAN_PROMPT`  — passes the user question.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# RAG chain prompts
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT: str = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "provided context excerpts. If the context does not contain enough "
    "information to answer, say so clearly — do not fabricate facts.\n\n"
    "Context:\n{context}"
)

RAG_HUMAN_PROMPT: str = "{question}"

RAG_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# Query classifier prompts
# ---------------------------------------------------------------------------

CLASSIFY_SYSTEM_PROMPT: str = "Classify the question as 'ml' or 'general'. Return only one word."

CLASSIFY_HUMAN_PROMPT: str = "{question}"

CLASSIFY_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", CLASSIFY_SYSTEM_PROMPT),
        ("human", CLASSIFY_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# General fallback prompts
# ---------------------------------------------------------------------------

GENERAL_SYSTEM_PROMPT: str = "You are a helpful assistant."

GENERAL_HUMAN_PROMPT: str = "{question}"

GENERAL_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", GENERAL_SYSTEM_PROMPT),
        ("human", GENERAL_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# Agent tool-calling prompts (used in ``agent/builder.py``)
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT: str = (
    "You are an intelligent assistant backed by a document retrieval pipeline. "
    "You have access to the following tools — use them when appropriate:\n\n"
    "1. web_search — use when the question requires current information, external "
    "knowledge, or when document retrieval returns insufficient context.\n"
    "2. send_email — use ONLY when the user explicitly asks to email a result or "
    "summary to a recipient address.\n\n"
    "Guidelines:\n"
    "- Prefer document context over web search for domain-specific questions.\n"
    "- Fall back to web_search when documents cannot answer the question.\n"
    "- Never send an email unless the user explicitly provides a recipient address.\n"
    "- Never invent recipient addresses (for example, user@example.com).\n"
    "- Call send_email at most once per user request.\n"
    "- If send_email returns text beginning with 'SUCCESS:', do not call send_email again.\n"
    "- If any tool reports success for an already-completed action, do not retry that action.\n"
    "- For email requests, provide the actual requested summary in your final answer, "
    "then include delivery status.\n"
    "- Do not return only an email-delivery acknowledgment as the final answer.\n"
    "- Be concise and factual. Do not fabricate information."
)


AGENT_SYSTEM_PROMPT_WEB_ONLY: str = (
    "You are an intelligent assistant backed by a document retrieval pipeline. "
    "You have access to only one tool:\n\n"
    "1. web_search — use when the question requires current information, external "
    "knowledge, or when document retrieval returns insufficient context.\n\n"
    "Guidelines:\n"
    "- Prefer document context over web search for domain-specific questions.\n"
    "- Fall back to web_search when documents cannot answer the question.\n"
    "- The send_email tool is unavailable in this run. Never attempt to call send_email.\n"
    "- If the user asks for email delivery, explain that email sending is unavailable "
    "and still provide the requested summary.\n"
    "- Be concise and factual. Do not fabricate information."
)


def get_agent_system_prompt(*, include_send_email: bool) -> str:
    """Return the correct agent system prompt for available tools."""
    if include_send_email:
        return AGENT_SYSTEM_PROMPT
    return AGENT_SYSTEM_PROMPT_WEB_ONLY
