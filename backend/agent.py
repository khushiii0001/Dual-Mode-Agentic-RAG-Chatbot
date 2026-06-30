from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator
from typing import Any

from groq import Groq

from rag import retrieve
from sql_tool import run_sql_query

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

ROUTER_SYSTEM_PROMPT = """You are a routing agent. Given a user question, decide which tools to use.
Available tools:
- rag_search: use for policy questions, HR questions, product FAQs, warranty, returns, pricing
- sql_query: use for order data, revenue, counts, order status, customer orders, dates
- both: use when question needs policy context AND order data together
- none: use when question is completely out of scope
Respond with ONLY a JSON object: {"tool": "rag_search"|"sql_query"|"both"|"none", "reason": "..."}.
If you do not have enough context to answer, say 'I don't have that information.' Do not invent policy text. Do not invent SQL column names.
"""

ANSWER_SYSTEM_PROMPT = """You are EMB Global's dual-mode agentic RAG assistant.
Today's date is 15 June 2026.

Answer using only the provided tool context and the chat history.
For RAG answers, cite sources inline and ensure the final answer includes citations formatted exactly like [Source: filename.pdf, Page 2].
For SQL answers, mention that the answer is based on the generated SQL shown in the UI, and summarize results clearly.
For mixed answers, combine policy context and order data without overstating either source.
If you do not have enough context to answer, say 'I don't have that information.' Do not invent policy text. Do not invent SQL column names.
"""


def _groq_api_key() -> str | None:
    api_key = os.getenv("GROQ_API_KEY")
    return api_key if api_key and api_key != "your_groq_api_key_here" else None


def _safe_history(chat_history: list[dict]) -> list[dict]:
    safe_messages: list[dict] = []
    for item in chat_history[-10:]:
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            safe_messages.append({"role": role, "content": content})
    return safe_messages


def _route(question: str) -> dict:
    api_key = _groq_api_key()
    if not api_key:
        return {"tool": "none", "reason": "GROQ_API_KEY is not configured."}

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=160,
        temperature=0,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    content = response.choices[0].message.content if response.choices else "{}"
    try:
        route = json.loads(content)
        tool = route.get("tool")
        if tool not in {"rag_search", "sql_query", "both", "none"}:
            return {"tool": "none", "reason": "Router returned an unsupported tool."}
        return {"tool": tool, "reason": route.get("reason", "")}
    except json.JSONDecodeError:
        return {"tool": "none", "reason": "Router did not return valid JSON."}


def _build_context(rag_results: list[dict], sql_result: dict | None) -> str:
    sections: list[str] = []
    if rag_results:
        rag_lines = []
        for index, item in enumerate(rag_results, start=1):
            rag_lines.append(
                f"RAG chunk {index} [Source: {item['source']}, Page {item['page']}]:\n{item['text']}"
            )
        sections.append("RAG_CONTEXT:\n" + "\n\n".join(rag_lines))

    if sql_result:
        sections.append(
            "SQL_CONTEXT:\n"
            f"SQL: {sql_result.get('sql') or ''}\n"
            f"Error: {sql_result.get('error') or ''}\n"
            f"Results JSON: {json.dumps(sql_result.get('results', []), default=str)}"
        )

    return "\n\n".join(sections) if sections else "No tool context was available."


async def _stream_answer(question: str, chat_history: list[dict], tool_context: str) -> AsyncGenerator[str, None]:
    api_key = _groq_api_key()
    if not api_key:
        yield "Server configuration error: GROQ_API_KEY is missing. Add it to .env and restart the backend."
        return

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": ANSWER_SYSTEM_PROMPT}]
    messages.extend(_safe_history(chat_history))
    messages.append(
        {
            "role": "user",
            "content": f"Tool context:\n{tool_context}\n\nUser question:\n{question}",
        }
    )

    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=900,
        temperature=0.2,
        messages=messages,
        stream=True,
    )

    for event in stream:
        token = event.choices[0].delta.content if event.choices else None
        if token:
            yield token


async def route_and_answer(question: str, chat_history: list) -> AsyncGenerator[dict[str, Any], None]:
    api_key = _groq_api_key()
    if not api_key:
        yield {"type": "meta", "tool": "none", "sql": "", "citations": []}
        yield {"type": "token", "text": "Server configuration error: GROQ_API_KEY is missing. Add it to .env and restart the backend."}
        return

    route = _route(question)
    tool = route["tool"]

    if tool == "none":
        yield {"type": "meta", "tool": "none", "sql": "", "citations": []}
        yield {"type": "token", "text": "I don't have that information."}
        return

    rag_results: list[dict] = []
    sql_result: dict | None = None

    if tool in {"rag_search", "both"}:
        rag_results = retrieve(question, top_k=4)

    if tool in {"sql_query", "both"}:
        sql_result = run_sql_query(question, Groq(api_key=api_key))

    citations = [
        {"source": item["source"], "page": item["page"], "score": item["score"]}
        for item in rag_results
    ]
    yield {
        "type": "meta",
        "tool": tool,
        "sql": sql_result.get("sql", "") if sql_result else "",
        "citations": citations,
    }

    if tool in {"rag_search", "both"} and not rag_results and not sql_result:
        yield {"type": "token", "text": "I don't have that information."}
        return

    tool_context = _build_context(rag_results, sql_result)
    async for token in _stream_answer(question, chat_history, tool_context):
        yield {"type": "token", "text": token}
