"""
app/tools/memory_tools.py — Memory 工具 (memory_write + memory_search)

对应 s07_soul_memory.py 中的 TOOLS / TOOL_HANDLERS.

工具通过模块级变量 _current_session_key 访问当前 session 的 MemoryStore.
在 ChatAgent.asend() / send() 调用前设置该变量.
"""

from __future__ import annotations

import json

from langchain_core.tools import tool

from app.memory.store import get_memory_store

# 当前 session key — 由 ChatAgent 在每次调用前设置
_current_session_key: str = "global"


def set_session_key(session_key: str) -> None:
    """由 ChatAgent 在调用 LLM 前设置, 让工具访问正确的 MemoryStore."""
    global _current_session_key
    _current_session_key = session_key


@tool
def memory_write(content: str, category: str = "general") -> str:
    """Write a memory to persistent storage. Use this to remember important
    information the user shares: preferences, facts, decisions, names, dates.
    Each memory is timestamped and categorized."""
    store = get_memory_store(_current_session_key)
    path = store.write_memory(content, category)
    return json.dumps({"status": "saved", "path": path, "category": category})


@tool
def memory_search(query: str, top_k: int = 5) -> str:
    """Search through stored memories using keyword matching.
    Use this before answering questions about prior conversations,
    user preferences, past decisions, or any previously discussed topics.
    Returns relevant memory snippets with source paths and relevance scores."""
    store = get_memory_store(_current_session_key)
    results = store.search_memory(query, top_k=top_k)
    return json.dumps({"results": results, "total_found": len(results)})


MEMORY_TOOLS = [memory_write, memory_search]
