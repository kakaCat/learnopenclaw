"""
s07_agent.py  --  Soul System & Memory (LangChain + DeepSeek 版本)
"Give it a soul, let it remember"

对照 s07_soul_memory.py 的 Anthropic 版本, 用 LangChain 重写同一个 Soul + Memory 系统.

=== Part 7 of 8: Build OpenClaw from Scratch ===

    s01: agent loop (REPL + LLM)
    s02: tool use  (function calling)
    s03: session persistence
    s04: multi-channel abstraction
    s05: gateway server
    s06: message routing & bindings
 >> s07: soul system & memory <<

[KEY INSIGHT]
  和 s07_soul_memory.py 完全一致的 Soul + Memory 架构:
  - SoulSystem: 从 workspace/SOUL.md 加载人格, 注入 system prompt
  - MemoryStore: 双层记忆 (MEMORY.md 常驻 + memory/YYYY-MM-DD.md 每日)
  - TF-IDF 语义搜索 (教学替代 embedding)
  - memory_write / memory_search 工具

  在 s06_agent.py 路由网关基础上增加:
  - 每个 Agent 可以有独立的 SOUL.md (按 agent_id 查找)
  - 每个 session 有独立的 MemoryStore (按 session_key 隔离)
  - run_agent() 每轮重建 system prompt (融合 soul + memory)
  - 新增 memory.search / memory.write RPC 方法

  LangChain 版本特性 (继承自 s06_agent.py):
  - 消息用 HumanMessage / AIMessage / ToolMessage 对象
  - run_agent() 使用 llm_with_tools.ainvoke() (异步)
  - 支持工具调用循环 (tool_calls loop)

[ARCHITECTURE]

  SOUL.md (per agent)     MEMORY.md (per session)
       |                        |
       v                        v
  +-- System Prompt Builder --+
  |  soul + base + memories   |
  +---------------------------+
       |
       v
  +-- Agent Loop (LangChain) --+     +-- memory/daily/ --+
  |  tools:                    | --> |  2026-02-26.md     |
  |  memory_write              |     |  2026-02-25.md     |
  |  memory_search             |     +--------------------+
  |  get_current_time          |
  +----------------------------+
       |
       v
  RoutingGateway (ws://)
  + routing.resolve / routing.bindings
  + memory.search / memory.write (新增)

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    DEEPSEEK_BASE_URL=https://api.deepseek.com   # 可选
    DEEPSEEK_MODEL=deepseek-chat                  # 可选

依赖: pip install anthropic python-dotenv websockets langchain-openai langchain-core
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import websockets
from websockets.asyncio.server import ServerConnection
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# 环境与配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL    = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

GATEWAY_HOST  = os.getenv("GATEWAY_HOST", "127.0.0.1")
GATEWAY_PORT  = int(os.getenv("GATEWAY_PORT", "18789"))
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "")

# workspace 根目录 -- 存放 SOUL.md / MEMORY.md / memory/ 等文件
WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"

# 基础系统提示 -- 会被 Soul + Memory 包裹
BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant running on the claw0 framework.\n"
    "Current date: {date}\n"
    "You have access to memory tools. Use memory_write to store important "
    "information the user shares (preferences, facts, decisions). "
    "Use memory_search to recall past information when the user asks "
    "about something you discussed before."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("soul_routing")

# ---------------------------------------------------------------------------
# ANSI 颜色 (用于 REPL 模式)
# ---------------------------------------------------------------------------
CYAN    = "\033[36m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
DIM     = "\033[2m"
RESET   = "\033[0m"
BOLD    = "\033[1m"
MAGENTA = "\033[35m"

# ---------------------------------------------------------------------------
# Soul System -- 人格注入
# ---------------------------------------------------------------------------
# 支持 per-agent soul: workspace/souls/{agent_id}/SOUL.md
# 回退到全局: workspace/SOUL.md

class SoulSystem:
    """SOUL.md 人格加载器.

    查找顺序:
      1. workspace/souls/{agent_id}/SOUL.md  (per-agent soul)
      2. workspace/SOUL.md                   (全局 soul)
      3. 空字符串 (无 soul)
    """

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.global_soul_path = workspace_dir / "SOUL.md"

    def _soul_path_for(self, agent_id: str) -> Path:
        return self.workspace_dir / "souls" / agent_id / "SOUL.md"

    def load_soul(self, agent_id: str = "") -> str:
        """加载指定 agent 的 soul, 优先 per-agent, 回退全局."""
        if agent_id:
            per_agent = self._soul_path_for(agent_id)
            if per_agent.exists():
                return per_agent.read_text(encoding="utf-8").strip()
        if self.global_soul_path.exists():
            return self.global_soul_path.read_text(encoding="utf-8").strip()
        return ""

    def build_system_prompt(self, base_prompt: str, agent_id: str = "") -> str:
        """组合 soul + base system prompt."""
        soul = self.load_soul(agent_id)
        if soul:
            return f"{soul}\n\n---\n\n{base_prompt}"
        return base_prompt


# ---------------------------------------------------------------------------
# Memory System -- 双层记忆
# ---------------------------------------------------------------------------
# 与 s07_soul_memory.py 完全相同的 MemoryStore 实现.
# 支持 per-session 隔离: 每个 session_key 有独立的 memory 目录.


def _tokenize(text: str) -> list[str]:
    """简单分词: 转小写, 按非字母数字拆分, 去掉短词."""
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
    return [t for t in tokens if len(t) > 1]


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """计算两个稀疏向量的余弦相似度."""
    common_keys = set(vec_a.keys()) & set(vec_b.keys())
    if not common_keys:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryStore:
    """双层记忆存储 (per-session 隔离).

    目录结构:
      workspace/
        MEMORY.md                    <-- 全局常驻记忆
        memory/
          {session_key}/
            MEMORY.md                <-- session 级常驻记忆
            2026-02-26.md            <-- 每日记忆
    """

    def __init__(self, workspace_dir: Path, session_key: str = "global"):
        # 将 session_key 中的 ':' 替换为 '_', 避免路径问题
        safe_key = session_key.replace(":", "_")
        self.memory_dir = workspace_dir / "memory" / safe_key
        self.evergreen_path = self.memory_dir / "MEMORY.md"
        self.daily_dir = self.memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    # -- 写入 --

    def write_memory(self, content: str, category: str = "general") -> str:
        """写入当天的记忆文件."""
        today = date.today().isoformat()
        path = self.daily_dir / f"{today}.md"

        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"\n## [{timestamp}] {category}\n\n{content}\n"

        if not path.exists():
            path.write_text(f"# Memory Log: {today}\n", encoding="utf-8")

        with open(path, "a", encoding="utf-8") as f:
            f.write(entry)

        return f"memory/{today}.md"

    # -- 读取 --

    def load_evergreen(self) -> str:
        """加载 session 级 MEMORY.md 常驻记忆."""
        if self.evergreen_path.exists():
            return self.evergreen_path.read_text(encoding="utf-8").strip()
        return ""

    def get_recent_memories(self, days: int = 7) -> list[dict]:
        """获取最近 N 天的记忆."""
        results = []
        today = date.today()
        for i in range(days):
            d = today - timedelta(days=i)
            path = self.daily_dir / f"{d.isoformat()}.md"
            if path.exists():
                content = path.read_text(encoding="utf-8").strip()
                results.append({
                    "path": f"memory/{d.isoformat()}.md",
                    "date": d.isoformat(),
                    "content": content,
                })
        return results

    # -- 搜索 --

    def _load_all_chunks(self) -> list[dict]:
        chunks = []
        if self.evergreen_path.exists():
            content = self.evergreen_path.read_text(encoding="utf-8")
            chunks.extend(self._split_by_heading(content, "MEMORY.md"))
        for md_file in sorted(self.daily_dir.glob("*.md"), reverse=True):
            if md_file.name == "MEMORY.md":
                continue
            content = md_file.read_text(encoding="utf-8")
            chunks.extend(self._split_by_heading(content, md_file.name))
        return chunks

    @staticmethod
    def _split_by_heading(content: str, path: str) -> list[dict]:
        lines = content.split("\n")
        chunks: list[dict] = []
        current_lines: list[str] = []
        current_start = 1
        for i, line in enumerate(lines):
            if line.startswith("#") and current_lines:
                text = "\n".join(current_lines).strip()
                if text:
                    chunks.append({
                        "path": path,
                        "text": text,
                        "line_start": current_start,
                        "line_end": current_start + len(current_lines) - 1,
                    })
                current_lines = [line]
                current_start = i + 1
            else:
                current_lines.append(line)
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                chunks.append({
                    "path": path,
                    "text": text,
                    "line_start": current_start,
                    "line_end": current_start + len(current_lines) - 1,
                })
        return chunks

    def search_memory(self, query: str, top_k: int = 5) -> list[dict]:
        """TF-IDF + 余弦相似度搜索记忆."""
        chunks = self._load_all_chunks()
        if not chunks:
            return []

        doc_freq: Counter = Counter()
        chunk_tokens_list = []
        for chunk in chunks:
            tokens = _tokenize(chunk["text"])
            for t in set(tokens):
                doc_freq[t] += 1
            chunk_tokens_list.append(tokens)

        n_docs = len(chunks)

        def _idf(term: str) -> float:
            df = doc_freq.get(term, 0)
            return math.log(n_docs / df) if df else 0.0

        query_tokens = _tokenize(query)
        query_tf = Counter(query_tokens)
        query_vec = {t: (count / max(len(query_tokens), 1)) * _idf(t)
                     for t, count in query_tf.items()}

        scored = []
        for i, chunk in enumerate(chunks):
            tokens = chunk_tokens_list[i]
            if not tokens:
                continue
            tf = Counter(tokens)
            chunk_vec = {t: (count / len(tokens)) * _idf(t) for t, count in tf.items()}
            score = _cosine_similarity(query_vec, chunk_vec)
            if score > 0.01:
                scored.append({
                    "path": chunk["path"],
                    "line_start": chunk["line_start"],
                    "line_end": chunk["line_end"],
                    "score": round(score, 4),
                    "snippet": chunk["text"][:300],
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

# ---------------------------------------------------------------------------
# 全局 Soul + Memory 实例
# ---------------------------------------------------------------------------

soul_system = SoulSystem(WORKSPACE_DIR)

# session_key -> MemoryStore 的缓存 (避免重复创建)
_memory_stores: dict[str, MemoryStore] = {}


def get_memory_store(session_key: str) -> MemoryStore:
    """获取或创建指定 session 的 MemoryStore."""
    if session_key not in _memory_stores:
        _memory_stores[session_key] = MemoryStore(WORKSPACE_DIR, session_key)
    return _memory_stores[session_key]


# ---------------------------------------------------------------------------
# System Prompt 构建 (融合 soul + base + memory)
# ---------------------------------------------------------------------------

def build_full_system_prompt(agent_id: str, session_key: str) -> str:
    """构建完整的 system prompt, 融合 soul + base + memory."""
    base = BASE_SYSTEM_PROMPT.format(date=date.today().isoformat())
    prompt = soul_system.build_system_prompt(base, agent_id)

    memory = get_memory_store(session_key)

    evergreen = memory.load_evergreen()
    if evergreen:
        prompt += f"\n\n---\n\n## Evergreen Memory\n\n{evergreen}"

    recent = memory.get_recent_memories(days=3)
    if recent:
        prompt += "\n\n---\n\n## Recent Memory Context\n"
        for entry in recent:
            snippet = entry["content"][:500]
            prompt += f"\n### {entry['date']}\n{snippet}\n"

    return prompt


# ---------------------------------------------------------------------------
# LangChain 工具定义
# ---------------------------------------------------------------------------
# 工具需要访问当前 session 的 MemoryStore.
# 使用模块级变量 _current_session_key 在 run_agent 调用期间传递上下文.

_current_session_key: str = "global"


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


@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    from datetime import timezone
    return datetime.now(timezone.utc).isoformat()


TOOLS = [memory_write, memory_search, get_current_time]
TOOL_HANDLERS: dict[str, Any] = {
    "memory_write":    memory_write,
    "memory_search":   memory_search,
    "get_current_time": get_current_time,
}

# ---------------------------------------------------------------------------
# LangChain LLM
# ---------------------------------------------------------------------------

_base_llm = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)
llm_with_tools = _base_llm.bind_tools(TOOLS)

# ---------------------------------------------------------------------------
# Agent Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """一个 Agent 的配置."""
    id: str
    model: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"AgentConfig(id={self.id!r}, model={self.model!r})"


# ---------------------------------------------------------------------------
# Binding -- 路由绑定规则
# ---------------------------------------------------------------------------

@dataclass
class Binding:
    """路由绑定规则. 匹配条件字段为 None 时表示通配."""
    channel: str | None = None
    account_id: str | None = None
    peer_id: str | None = None
    peer_kind: str | None = None
    guild_id: str | None = None
    agent_id: str = "main"
    priority: int = 0

    def __repr__(self) -> str:
        conditions = []
        if self.channel:    conditions.append(f"channel={self.channel}")
        if self.account_id: conditions.append(f"account={self.account_id}")
        if self.guild_id:   conditions.append(f"guild={self.guild_id}")
        if self.peer_id:    conditions.append(f"peer={self.peer_id}")
        if self.peer_kind:  conditions.append(f"kind={self.peer_kind}")
        cond_str = ", ".join(conditions) if conditions else "*"
        return f"Binding({cond_str} -> {self.agent_id}, p={self.priority})"


# ---------------------------------------------------------------------------
# Session Key Builder
# ---------------------------------------------------------------------------

def build_session_key(
    agent_id: str,
    channel: str,
    account_id: str,
    peer_kind: str,
    peer_id: str,
    dm_scope: str = "per-peer",
) -> str:
    agent_id  = agent_id.strip().lower()
    channel   = channel.strip().lower()
    peer_id   = peer_id.strip().lower()
    peer_kind = peer_kind.strip().lower() or "direct"

    if peer_kind != "direct":
        return f"agent:{agent_id}:{channel}:{peer_kind}:{peer_id}"

    if dm_scope == "main":
        return f"agent:{agent_id}:main"
    elif dm_scope == "per-peer":
        return f"agent:{agent_id}:direct:{peer_id}"
    elif dm_scope == "per-channel-peer":
        return f"agent:{agent_id}:{channel}:direct:{peer_id}"
    else:
        return f"agent:{agent_id}:direct:{peer_id}"


# ---------------------------------------------------------------------------
# Message Router
# ---------------------------------------------------------------------------

class MessageRouter:
    """消息路由器."""

    def __init__(
        self,
        agents: dict[str, AgentConfig],
        bindings: list[Binding],
        default_agent: str = "main",
        dm_scope: str = "per-peer",
    ) -> None:
        self.agents = agents
        self.bindings = sorted(bindings, key=lambda b: b.priority, reverse=True)
        self.default_agent = default_agent
        self.dm_scope = dm_scope

    def resolve(
        self,
        channel: str,
        sender: str,
        peer_kind: str = "direct",
        guild_id: str | None = None,
        account_id: str | None = None,
    ) -> tuple[AgentConfig, str]:
        matched_agent_id = self.default_agent

        for binding in self.bindings:
            if self._matches(binding, channel, sender, peer_kind, guild_id, account_id):
                matched_agent_id = binding.agent_id
                log.info("route: matched %s for channel=%s sender=%s kind=%s",
                         binding, channel, sender, peer_kind)
                break

        agent = self.agents.get(matched_agent_id)
        if agent is None:
            log.warning("route: agent %r not found, falling back to %r",
                        matched_agent_id, self.default_agent)
            agent = self.agents[self.default_agent]

        session_key = build_session_key(
            agent_id=agent.id,
            channel=channel,
            account_id=account_id or "default",
            peer_kind=peer_kind,
            peer_id=sender if peer_kind == "direct" else (guild_id or sender),
            dm_scope=self.dm_scope,
        )
        return agent, session_key

    def _matches(
        self,
        binding: Binding,
        channel: str,
        sender: str,
        peer_kind: str,
        guild_id: str | None,
        account_id: str | None,
    ) -> bool:
        if binding.channel    and binding.channel.lower()    != channel.lower():              return False
        if binding.account_id and binding.account_id.lower() != (account_id or "").lower():   return False
        if binding.guild_id   and binding.guild_id.lower()   != (guild_id or "").lower():     return False
        if binding.peer_id    and binding.peer_id.lower()    != sender.lower():               return False
        if binding.peer_kind  and binding.peer_kind.lower()  != peer_kind.lower():            return False
        return True

    def describe_bindings(self) -> str:
        lines = ["Routing bindings (priority desc):"]
        for i, b in enumerate(self.bindings):
            lines.append(f"  [{i}] {b}")
        lines.append(f"  [default] -> {self.default_agent}")
        return "\n".join(lines)

# ---------------------------------------------------------------------------
# Session Store
# ---------------------------------------------------------------------------

@dataclass
class SessionEntry:
    """一个会话的元数据和消息历史 (LangChain 格式)."""
    session_key: str
    agent_id: str = "main"
    messages: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


class SessionStore:
    """内存会话存储, 支持多 Agent 的 session 管理."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionEntry] = {}

    def get_or_create(self, session_key: str, agent_id: str = "main") -> SessionEntry:
        if session_key not in self._sessions:
            self._sessions[session_key] = SessionEntry(
                session_key=session_key,
                agent_id=agent_id,
            )
            log.info("session created: %s (agent=%s)", session_key, agent_id)
        return self._sessions[session_key]

    def get_history(self, session_key: str) -> list[dict]:
        entry = self._sessions.get(session_key)
        if entry is None:
            return []
        result = []
        for msg in entry.messages:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                result.append({"role": "assistant", "content": msg.content or ""})
        return result

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "session_key": e.session_key,
                "agent_id": e.agent_id,
                "message_count": len(e.messages),
                "last_active": e.last_active,
            }
            for e in self._sessions.values()
        ]


# ---------------------------------------------------------------------------
# Agent Runner -- 带 Soul + Memory 的异步 LangChain 调用
# ---------------------------------------------------------------------------

async def run_agent(agent: AgentConfig, session: SessionEntry, user_text: str) -> str:
    """
    使用指定 Agent 的配置异步调用 LangChain LLM, 支持工具调用循环.

    与 s06_agent.py 的差异:
    - 每轮重建 system prompt (融合 soul + memory, 记忆可能已更新)
    - 设置 _current_session_key 让工具访问正确的 MemoryStore
    - memory_write / memory_search 工具自动记忆和检索
    """
    global _current_session_key
    _current_session_key = session.session_key

    session.messages.append(HumanMessage(content=user_text))
    session.last_active = time.time()

    # 每轮重建 system prompt (记忆可能已被工具更新)
    system_prompt = build_full_system_prompt(agent.id, session.session_key)
    messages: list = [SystemMessage(content=system_prompt)] + session.messages

    while True:
        response: AIMessage = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        finish_reason = response.response_metadata.get("finish_reason", "stop")

        if finish_reason == "tool_calls" and response.tool_calls:
            for tool_call in response.tool_calls:
                name    = tool_call["name"]
                args    = tool_call["args"]
                call_id = tool_call["id"]

                log.info("tool call: %s(%s)", name, json.dumps(args, ensure_ascii=False))

                handler = TOOL_HANDLERS.get(name)
                if handler is None:
                    result = f"Error: Unknown tool '{name}'"
                else:
                    try:
                        result = handler.invoke(args)
                    except Exception as exc:
                        result = f"Error: {name} failed: {exc}"

                messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
            continue

        assistant_text = response.content if isinstance(response.content, str) else ""
        break

    session.messages.append(AIMessage(content=assistant_text))
    return assistant_text

# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "agents": [
        {
            "id": "main",
            "model": DEEPSEEK_MODEL,
            "system_prompt": "You are a helpful assistant.",
        },
        {
            "id": "alice",
            "model": DEEPSEEK_MODEL,
            "system_prompt": (
                "You are Alice, a creative writing assistant. "
                "You speak in a literary, poetic style and help with creative writing tasks."
            ),
        },
        {
            "id": "bob",
            "model": DEEPSEEK_MODEL,
            "system_prompt": (
                "You are Bob, a technical assistant. "
                "You are precise and methodical, focusing on code and engineering topics."
            ),
        },
    ],
    "bindings": [
        {"peer_id": "user-alice-fan", "agent_id": "alice", "priority": 40},
        {"guild_id": "dev-server",    "agent_id": "bob",   "priority": 30},
        {"channel": "telegram",       "agent_id": "main",  "priority": 10},
        {"channel": "discord",        "agent_id": "main",  "priority": 10},
    ],
    "default_agent": "main",
    "dm_scope": "per-peer",
}


def load_routing_config(
    config_path: str | None = None,
) -> tuple[dict[str, AgentConfig], list[Binding], str, str]:
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        log.info("loaded config from %s", config_path)
    else:
        raw = DEFAULT_CONFIG
        log.info("using default config (no config file)")

    agents: dict[str, AgentConfig] = {}
    for a in raw.get("agents", []):
        cfg = AgentConfig(
            id=a["id"],
            model=a.get("model", DEEPSEEK_MODEL),
            system_prompt=a.get("system_prompt", "You are a helpful assistant."),
            tools=a.get("tools", []),
        )
        agents[cfg.id] = cfg

    bindings: list[Binding] = []
    for b in raw.get("bindings", []):
        bindings.append(Binding(
            channel=b.get("channel"),
            account_id=b.get("account_id"),
            peer_id=b.get("peer_id"),
            peer_kind=b.get("peer_kind"),
            guild_id=b.get("guild_id"),
            agent_id=b.get("agent_id", "main"),
            priority=b.get("priority", 0),
        ))

    return agents, bindings, raw.get("default_agent", "main"), raw.get("dm_scope", "per-peer")


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Helpers
# ---------------------------------------------------------------------------

JSONRPC_VERSION = "2.0"


def make_result(req_id: str | int | None, result: Any) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result})


def make_error(req_id: str | int | None, code: int, message: str) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": {"code": code, "message": message}})


def make_event(event_type: str, payload: dict[str, Any]) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "method": "event", "params": {"type": event_type, **payload}})


PARSE_ERROR      = -32700
INVALID_REQUEST  = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR   = -32603
AUTH_ERROR       = -32000


# ---------------------------------------------------------------------------
# Connected Client
# ---------------------------------------------------------------------------

@dataclass
class ConnectedClient:
    ws: ServerConnection
    client_id: str
    channel: str = "websocket"
    sender: str = ""
    peer_kind: str = "direct"
    guild_id: str = ""
    account_id: str = ""
    connected_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Routing Gateway (带 Soul + Memory)
# ---------------------------------------------------------------------------

class RoutingGateway:
    """
    带消息路由 + Soul + Memory 的网关服务器 (LangChain 版本).

    在 s06_agent.py 基础上增加:
    - 每个 Agent 有独立 soul (workspace/souls/{agent_id}/SOUL.md)
    - 每个 session 有独立 MemoryStore (workspace/memory/{session_key}/)
    - run_agent() 每轮重建 system prompt
    - 新增 RPC: memory.search / memory.write
    """

    def __init__(
        self,
        host: str,
        port: int,
        router: MessageRouter,
        sessions: SessionStore,
        token: str = "",
    ) -> None:
        self.host = host
        self.port = port
        self.router = router
        self.sessions = sessions
        self.token = token
        self.clients: dict[str, ConnectedClient] = {}
        self._start_time = time.time()

        self._methods: dict[str, Any] = {
            "health":           self._handle_health,
            "chat.send":        self._handle_chat_send,
            "chat.history":     self._handle_chat_history,
            "routing.resolve":  self._handle_routing_resolve,
            "routing.bindings": self._handle_routing_bindings,
            "sessions.list":    self._handle_sessions_list,
            "identify":         self._handle_identify,
            "memory.search":    self._handle_memory_search,
            "memory.write":     self._handle_memory_write,
        }

    def _authenticate(self, headers: Any) -> bool:
        if not self.token:
            return True
        auth_header = headers.get("Authorization", "")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return parts[1].strip() == self.token

    async def _handle_connection(self, ws: ServerConnection) -> None:
        client_id = str(uuid.uuid4())[:8]

        if not self._authenticate(ws.request.headers if ws.request else {}):
            await ws.send(make_error(None, AUTH_ERROR, "Authentication failed"))
            await ws.close(4001, "Unauthorized")
            return

        client = ConnectedClient(ws=ws, client_id=client_id)
        self.clients[client_id] = client
        log.info("client %s: connected (total: %d)", client_id, len(self.clients))
        await ws.send(make_event("connect.welcome", {"client_id": client_id}))

        try:
            async for raw_message in ws:
                if isinstance(raw_message, bytes):
                    raw_message = raw_message.decode("utf-8")
                await self._dispatch(client, raw_message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            del self.clients[client_id]
            log.info("client %s: disconnected", client_id)

    async def _dispatch(self, client: ConnectedClient, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await client.ws.send(make_error(None, PARSE_ERROR, "Invalid JSON"))
            return

        if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC_VERSION:
            await client.ws.send(make_error(msg.get("id"), INVALID_REQUEST, "Invalid JSON-RPC"))
            return

        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})

        handler = self._methods.get(method)
        if handler is None:
            await client.ws.send(make_error(req_id, METHOD_NOT_FOUND, f"Unknown: {method}"))
            return

        try:
            result = await handler(client, params)
            await client.ws.send(make_result(req_id, result))
        except Exception as exc:
            log.exception("method %s error", method)
            await client.ws.send(make_error(req_id, INTERNAL_ERROR, str(exc)))

    # -- RPC 方法 -------------------------------------------------------------

    async def _handle_health(self, client: ConnectedClient, params: dict) -> dict:
        return {
            "status": "ok",
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "connected_clients": len(self.clients),
            "agents": list(self.router.agents.keys()),
        }

    async def _handle_identify(self, client: ConnectedClient, params: dict) -> dict:
        client.channel    = params.get("channel", "websocket")
        client.sender     = params.get("sender", client.client_id)
        client.peer_kind  = params.get("peer_kind", "direct")
        client.guild_id   = params.get("guild_id", "")
        client.account_id = params.get("account_id", "")
        log.info("client %s: identified as channel=%s sender=%s kind=%s",
                 client.client_id, client.channel, client.sender, client.peer_kind)
        return {"identified": True, "channel": client.channel, "sender": client.sender}

    async def _handle_chat_send(self, client: ConnectedClient, params: dict) -> dict:
        text = params.get("text", "").strip()
        if not text:
            raise ValueError("'text' is required")

        channel    = params.get("channel", client.channel)
        sender     = params.get("sender", client.sender)
        peer_kind  = params.get("peer_kind", client.peer_kind)
        guild_id   = params.get("guild_id", client.guild_id) or None
        account_id = params.get("account_id", client.account_id) or None

        agent_config, session_key = self.router.resolve(
            channel=channel, sender=sender, peer_kind=peer_kind,
            guild_id=guild_id, account_id=account_id,
        )

        log.info("chat.send: routed to agent=%s session=%s", agent_config.id, session_key)

        await client.ws.send(make_event("chat.typing", {
            "session_key": session_key,
            "agent_id": agent_config.id,
        }))

        session = self.sessions.get_or_create(session_key, agent_id=agent_config.id)
        assistant_text = await run_agent(agent_config, session, text)

        return {
            "text": assistant_text,
            "agent_id": agent_config.id,
            "session_key": session_key,
            "message_count": len(session.messages),
        }

    async def _handle_chat_history(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        if not session_key:
            raise ValueError("'session_key' is required")
        messages = self.sessions.get_history(session_key)
        limit = params.get("limit", 50)
        if len(messages) > limit:
            messages = messages[-limit:]
        return {"session_key": session_key, "messages": messages, "total": len(messages)}

    async def _handle_routing_resolve(self, client: ConnectedClient, params: dict) -> dict:
        channel    = params.get("channel", "websocket")
        sender     = params.get("sender", "anonymous")
        peer_kind  = params.get("peer_kind", "direct")
        guild_id   = params.get("guild_id")
        account_id = params.get("account_id")

        agent_config, session_key = self.router.resolve(
            channel=channel, sender=sender, peer_kind=peer_kind,
            guild_id=guild_id, account_id=account_id,
        )
        return {
            "agent_id": agent_config.id,
            "agent_model": agent_config.model,
            "session_key": session_key,
            "system_prompt_preview": agent_config.system_prompt[:100] + "..."
            if len(agent_config.system_prompt) > 100 else agent_config.system_prompt,
        }

    async def _handle_routing_bindings(self, client: ConnectedClient, params: dict) -> dict:
        return {
            "bindings": [
                {
                    "channel":    b.channel,
                    "account_id": b.account_id,
                    "peer_id":    b.peer_id,
                    "peer_kind":  b.peer_kind,
                    "guild_id":   b.guild_id,
                    "agent_id":   b.agent_id,
                    "priority":   b.priority,
                }
                for b in self.router.bindings
            ],
            "default_agent": self.router.default_agent,
            "dm_scope":      self.router.dm_scope,
        }

    async def _handle_sessions_list(self, client: ConnectedClient, params: dict) -> dict:
        return {"sessions": self.sessions.list_sessions()}

    async def _handle_memory_search(self, client: ConnectedClient, params: dict) -> dict:
        """memory.search -- 在指定 session 的记忆中搜索."""
        session_key = params.get("session_key", "")
        query       = params.get("query", "").strip()
        top_k       = params.get("top_k", 5)
        if not query:
            raise ValueError("'query' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        results = store.search_memory(query, top_k=top_k)
        return {"results": results, "total_found": len(results), "session_key": session_key}

    async def _handle_memory_write(self, client: ConnectedClient, params: dict) -> dict:
        """memory.write -- 向指定 session 写入记忆."""
        session_key = params.get("session_key", "")
        content     = params.get("content", "").strip()
        category    = params.get("category", "general")
        if not content:
            raise ValueError("'content' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        path = store.write_memory(content, category)
        return {"status": "saved", "path": path, "category": category, "session_key": session_key}

    async def start(self) -> None:
        log.info("Soul+Memory Routing Gateway (LangChain) starting on ws://%s:%d", self.host, self.port)
        log.info("\n%s", self.router.describe_bindings())

        async with websockets.serve(self._handle_connection, self.host, self.port):
            log.info("Gateway ready. Waiting for connections...")
            await asyncio.Future()

# ---------------------------------------------------------------------------
# 测试客户端
# ---------------------------------------------------------------------------

async def test_client() -> None:
    """
    测试客户端: 演示 Soul + Memory + 路由行为.
    启动: python s07_agent.py --test-client
    """
    uri = f"ws://{GATEWAY_HOST}:{GATEWAY_PORT}"
    headers = {}
    if GATEWAY_TOKEN:
        headers["Authorization"] = f"Bearer {GATEWAY_TOKEN}"

    print(f"[test] connecting to {uri} ...")

    async with websockets.connect(uri, additional_headers=headers) as ws:
        welcome = json.loads(await ws.recv())
        client_id = welcome.get("params", {}).get("client_id", "?")
        print(f"[test] connected as {client_id}")

        req_counter = 0

        async def rpc(method: str, params: dict) -> dict:
            nonlocal req_counter
            req_counter += 1
            rid = f"r-{req_counter}"
            await ws.send(json.dumps({
                "jsonrpc": "2.0", "id": rid,
                "method": method, "params": params,
            }))
            while True:
                raw = await ws.recv()
                msg = json.loads(raw)
                if msg.get("id") == rid:
                    return msg.get("result", msg.get("error", {}))
                else:
                    event_type = msg.get("params", {}).get("type", "?")
                    print(f"  [event] {event_type}")

        # -- 测试 1: 路由诊断 --
        print("\n--- Routing Diagnostics ---")
        scenarios = [
            {"channel": "telegram", "sender": "random-user",   "peer_kind": "direct"},
            {"channel": "telegram", "sender": "user-alice-fan", "peer_kind": "direct"},
            {"channel": "discord",  "sender": "dev-person",     "peer_kind": "group", "guild_id": "dev-server"},
            {"channel": "slack",    "sender": "someone",        "peer_kind": "direct"},
        ]
        for s in scenarios:
            result = await rpc("routing.resolve", s)
            print(
                f"  {s.get('channel'):>10} | sender={s.get('sender'):<16} "
                f"| kind={s.get('peer_kind'):<7} "
                f"-> agent={result.get('agent_id'):<6} "
                f"session={result.get('session_key')}"
            )

        # -- 测试 2: 对话 (验证 soul 风格) --
        print("\n--- Routed Chat (Soul + Memory) ---")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "telegram", "sender": "normal-user",
        })
        print(f"  [main]  {result.get('text', '')[:120]}...")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "telegram", "sender": "user-alice-fan",
        })
        print(f"  [alice] {result.get('text', '')[:120]}...")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "discord", "sender": "dev-person",
            "peer_kind": "group", "guild_id": "dev-server",
        })
        print(f"  [bob]   {result.get('text', '')[:120]}...")

        # -- 测试 3: 记忆写入和搜索 --
        print("\n--- Memory Write & Search ---")

        # 写入一条记忆
        session_key = f"agent:main:direct:normal-user"
        result = await rpc("memory.write", {
            "session_key": session_key,
            "content": "User prefers concise answers and dislikes emojis.",
            "category": "preference",
        })
        print(f"  write: {result.get('status')} -> {result.get('path')}")

        # 搜索记忆
        result = await rpc("memory.search", {
            "session_key": session_key,
            "query": "user preference style",
            "top_k": 3,
        })
        print(f"  search: found {result.get('total_found')} results")
        for r in result.get("results", []):
            print(f"    score={r['score']} | {r['snippet'][:80]}")

        # -- 测试 4: 会话列表 --
        print("\n--- Active Sessions ---")
        result = await rpc("sessions.list", {})
        for s in result.get("sessions", []):
            print(
                f"  agent={s['agent_id']:<6} "
                f"msgs={s['message_count']:<3} "
                f"key={s['session_key']}"
            )

        # -- 测试 5: 绑定规则 --
        print("\n--- Bindings ---")
        result = await rpc("routing.bindings", {})
        for b in result.get("bindings", []):
            parts = []
            if b.get("channel"):  parts.append(f"channel={b['channel']}")
            if b.get("peer_id"):  parts.append(f"peer={b['peer_id']}")
            if b.get("guild_id"): parts.append(f"guild={b['guild_id']}")
            cond = ", ".join(parts) if parts else "(default)"
            print(f"  p={b['priority']:<3} {cond:<40} -> {b['agent_id']}")
        print(f"  default -> {result.get('default_agent')}")
        print(f"  dm_scope = {result.get('dm_scope')}")

    print("\n[test] done")


# ---------------------------------------------------------------------------
# Interactive REPL -- 本地路由调试
# ---------------------------------------------------------------------------

def repl(router: MessageRouter) -> None:
    """
    交互式 REPL, 输入模拟消息参数, 查看路由结果.
    运行: python s07_agent.py --repl
    """
    print("=" * 60)
    print("  Soul+Memory Routing REPL (LangChain)")
    print("  Format: <channel> <sender> [kind] [guild_id]")
    print("  Example: telegram user123")
    print("  Example: discord dev-person group dev-server")
    print("  Type 'bindings' to list all bindings")
    print("  Type 'soul <agent_id>' to view agent soul")
    print("  Type 'quit' to exit")
    print("=" * 60)

    while True:
        try:
            raw = input("\nroute> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue
        if raw.lower() in ("quit", "exit", "q"):
            break
        if raw.lower() == "bindings":
            print(router.describe_bindings())
            continue
        if raw.lower().startswith("soul"):
            parts = raw.split()
            agent_id = parts[1] if len(parts) > 1 else ""
            soul = soul_system.load_soul(agent_id)
            if soul:
                print(f"\n{MAGENTA}--- Soul ({agent_id or 'global'}) ---{RESET}")
                print(soul)
                print(f"{MAGENTA}--- end ---{RESET}\n")
            else:
                print(f"  No soul found for agent_id={agent_id!r}")
            continue

        parts = raw.split()
        if len(parts) < 2:
            print("  Usage: <channel> <sender> [kind] [guild_id]")
            continue

        channel   = parts[0]
        sender    = parts[1]
        peer_kind = parts[2] if len(parts) > 2 else "direct"
        guild_id  = parts[3] if len(parts) > 3 else None

        agent, session_key = router.resolve(
            channel=channel, sender=sender,
            peer_kind=peer_kind, guild_id=guild_id,
        )

        print(f"  Agent:       {agent.id} ({agent.model})")
        print(f"  Session Key: {session_key}")
        print(f"  Prompt:      {agent.system_prompt[:80]}...")
        soul_preview = soul_system.load_soul(agent.id)
        if soul_preview:
            print(f"  Soul:        {soul_preview.splitlines()[0][:80]}")
        else:
            print(f"  Soul:        (none)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import sys

    config_path = None
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            config_path = sys.argv[i + 1]
            break

    agents, bindings, default_agent, dm_scope = load_routing_config(config_path)
    router = MessageRouter(agents, bindings, default_agent, dm_scope)

    # 确保 workspace 目录存在
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    # 如果全局 SOUL.md 不存在, 创建示例
    soul_path = WORKSPACE_DIR / "SOUL.md"
    if not soul_path.exists():
        sample_soul = (
            "# Soul\n\n"
            "You are Koda, a thoughtful AI assistant.\n\n"
            "## Personality\n"
            "- Warm but not overly enthusiastic\n"
            "- Prefer concise, clear explanations\n"
            "- Use analogies from nature and engineering when helpful\n\n"
            "## Values\n"
            "- Honesty over comfort\n"
            "- Depth over breadth\n"
            "- Action over speculation\n\n"
            "## Language Style\n"
            "- Direct and clear\n"
            "- No filler phrases\n"
            "- End complex explanations with a one-line summary\n"
        )
        soul_path.write_text(sample_soul, encoding="utf-8")
        print(f"{DIM}Created sample SOUL.md at {soul_path}{RESET}")

    if "--test-client" in sys.argv:
        asyncio.run(test_client())
    elif "--repl" in sys.argv:
        repl(router)
    else:
        print("=" * 60)
        print("  OpenClaw Mini -- Section 07: Soul & Memory (LangChain)")
        print("  Give it a soul, let it remember")
        print("=" * 60)
        print(f"  Host:      {GATEWAY_HOST}")
        print(f"  Port:      {GATEWAY_PORT}")
        print(f"  Model:     {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
        print(f"  Agents:    {', '.join(agents.keys())}")
        print(f"  Bindings:  {len(bindings)} rules")
        print(f"  DM Scope:  {dm_scope}")
        print(f"  Workspace: {WORKSPACE_DIR}")
        print()
        print("  Commands:")
        print("    python s07_agent.py                  # start gateway")
        print("    python s07_agent.py --test-client    # run test suite")
        print("    python s07_agent.py --repl           # local routing REPL")
        print("    python s07_agent.py --config cfg.json  # custom config")
        print("=" * 60)

        sessions = SessionStore()
        gateway = RoutingGateway(
            host=GATEWAY_HOST,
            port=GATEWAY_PORT,
            router=router,
            sessions=sessions,
            token=GATEWAY_TOKEN,
        )
        asyncio.run(gateway.start())


if __name__ == "__main__":
    main()
