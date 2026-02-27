"""
s08_agent.py  --  Heartbeat & Proactive Behavior (LangChain + DeepSeek 版本)
"不只是回应, 而是主动关注"

在 s07_agent.py 基础上增加心跳系统:
  - HeartbeatRunner: 后台线程, 定期检查 HEARTBEAT.md 指令
  - 6步 should_run 检查链
  - HEARTBEAT_OK 静默信号
  - SHA-256 去重 (24小时窗口)
  - Lane 互斥: 心跳非阻塞, 用户消息阻塞, 用户永远优先

=== Part 8 of 8: Build OpenClaw from Scratch ===

    s01: agent loop        s05: gateway server
    s02: tool use          s06: message routing
    s03: session           s07: soul & memory
    s04: multi-channel  >> s08: heartbeat <<

[ARCHITECTURE]

  HEARTBEAT.md    SOUL.md (per agent)    MEMORY.md (per session)
       |                 |                       |
       v                 v                       v
  HeartbeatRunner  +-- System Prompt Builder --+
  (background)     |  soul + base + memories   |
       |           +---------------------------+
       v                       |
  6-step check                 v
  HEARTBEAT_OK?     +-- Agent Loop (LangChain) --+
  SHA-256 dedup?    |  memory_write / search     |
       |            +----------------------------+
       v                       |
  Output to user        RoutingGateway (ws://)

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    HEARTBEAT_INTERVAL=60   # 可选, 默认60秒
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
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

# 心跳配置
HEARTBEAT_INTERVAL   = int(os.getenv("HEARTBEAT_INTERVAL", "60"))  # 心跳间隔(秒)
DEDUP_WINDOW_SECONDS = 86400                                         # 去重窗口(24小时)
ACTIVE_HOURS         = (9, 22)                                       # 活跃时段 09:00-22:00
HEARTBEAT_OK_TOKEN   = "HEARTBEAT_OK"

# workspace 根目录
WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"

# 基础系统提示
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
log = logging.getLogger("heartbeat_routing")

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN    = "\033[36m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
DIM     = "\033[2m"
RESET   = "\033[0m"
BOLD    = "\033[1m"
MAGENTA = "\033[35m"
RED     = "\033[31m"

# ---------------------------------------------------------------------------
# Soul System
# ---------------------------------------------------------------------------

class SoulSystem:
    """SOUL.md 人格加载器. 支持 per-agent soul, 回退全局."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.global_soul_path = workspace_dir / "SOUL.md"

    def _soul_path_for(self, agent_id: str) -> Path:
        return self.workspace_dir / "souls" / agent_id / "SOUL.md"

    def load_soul(self, agent_id: str = "") -> str:
        if agent_id:
            per_agent = self._soul_path_for(agent_id)
            if per_agent.exists():
                return per_agent.read_text(encoding="utf-8").strip()
        if self.global_soul_path.exists():
            return self.global_soul_path.read_text(encoding="utf-8").strip()
        return ""

    def build_system_prompt(self, base_prompt: str, agent_id: str = "") -> str:
        soul = self.load_soul(agent_id)
        if soul:
            return f"{soul}\n\n---\n\n{base_prompt}"
        return base_prompt


# ---------------------------------------------------------------------------
# Memory System
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
    return [t for t in tokens if len(t) > 1]


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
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

    workspace/memory/{session_key}/
        MEMORY.md        <-- session 级常驻记忆
        2026-02-26.md    <-- 每日记忆
    """

    def __init__(self, workspace_dir: Path, session_key: str = "global"):
        safe_key = session_key.replace(":", "_")
        self.memory_dir = workspace_dir / "memory" / safe_key
        self.evergreen_path = self.memory_dir / "MEMORY.md"
        self.daily_dir = self.memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def write_memory(self, content: str, category: str = "general") -> str:
        today = date.today().isoformat()
        path = self.daily_dir / f"{today}.md"
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"\n## [{timestamp}] {category}\n\n{content}\n"
        if not path.exists():
            path.write_text(f"# Memory Log: {today}\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(entry)
        return f"memory/{today}.md"

    def load_evergreen(self) -> str:
        if self.evergreen_path.exists():
            return self.evergreen_path.read_text(encoding="utf-8").strip()
        return ""

    def get_recent_memories(self, days: int = 7) -> list[dict]:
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
                        "path": path, "text": text,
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
                    "path": path, "text": text,
                    "line_start": current_start,
                    "line_end": current_start + len(current_lines) - 1,
                })
        return chunks

    def search_memory(self, query: str, top_k: int = 5) -> list[dict]:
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
_memory_stores: dict[str, MemoryStore] = {}


def get_memory_store(session_key: str) -> MemoryStore:
    if session_key not in _memory_stores:
        _memory_stores[session_key] = MemoryStore(WORKSPACE_DIR, session_key)
    return _memory_stores[session_key]


# ---------------------------------------------------------------------------
# System Prompt 构建
# ---------------------------------------------------------------------------

def build_full_system_prompt(agent_id: str, session_key: str) -> str:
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
# LangChain 工具
# ---------------------------------------------------------------------------

_current_session_key: str = "global"


@tool
def memory_write(content: str, category: str = "general") -> str:
    """Write a memory to persistent storage. Use this to remember important
    information the user shares: preferences, facts, decisions, names, dates."""
    store = get_memory_store(_current_session_key)
    path = store.write_memory(content, category)
    return json.dumps({"status": "saved", "path": path, "category": category})


@tool
def memory_search(query: str, top_k: int = 5) -> str:
    """Search through stored memories using keyword matching.
    Use this before answering questions about prior conversations,
    user preferences, past decisions, or any previously discussed topics."""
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
    "memory_write":     memory_write,
    "memory_search":    memory_search,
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
# 心跳用无工具 LLM, 降低 token 消耗, 避免副作用
llm_plain = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)

# ---------------------------------------------------------------------------
# HeartbeatRunner -- 后台心跳线程
# ---------------------------------------------------------------------------
# 设计要点:
#   1. 后台线程每秒检查 should_run() 6步链
#   2. 非阻塞获取锁 (失败即跳过), 用户消息阻塞获取锁 (等心跳完成)
#   3. HEARTBEAT_OK 静默信号 -- agent 认为没事就返回此标记
#   4. SHA-256 内容去重 -- 24小时内相同内容不重复推送
# ---------------------------------------------------------------------------

class DedupCache:
    """SHA-256 内容去重缓存, 24小时窗口."""

    def __init__(self, window_seconds: int = DEDUP_WINDOW_SECONDS):
        self._cache: dict[str, float] = {}
        self._window = window_seconds

    def _hash(self, content: str) -> str:
        normalized = content.strip().lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def is_duplicate(self, content: str) -> bool:
        h = self._hash(content)
        now = time.time()
        # 清理过期条目
        expired = [k for k, v in self._cache.items() if now - v > self._window]
        for k in expired:
            del self._cache[k]
        if h in self._cache:
            return True
        self._cache[h] = now
        return False

    def size(self) -> int:
        return len(self._cache)


class HeartbeatRunner:
    """后台心跳线程.

    与主线程共享同一把 threading.Lock:
      - 心跳: lock.acquire(blocking=False)  -- 失败即跳过
      - 用户: lock.acquire(blocking=True)   -- 等心跳完成后进入

    这保证用户永远不需要等心跳, 心跳让位于用户消息.
    """

    def __init__(
        self,
        workspace_dir: Path,
        lock: threading.Lock,
        interval: int = HEARTBEAT_INTERVAL,
        active_hours: tuple[int, int] = ACTIVE_HOURS,
    ):
        self.heartbeat_path = workspace_dir / "HEARTBEAT.md"
        self._lock = lock
        self.interval = interval
        self.active_hours = active_hours

        self.running = False
        self.last_run: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._dedup = DedupCache()
        self._output_lock = threading.Lock()
        self._output_queue: list[str] = []

    # -- 启动 / 停止 --

    def start(self, agent_fn) -> None:
        """启动后台心跳线程."""
        self._thread = threading.Thread(
            target=self._background_loop,
            args=(agent_fn,),
            daemon=True,
            name="heartbeat",
        )
        self._thread.start()
        log.info("heartbeat: started (interval=%ds)", self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        log.info("heartbeat: stopped")

    # -- 输出队列 --

    def drain_output(self) -> list[str]:
        """取出并清空待推送的心跳消息."""
        with self._output_lock:
            msgs = list(self._output_queue)
            self._output_queue.clear()
        return msgs

    # -- 6步 should_run 检查链 --

    def should_run(self) -> tuple[bool, str]:
        if not self._is_enabled():
            return False, "disabled (no HEARTBEAT.md)"
        if not self._interval_elapsed():
            return False, f"interval not elapsed ({int(time.time() - self.last_run)}s / {self.interval}s)"
        if not self._is_active_hours():
            h = datetime.now().hour
            return False, f"outside active hours ({h}h, active={self.active_hours[0]}-{self.active_hours[1]})"
        if not self._heartbeat_has_content():
            return False, "HEARTBEAT.md has no actionable content"
        if self.running:
            return False, "heartbeat already running"
        return True, "ok"

    def _is_enabled(self) -> bool:
        return self.heartbeat_path.exists()

    def _interval_elapsed(self) -> bool:
        return time.time() - self.last_run >= self.interval

    def _is_active_hours(self) -> bool:
        h = datetime.now().hour
        return self.active_hours[0] <= h < self.active_hours[1]

    def _heartbeat_has_content(self) -> bool:
        """跳过纯 heading 和空 checkbox, 确保文件有真正的指令."""
        if not self.heartbeat_path.exists():
            return False
        content = self.heartbeat_path.read_text(encoding="utf-8")
        for line in content.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^#+(\s|$)", stripped):
                continue
            if re.match(r"^[-*+]\s*(\[[\sXx]?\]\s*)?$", stripped):
                continue
            return True
        return False

    # -- 静默信号处理 --

    def _strip_heartbeat_ok(self, text: str) -> tuple[bool, str]:
        """返回 (is_silent, cleaned_text).

        is_silent=True 表示不需要推送给用户.
        """
        stripped = text.strip()
        if not stripped:
            return True, ""
        without_token = stripped.replace(HEARTBEAT_OK_TOKEN, "").strip()
        # 移除后无实质内容或残留不超过5字符 -> 静默
        if not without_token or len(without_token) <= 5:
            return True, ""
        if HEARTBEAT_OK_TOKEN in stripped:
            return False, without_token
        return False, stripped

    # -- 单次心跳执行 --

    def run_heartbeat_turn(self, agent_fn) -> str | None:
        """执行一次心跳: 加载指令 -> 调用 agent -> 静默检查 -> 去重检查."""
        heartbeat_content = self.heartbeat_path.read_text(encoding="utf-8").strip()
        heartbeat_prompt = (
            "This is a scheduled heartbeat check. "
            "Follow the HEARTBEAT.md instructions below strictly.\n"
            "Do NOT infer or repeat old tasks from prior context.\n"
            f"If nothing needs attention, respond with exactly: {HEARTBEAT_OK_TOKEN}\n\n"
            f"--- HEARTBEAT.md ---\n{heartbeat_content}\n--- end ---"
        )
        response_text = agent_fn(heartbeat_prompt)
        if not response_text:
            return None
        is_ok, cleaned = self._strip_heartbeat_ok(response_text)
        if is_ok:
            log.debug("heartbeat: silent (%s)", HEARTBEAT_OK_TOKEN)
            return None
        if self._dedup.is_duplicate(cleaned):
            log.debug("heartbeat: duplicate, suppressed")
            return None
        return cleaned

    # -- 后台循环 --

    def _background_loop(self, agent_fn) -> None:
        while not self._stop_event.is_set():
            should, reason = self.should_run()
            if should:
                acquired = self._lock.acquire(blocking=False)
                if not acquired:
                    log.debug("heartbeat: lock busy, skip")
                    self._stop_event.wait(1.0)
                    continue
                try:
                    self.running = True
                    self.last_run = time.time()
                    log.info("heartbeat: running")
                    result = self.run_heartbeat_turn(agent_fn)
                    if result:
                        log.info("heartbeat: output -> %s", result[:80])
                        with self._output_lock:
                            self._output_queue.append(result)
                except Exception as exc:
                    log.exception("heartbeat: error: %s", exc)
                finally:
                    self.running = False
                    self._lock.release()
            else:
                log.debug("heartbeat: skip (%s)", reason)
            self._stop_event.wait(1.0)

    # -- 状态描述 --

    def status(self) -> dict:
        should, reason = self.should_run()
        elapsed = int(time.time() - self.last_run) if self.last_run else None
        next_in = max(0, self.interval - int(time.time() - self.last_run)) if self.last_run else self.interval
        return {
            "enabled":      self._is_enabled(),
            "active_hours": self._is_active_hours(),
            "interval":     self.interval,
            "last_run_ago": elapsed,
            "next_in":      next_in,
            "should_run":   should,
            "reason":       reason,
            "running":      self.running,
            "dedup_cache":  self._dedup.size(),
        }

# ---------------------------------------------------------------------------
# Agent Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    id: str
    model: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"AgentConfig(id={self.id!r}, model={self.model!r})"


# ---------------------------------------------------------------------------
# Binding
# ---------------------------------------------------------------------------

@dataclass
class Binding:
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
    agent_id: str, channel: str, account_id: str,
    peer_kind: str, peer_id: str, dm_scope: str = "per-peer",
) -> str:
    agent_id  = agent_id.strip().lower()
    channel   = channel.strip().lower()
    peer_id   = peer_id.strip().lower()
    peer_kind = peer_kind.strip().lower() or "direct"
    if peer_kind != "direct":
        return f"agent:{agent_id}:{channel}:{peer_kind}:{peer_id}"
    if dm_scope == "main":
        return f"agent:{agent_id}:main"
    elif dm_scope == "per-channel-peer":
        return f"agent:{agent_id}:{channel}:direct:{peer_id}"
    else:
        return f"agent:{agent_id}:direct:{peer_id}"


# ---------------------------------------------------------------------------
# Message Router
# ---------------------------------------------------------------------------

class MessageRouter:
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
        self, channel: str, sender: str,
        peer_kind: str = "direct", guild_id: str | None = None,
        account_id: str | None = None,
    ) -> tuple[AgentConfig, str]:
        matched_agent_id = self.default_agent
        for binding in self.bindings:
            if self._matches(binding, channel, sender, peer_kind, guild_id, account_id):
                matched_agent_id = binding.agent_id
                break
        agent = self.agents.get(matched_agent_id) or self.agents[self.default_agent]
        session_key = build_session_key(
            agent_id=agent.id, channel=channel,
            account_id=account_id or "default", peer_kind=peer_kind,
            peer_id=sender if peer_kind == "direct" else (guild_id or sender),
            dm_scope=self.dm_scope,
        )
        return agent, session_key

    def _matches(self, binding, channel, sender, peer_kind, guild_id, account_id) -> bool:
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
    session_key: str
    agent_id: str = "main"
    messages: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionEntry] = {}

    def get_or_create(self, session_key: str, agent_id: str = "main") -> SessionEntry:
        if session_key not in self._sessions:
            self._sessions[session_key] = SessionEntry(
                session_key=session_key, agent_id=agent_id,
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
# Agent Runner (异步, 带工具循环)
# ---------------------------------------------------------------------------

async def run_agent(agent: AgentConfig, session: SessionEntry, user_text: str) -> str:
    global _current_session_key
    _current_session_key = session.session_key

    session.messages.append(HumanMessage(content=user_text))
    session.last_active = time.time()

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
# 心跳专用 agent 函数 (同步, 无工具, 单轮)
# ---------------------------------------------------------------------------

def heartbeat_agent_fn(prompt: str) -> str:
    """心跳使用单轮无工具调用, 降低 token 消耗."""
    system_prompt = build_full_system_prompt("main", "global")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    try:
        response = llm_plain.invoke(messages)
        return response.content if isinstance(response.content, str) else ""
    except Exception as exc:
        log.error("heartbeat agent error: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "agents": [
        {"id": "main",  "model": DEEPSEEK_MODEL, "system_prompt": "You are a helpful assistant."},
        {"id": "alice", "model": DEEPSEEK_MODEL, "system_prompt": "You are Alice, a creative writing assistant. You speak in a literary, poetic style."},
        {"id": "bob",   "model": DEEPSEEK_MODEL, "system_prompt": "You are Bob, a technical assistant. You are precise and methodical."},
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


def load_routing_config(config_path: str | None = None) -> tuple[dict[str, AgentConfig], list[Binding], str, str]:
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        log.info("loaded config from %s", config_path)
    else:
        raw = DEFAULT_CONFIG
        log.info("using default config")

    agents: dict[str, AgentConfig] = {}
    for a in raw.get("agents", []):
        cfg = AgentConfig(
            id=a["id"], model=a.get("model", DEEPSEEK_MODEL),
            system_prompt=a.get("system_prompt", "You are a helpful assistant."),
            tools=a.get("tools", []),
        )
        agents[cfg.id] = cfg

    bindings: list[Binding] = []
    for b in raw.get("bindings", []):
        bindings.append(Binding(
            channel=b.get("channel"), account_id=b.get("account_id"),
            peer_id=b.get("peer_id"), peer_kind=b.get("peer_kind"),
            guild_id=b.get("guild_id"), agent_id=b.get("agent_id", "main"),
            priority=b.get("priority", 0),
        ))

    return agents, bindings, raw.get("default_agent", "main"), raw.get("dm_scope", "per-peer")

# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Helpers
# ---------------------------------------------------------------------------

JSONRPC_VERSION = "2.0"


def make_result(req_id, result: Any) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result})


def make_error(req_id, code: int, message: str) -> str:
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
# RoutingGateway (带 Heartbeat)
# ---------------------------------------------------------------------------

class RoutingGateway:
    """带消息路由 + Soul + Memory + Heartbeat 的网关服务器.

    在 s07_agent.py 基础上增加:
    - HeartbeatRunner 后台线程
    - threading.Lock 互斥: 心跳非阻塞, 用户消息阻塞
    - /heartbeat RPC: 查看心跳状态
    - /trigger RPC: 手动触发一次心跳
    - 心跳输出通过 event 推送给所有连接的客户端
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

        # 互斥锁: 心跳和用户消息共享
        self._lane_lock = threading.Lock()

        # 心跳运行器
        self._heartbeat = HeartbeatRunner(
            workspace_dir=WORKSPACE_DIR,
            lock=self._lane_lock,
            interval=HEARTBEAT_INTERVAL,
        )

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
            "heartbeat.status": self._handle_heartbeat_status,
            "heartbeat.trigger":self._handle_heartbeat_trigger,
        }

    def _authenticate(self, headers: Any) -> bool:
        if not self.token:
            return True
        auth_header = headers.get("Authorization", "")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return parts[1].strip() == self.token

    async def _heartbeat_broadcast_loop(self) -> None:
        """定期检查心跳输出队列, 广播给所有连接的客户端."""
        while True:
            await asyncio.sleep(1.0)
            msgs = self._heartbeat.drain_output()
            for msg in msgs:
                event = make_event("heartbeat.message", {"text": msg})
                dead = []
                for cid, client in list(self.clients.items()):
                    try:
                        await client.ws.send(event)
                    except Exception:
                        dead.append(cid)
                for cid in dead:
                    self.clients.pop(cid, None)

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
            "heartbeat": self._heartbeat.status(),
        }

    async def _handle_identify(self, client: ConnectedClient, params: dict) -> dict:
        client.channel    = params.get("channel", "websocket")
        client.sender     = params.get("sender", client.client_id)
        client.peer_kind  = params.get("peer_kind", "direct")
        client.guild_id   = params.get("guild_id", "")
        client.account_id = params.get("account_id", "")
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

        await client.ws.send(make_event("chat.typing", {
            "session_key": session_key, "agent_id": agent_config.id,
        }))

        # 主线程阻塞获取锁 (等心跳完成后立即进入)
        self._lane_lock.acquire()
        try:
            session = self.sessions.get_or_create(session_key, agent_id=agent_config.id)
            assistant_text = await run_agent(agent_config, session, text)
        finally:
            self._lane_lock.release()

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
            "system_prompt_preview": (agent_config.system_prompt[:100] + "..."
                                      if len(agent_config.system_prompt) > 100
                                      else agent_config.system_prompt),
        }

    async def _handle_routing_bindings(self, client: ConnectedClient, params: dict) -> dict:
        return {
            "bindings": [
                {"channel": b.channel, "account_id": b.account_id, "peer_id": b.peer_id,
                 "peer_kind": b.peer_kind, "guild_id": b.guild_id,
                 "agent_id": b.agent_id, "priority": b.priority}
                for b in self.router.bindings
            ],
            "default_agent": self.router.default_agent,
            "dm_scope":      self.router.dm_scope,
        }

    async def _handle_sessions_list(self, client: ConnectedClient, params: dict) -> dict:
        return {"sessions": self.sessions.list_sessions()}

    async def _handle_memory_search(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        query       = params.get("query", "").strip()
        top_k       = params.get("top_k", 5)
        if not query:
            raise ValueError("'query' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        results = store.search_memory(query, top_k=top_k)
        return {"results": results, "total_found": len(results), "session_key": session_key}

    async def _handle_memory_write(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        content     = params.get("content", "").strip()
        category    = params.get("category", "general")
        if not content:
            raise ValueError("'content' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        path = store.write_memory(content, category)
        return {"status": "saved", "path": path, "category": category, "session_key": session_key}

    async def _handle_heartbeat_status(self, client: ConnectedClient, params: dict) -> dict:
        """heartbeat.status -- 查看心跳运行状态."""
        return self._heartbeat.status()

    async def _handle_heartbeat_trigger(self, client: ConnectedClient, params: dict) -> dict:
        """heartbeat.trigger -- 手动触发一次心跳 (忽略 interval 限制)."""
        if not self._heartbeat._is_enabled():
            return {"triggered": False, "reason": "disabled (no HEARTBEAT.md)"}
        if not self._heartbeat._heartbeat_has_content():
            return {"triggered": False, "reason": "HEARTBEAT.md has no actionable content"}

        result = self._heartbeat.run_heartbeat_turn(heartbeat_agent_fn)
        if result:
            # 直接推送给触发者
            await client.ws.send(make_event("heartbeat.message", {"text": result}))
            return {"triggered": True, "output": result}
        return {"triggered": True, "output": None, "reason": "silent or duplicate"}

    async def start(self) -> None:
        log.info("Heartbeat Routing Gateway (LangChain) starting on ws://%s:%d", self.host, self.port)
        log.info("\n%s", self.router.describe_bindings())

        # 启动心跳后台线程
        self._heartbeat.start(heartbeat_agent_fn)

        async with websockets.serve(self._handle_connection, self.host, self.port):
            log.info("Gateway ready. Waiting for connections...")
            # 启动心跳广播协程
            await asyncio.gather(
                asyncio.Future(),                   # 永久运行
                self._heartbeat_broadcast_loop(),   # 广播心跳输出
            )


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

    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    # 如果全局 SOUL.md 不存在, 创建示例
    soul_path = WORKSPACE_DIR / "SOUL.md"
    if not soul_path.exists():
        sample_soul = (
            "# Soul\n\nYou are Koda, a thoughtful AI assistant.\n\n"
            "## Personality\n- Warm but not overly enthusiastic\n"
            "- Prefer concise, clear explanations\n\n"
            "## Values\n- Honesty over comfort\n- Depth over breadth\n\n"
            "## Language Style\n- Direct and clear\n- No filler phrases\n"
        )
        soul_path.write_text(sample_soul, encoding="utf-8")
        print(f"{DIM}Created sample SOUL.md at {soul_path}{RESET}")

    # 如果 HEARTBEAT.md 不存在, 创建示例
    heartbeat_path = WORKSPACE_DIR / "HEARTBEAT.md"
    if not heartbeat_path.exists():
        sample_heartbeat = (
            "# Heartbeat Instructions\n\n"
            "Check the following and report ONLY if action is needed:\n\n"
            "1. Review today's memory log for any unfinished tasks or pending items.\n"
            "2. If the user mentioned a deadline or reminder, check if it is approaching.\n"
            "3. If there are new daily memories, summarize any actionable items.\n\n"
            f"If nothing needs attention, respond with exactly: {HEARTBEAT_OK_TOKEN}\n"
        )
        heartbeat_path.write_text(sample_heartbeat, encoding="utf-8")
        print(f"{DIM}Created sample HEARTBEAT.md at {heartbeat_path}{RESET}")
        print(f"{DIM}Delete HEARTBEAT.md to disable heartbeat.{RESET}")

    print("=" * 60)
    print("  OpenClaw Mini -- Section 08: Heartbeat (LangChain)")
    print("  不只是回应, 而是主动关注")
    print("=" * 60)
    print(f"  Host:      {GATEWAY_HOST}")
    print(f"  Port:      {GATEWAY_PORT}")
    print(f"  Model:     {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
    print(f"  Agents:    {', '.join(agents.keys())}")
    print(f"  Heartbeat: every {HEARTBEAT_INTERVAL}s (set HEARTBEAT_INTERVAL to change)")
    print(f"  Workspace: {WORKSPACE_DIR}")
    print()
    print("  RPC methods:")
    print("    chat.send / chat.history")
    print("    routing.resolve / routing.bindings")
    print("    memory.search / memory.write")
    print("    heartbeat.status / heartbeat.trigger  <- new in s08")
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
