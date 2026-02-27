"""
s06_agent.py  --  Message Routing & Bindings (LangChain + DeepSeek 版本)
"Every message finds its home"

对照 s06_routing.py 的 Anthropic 版本, 用 LangChain 重写同一个路由网关.

=== Part 6 of 8: Build OpenClaw from Scratch ===

    s01: agent loop (REPL + LLM)
    s02: tool use  (function calling)
    s03: session persistence
    s04: multi-channel abstraction
    s05: gateway server
 >> s06: message routing & bindings <<

[KEY INSIGHT]
  和 s06_routing.py 完全一致的路由架构:
  - MessageRouter: 按 priority 匹配 Binding 规则
  - build_session_key: 根据 dm_scope 构建会话隔离 key
  - RoutingGateway: 多 Agent 支持 + 路由诊断方法
  - repl: 本地路由调试 REPL

  LangChain 版本的差异 (继承自 s05_agent.py):
  - 消息用 HumanMessage / AIMessage 对象
  - run_agent() 使用 llm_with_tools.ainvoke() (异步)
  - 支持工具调用循环 (tool_calls loop)
  - SessionEntry.messages 存储 LangChain 消息列表

[ARCHITECTURE]

  Inbound Message
  {channel:"telegram", sender:"user123", kind:"direct"}
       |
       v
  +--- MessageRouter.resolve() ----------------+
  |                                             |
  |  Bindings (priority order):                 |
  |  [P4] peer_id:user123           -> alice    |
  |  [P3] guild_id:server1          -> bob      |
  |  [P2] account_id:bot-account    -> main     |
  |  [P1] channel:telegram          -> main     |
  |  [P0] default                   -> main     |
  |                                             |
  +---------------------------------------------+
       |
       v
  AgentConfig(id="alice") + session_key
       |
       v
  run_agent(config, session_key, message)  [LangChain]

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
import os
import time
import uuid
from dataclasses import dataclass, field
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("routing")

# ---------------------------------------------------------------------------
# LangChain LLM + Tools
# ---------------------------------------------------------------------------

@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


TOOLS = [get_current_time]
TOOL_HANDLERS: dict = {"get_current_time": get_current_time}

# 注意: 每个 AgentConfig 可以有不同的 model/system_prompt,
# 但共用同一个 LLM 实例 (通过 bind_tools 绑定工具).
# 真实 OpenClaw 中每个 Agent 可以有独立的工具集.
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
    """
    路由绑定规则.
    匹配条件字段为 None 时表示 "不关心此维度" (通配).
    priority 越高表示越具体, 优先匹配.
    """
    channel: str | None = None
    account_id: str | None = None
    peer_id: str | None = None
    peer_kind: str | None = None  # "direct" 或 "group"
    guild_id: str | None = None
    agent_id: str = "main"
    priority: int = 0

    def __repr__(self) -> str:
        conditions = []
        if self.channel:
            conditions.append(f"channel={self.channel}")
        if self.account_id:
            conditions.append(f"account={self.account_id}")
        if self.guild_id:
            conditions.append(f"guild={self.guild_id}")
        if self.peer_id:
            conditions.append(f"peer={self.peer_id}")
        if self.peer_kind:
            conditions.append(f"kind={self.peer_kind}")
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
    """
    根据 DM scope 构建 session key.
    - "main":             所有 DM 共用一个会话
    - "per-peer":         每个发送者独立会话
    - "per-channel-peer": 同一用户在不同通道有独立会话
    """
    agent_id = agent_id.strip().lower()
    channel = channel.strip().lower()
    peer_id = peer_id.strip().lower()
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
    """消息路由器. 根据入站消息的来源信息, 解析出负责处理的 Agent 和 session key."""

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
        """解析入站消息应由哪个 Agent 处理, 以及使用哪个 session key."""
        matched_agent_id = self.default_agent

        for binding in self.bindings:
            if self._matches(binding, channel, sender, peer_kind, guild_id, account_id):
                matched_agent_id = binding.agent_id
                log.info(
                    "route: matched %s for channel=%s sender=%s kind=%s",
                    binding, channel, sender, peer_kind,
                )
                break

        agent = self.agents.get(matched_agent_id)
        if agent is None:
            log.warning("route: agent %r not found, falling back to %r", matched_agent_id, self.default_agent)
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
        if binding.channel and binding.channel.lower() != channel.lower():
            return False
        if binding.account_id and binding.account_id.lower() != (account_id or "").lower():
            return False
        if binding.guild_id and binding.guild_id.lower() != (guild_id or "").lower():
            return False
        if binding.peer_id and binding.peer_id.lower() != sender.lower():
            return False
        if binding.peer_kind and binding.peer_kind.lower() != peer_kind.lower():
            return False
        return True

    def describe_bindings(self) -> str:
        lines = ["Routing bindings (priority desc):"]
        for i, b in enumerate(self.bindings):
            lines.append(f"  [{i}] {b}")
        lines.append(f"  [default] -> {self.default_agent}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Session Store (LangChain 消息格式, 支持多 Agent)
# ---------------------------------------------------------------------------

@dataclass
class SessionEntry:
    """一个会话的元数据和消息历史 (LangChain 格式)."""
    session_key: str
    agent_id: str = "main"
    messages: list = field(default_factory=list)  # LangChain 消息对象列表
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
        """返回可序列化的消息历史 (用于 JSON 响应)."""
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
# Agent Runner -- 根据 AgentConfig 异步调用 LLM (LangChain)
# ---------------------------------------------------------------------------

async def run_agent(agent: AgentConfig, session: SessionEntry, user_text: str) -> str:
    """
    使用指定 Agent 的配置异步调用 LangChain LLM 生成回复, 支持工具调用循环.
    不同的 Agent 可以有不同的 system_prompt.
    """
    session.messages.append(HumanMessage(content=user_text))
    session.last_active = time.time()

    # 构建完整消息列表 (含 SystemMessage)
    messages: list = [SystemMessage(content=agent.system_prompt)] + session.messages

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

    # 只把最终 AIMessage 追加到 session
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
        {"guild_id": "dev-server", "agent_id": "bob", "priority": 30},
        {"channel": "telegram", "agent_id": "main", "priority": 10},
        {"channel": "discord", "agent_id": "main", "priority": 10},
    ],
    "default_agent": "main",
    "dm_scope": "per-peer",
}


def load_routing_config(config_path: str | None = None) -> tuple[dict[str, AgentConfig], list[Binding], str, str]:
    """加载路由配置. 返回: (agents_dict, bindings_list, default_agent_id, dm_scope)"""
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
        binding = Binding(
            channel=b.get("channel"),
            account_id=b.get("account_id"),
            peer_id=b.get("peer_id"),
            peer_kind=b.get("peer_kind"),
            guild_id=b.get("guild_id"),
            agent_id=b.get("agent_id", "main"),
            priority=b.get("priority", 0),
        )
        bindings.append(binding)

    default_agent = raw.get("default_agent", "main")
    dm_scope = raw.get("dm_scope", "per-peer")

    return agents, bindings, default_agent, dm_scope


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
# Multi-Agent Routing Gateway (LangChain 版本)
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


class RoutingGateway:
    """
    带消息路由功能的网关服务器 (LangChain 版本).
    在 s05_agent.py 基础上增加:
    - 多 Agent 支持 (每个 Agent 有独立 system_prompt)
    - 绑定解析 (MessageRouter)
    - Session key 自动构建
    - 路由诊断方法 (routing.resolve, routing.bindings)
    - identify 方法 (客户端声明身份)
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
        }

    # -- 认证 ----------------------------------------------------------------

    def _authenticate(self, headers: Any) -> bool:
        if not self.token:
            return True
        auth_header = headers.get("Authorization", "")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return parts[1].strip() == self.token

    # -- WebSocket 处理 -------------------------------------------------------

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
        """identify -- 客户端声明自己的通道和身份信息."""
        client.channel    = params.get("channel", "websocket")
        client.sender     = params.get("sender", client.client_id)
        client.peer_kind  = params.get("peer_kind", "direct")
        client.guild_id   = params.get("guild_id", "")
        client.account_id = params.get("account_id", "")
        log.info(
            "client %s: identified as channel=%s sender=%s kind=%s",
            client.client_id, client.channel, client.sender, client.peer_kind,
        )
        return {"identified": True, "channel": client.channel, "sender": client.sender}

    async def _handle_chat_send(self, client: ConnectedClient, params: dict) -> dict:
        """chat.send -- 通过路由器自动解析 Agent 和 session, 然后异步调用 LangChain LLM."""
        text = params.get("text", "").strip()
        if not text:
            raise ValueError("'text' is required")

        channel    = params.get("channel", client.channel)
        sender     = params.get("sender", client.sender)
        peer_kind  = params.get("peer_kind", client.peer_kind)
        guild_id   = params.get("guild_id", client.guild_id) or None
        account_id = params.get("account_id", client.account_id) or None

        agent_config, session_key = self.router.resolve(
            channel=channel,
            sender=sender,
            peer_kind=peer_kind,
            guild_id=guild_id,
            account_id=account_id,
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
        """routing.resolve -- 诊断方法: 查看某条消息会被路由到哪个 Agent, 不实际调用 LLM."""
        channel    = params.get("channel", "websocket")
        sender     = params.get("sender", "anonymous")
        peer_kind  = params.get("peer_kind", "direct")
        guild_id   = params.get("guild_id")
        account_id = params.get("account_id")

        agent_config, session_key = self.router.resolve(
            channel=channel,
            sender=sender,
            peer_kind=peer_kind,
            guild_id=guild_id,
            account_id=account_id,
        )

        return {
            "agent_id": agent_config.id,
            "agent_model": agent_config.model,
            "session_key": session_key,
            "system_prompt_preview": agent_config.system_prompt[:100] + "..."
            if len(agent_config.system_prompt) > 100
            else agent_config.system_prompt,
        }

    async def _handle_routing_bindings(self, client: ConnectedClient, params: dict) -> dict:
        """routing.bindings -- 列出所有绑定规则."""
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
        """sessions.list -- 列出所有活跃会话."""
        return {"sessions": self.sessions.list_sessions()}

    # -- 启动 -----------------------------------------------------------------

    async def start(self) -> None:
        log.info("Routing Gateway (LangChain) starting on ws://%s:%d", self.host, self.port)
        log.info("\n%s", self.router.describe_bindings())

        async with websockets.serve(
            self._handle_connection,
            self.host,
            self.port,
        ):
            log.info("Gateway ready. Waiting for connections...")
            await asyncio.Future()


# ---------------------------------------------------------------------------
# 测试客户端 -- 演示路由行为 (同 s06_routing.py)
# ---------------------------------------------------------------------------

async def test_client() -> None:
    """
    测试客户端: 模拟来自不同通道和用户的消息, 观察路由结果.
    启动: python s06_agent.py --test-client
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
                "jsonrpc": "2.0",
                "id": rid,
                "method": method,
                "params": params,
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

        # -- 测试 2: 实际对话 -- 不同路由的 Agent 有不同风格 --
        print("\n--- Routed Chat (LangChain) ---")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "telegram",
            "sender": "normal-user",
        })
        print(f"  [main]  {result.get('text', '')[:120]}...")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "telegram",
            "sender": "user-alice-fan",
        })
        print(f"  [alice] {result.get('text', '')[:120]}...")

        result = await rpc("chat.send", {
            "text": "Hello! Who are you?",
            "channel": "discord",
            "sender": "dev-person",
            "peer_kind": "group",
            "guild_id": "dev-server",
        })
        print(f"  [bob]   {result.get('text', '')[:120]}...")

        # -- 测试 3: 列出所有会话 --
        print("\n--- Active Sessions ---")
        result = await rpc("sessions.list", {})
        for s in result.get("sessions", []):
            print(
                f"  agent={s['agent_id']:<6} "
                f"msgs={s['message_count']:<3} "
                f"key={s['session_key']}"
            )

        # -- 测试 4: 列出绑定规则 --
        print("\n--- Bindings ---")
        result = await rpc("routing.bindings", {})
        for b in result.get("bindings", []):
            parts = []
            if b.get("channel"):
                parts.append(f"channel={b['channel']}")
            if b.get("peer_id"):
                parts.append(f"peer={b['peer_id']}")
            if b.get("guild_id"):
                parts.append(f"guild={b['guild_id']}")
            cond = ", ".join(parts) if parts else "(default)"
            print(f"  p={b['priority']:<3} {cond:<40} -> {b['agent_id']}")
        print(f"  default -> {result.get('default_agent')}")
        print(f"  dm_scope = {result.get('dm_scope')}")

    print("\n[test] done")


# ---------------------------------------------------------------------------
# Interactive REPL -- 本地路由调试 (不需要启动网关)
# ---------------------------------------------------------------------------

def repl(router: MessageRouter) -> None:
    """
    交互式 REPL, 输入模拟消息参数, 查看路由结果.
    运行: python s06_agent.py --repl
    """
    print("=" * 60)
    print("  Routing REPL (LangChain) -- test binding resolution locally")
    print("  Format: <channel> <sender> [kind] [guild_id]")
    print("  Example: telegram user123")
    print("  Example: discord dev-person group dev-server")
    print("  Type 'bindings' to list all bindings")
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

        parts = raw.split()
        if len(parts) < 2:
            print("  Usage: <channel> <sender> [kind] [guild_id]")
            continue

        channel   = parts[0]
        sender    = parts[1]
        peer_kind = parts[2] if len(parts) > 2 else "direct"
        guild_id  = parts[3] if len(parts) > 3 else None

        agent, session_key = router.resolve(
            channel=channel,
            sender=sender,
            peer_kind=peer_kind,
            guild_id=guild_id,
        )

        print(f"  Agent:       {agent.id} ({agent.model})")
        print(f"  Session Key: {session_key}")
        print(f"  Prompt:      {agent.system_prompt[:80]}...")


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

    if "--test-client" in sys.argv:
        asyncio.run(test_client())
    elif "--repl" in sys.argv:
        repl(router)
    else:
        print("=" * 60)
        print("  OpenClaw Mini -- Section 06: Message Routing (LangChain)")
        print("  Every message finds its home")
        print("=" * 60)
        print(f"  Host:     {GATEWAY_HOST}")
        print(f"  Port:     {GATEWAY_PORT}")
        print(f"  Model:    {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
        print(f"  Agents:   {', '.join(agents.keys())}")
        print(f"  Bindings: {len(bindings)} rules")
        print(f"  DM Scope: {dm_scope}")
        print()
        print("  Commands:")
        print("    python s06_agent.py                  # start gateway")
        print("    python s06_agent.py --test-client    # run test suite")
        print("    python s06_agent.py --repl           # local routing REPL")
        print("    python s06_agent.py --config cfg.json  # custom config")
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




