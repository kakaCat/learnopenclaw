"""
s05_agent.py  --  Gateway Server (LangChain + DeepSeek 版本)
"The switchboard"

对照 s05_gateway.py 的 Anthropic 版本, 用 LangChain 重写同一个网关.

=== Part 5 of 8: Build OpenClaw from Scratch ===

    s01: agent loop (REPL + LLM)
    s02: tool use  (function calling)
    s03: session persistence
    s04: multi-channel abstraction
 >> s05: gateway server <<

[KEY INSIGHT]
  和 s05_gateway.py 完全一致的网关架构:
  - WebSocket 服务器 (JSON-RPC 2.0 协议)
  - SessionStore: 内存会话存储
  - GatewayServer: 方法路由 + 广播
  - test_client: 验证网关工作

  LangChain 版本的差异:
  - 消息用 HumanMessage / AIMessage 对象
  - run_agent() 使用 llm.ainvoke() (异步)
  - SessionEntry.messages 存储 LangChain 消息列表

[ARCHITECTURE]

  Browser    Mobile    CLI Client    Webhook
     |          |          |            |
     v          v          v            v
  +------------ WebSocket / HTTP -----------+
  |            GatewayServer                 |
  |  +-------------------------------------+ |
  |  | JSON-RPC 2.0 Method Router          | |
  |  |  chat.send   -> run_agent()         | |
  |  |  chat.history -> load_history()     | |
  |  |  channels.status -> get_channels()  | |
  |  |  health       -> ok                 | |
  |  +-------------------------------------+ |
  |          |                               |
  |    SessionStore  +  Agent Loop (LC)      |
  +------------------------------------------+

JSON-RPC 2.0 协议:
  请求:  {"jsonrpc":"2.0", "id":"req-1", "method":"chat.send", "params":{"text":"hello"}}
  响应:  {"jsonrpc":"2.0", "id":"req-1", "result":{"text":"...", "session_key":"..."}}
  事件:  {"jsonrpc":"2.0", "method":"event", "params":{"type":"chat.delta", "text":"h"}}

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

# 网关配置
GATEWAY_HOST  = os.getenv("GATEWAY_HOST", "127.0.0.1")
GATEWAY_PORT  = int(os.getenv("GATEWAY_PORT", "18789"))
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "")

SYSTEM_PROMPT = "You are a helpful assistant running inside an OpenClaw gateway."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gateway")

# ---------------------------------------------------------------------------
# LangChain LLM (绑定工具)
# ---------------------------------------------------------------------------

@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


TOOLS = [get_current_time]
TOOL_HANDLERS: dict = {"get_current_time": get_current_time}

llm = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)

llm_with_tools = llm.bind_tools(TOOLS)

# ---------------------------------------------------------------------------
# Session Store -- 内存会话存储 (LangChain 消息格式)
# ---------------------------------------------------------------------------
# 和 s05_gateway.py 的区别:
#   SessionEntry.messages 存储 LangChain 消息对象 (HumanMessage/AIMessage)
#   而非原始 dict {"role": ..., "content": ...}


@dataclass
class SessionEntry:
    """一个会话的元数据和消息历史 (LangChain 格式)."""
    session_key: str
    messages: list = field(default_factory=list)   # LangChain 消息对象列表
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


class SessionStore:
    """内存会话存储, 按 session_key 索引."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionEntry] = {}

    def get_or_create(self, session_key: str) -> SessionEntry:
        if session_key not in self._sessions:
            self._sessions[session_key] = SessionEntry(session_key=session_key)
            log.info("session created: %s", session_key)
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

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())


# ---------------------------------------------------------------------------
# Agent Runner -- 异步调用 LLM (LangChain)
# ---------------------------------------------------------------------------
# 和 s05_gateway.py 的区别:
#   使用 llm_with_tools.ainvoke() 替代 client.messages.create()
#   消息格式为 LangChain 对象, 支持工具调用循环


async def run_agent(session: SessionEntry, user_text: str) -> str:
    """
    异步调用 LangChain LLM 生成回复, 支持工具调用循环.
    将用户消息和助手回复都追加到 session 中, 实现多轮对话.
    """
    session.messages.append(HumanMessage(content=user_text))
    session.last_active = time.time()

    # 构建完整消息列表 (含 SystemMessage)
    messages: list = [SystemMessage(content=SYSTEM_PROMPT)] + session.messages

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

        # 最终文本回复
        assistant_text = response.content if isinstance(response.content, str) else ""
        break

    # 只把最终 AIMessage 追加到 session (不含中间工具调用消息)
    session.messages.append(AIMessage(content=assistant_text))
    return assistant_text


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Protocol Helpers
# ---------------------------------------------------------------------------
# 和 s05_gateway.py 完全一致

JSONRPC_VERSION = "2.0"


def make_result(req_id: str | int | None, result: Any) -> str:
    """构造 JSON-RPC 成功响应."""
    return json.dumps({
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "result": result,
    })


def make_error(req_id: str | int | None, code: int, message: str, data: Any = None) -> str:
    """构造 JSON-RPC 错误响应."""
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return json.dumps({
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "error": err,
    })


def make_event(event_type: str, payload: dict[str, Any]) -> str:
    """构造 JSON-RPC 事件通知 (无 id, 服务端主动推送)."""
    return json.dumps({
        "jsonrpc": JSONRPC_VERSION,
        "method": "event",
        "params": {"type": event_type, **payload},
    })


# JSON-RPC 错误码
PARSE_ERROR     = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS  = -32602
INTERNAL_ERROR  = -32603
AUTH_ERROR      = -32000


# ---------------------------------------------------------------------------
# Gateway Server
# ---------------------------------------------------------------------------
# 和 s05_gateway.py 结构完全一致, 只有 run_agent 调用方式不同


@dataclass
class ConnectedClient:
    """跟踪一个已连接的 WebSocket 客户端."""
    ws: ServerConnection
    client_id: str
    connected_at: float = field(default_factory=time.time)
    authenticated: bool = False


class GatewayServer:
    """
    WebSocket 网关服务器 (LangChain 版本).
    接受连接, 解析 JSON-RPC 请求, 路由到对应的处理方法, 返回结果.
    """

    def __init__(self, host: str, port: int, token: str = "") -> None:
        self.host = host
        self.port = port
        self.token = token
        self.sessions = SessionStore()
        self.clients: dict[str, ConnectedClient] = {}
        self._start_time = time.time()

        self._methods: dict[str, Any] = {
            "health":          self._handle_health,
            "chat.send":       self._handle_chat_send,
            "chat.history":    self._handle_chat_history,
            "channels.status": self._handle_channels_status,
        }

    # -- 认证 ----------------------------------------------------------------

    def _authenticate(self, headers: Any) -> bool:
        if not self.token:
            return True
        auth_header = headers.get("Authorization", "")
        if not auth_header:
            return False
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return parts[1].strip() == self.token

    # -- WebSocket 处理 -------------------------------------------------------

    async def _handle_connection(self, ws: ServerConnection) -> None:
        """处理单个 WebSocket 连接的生命周期."""
        client_id = str(uuid.uuid4())[:8]

        authenticated = self._authenticate(ws.request.headers if ws.request else {})
        if not authenticated:
            await ws.send(make_error(None, AUTH_ERROR, "Authentication failed"))
            await ws.close(4001, "Unauthorized")
            log.warning("client %s: auth failed, connection rejected", client_id)
            return

        client = ConnectedClient(ws=ws, client_id=client_id, authenticated=True)
        self.clients[client_id] = client
        log.info("client %s: connected (total: %d)", client_id, len(self.clients))

        welcome = make_event("connect.welcome", {
            "client_id": client_id,
            "server_time": time.time(),
        })
        await ws.send(welcome)

        try:
            async for raw_message in ws:
                if isinstance(raw_message, bytes):
                    raw_message = raw_message.decode("utf-8")
                await self._dispatch(client, raw_message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            del self.clients[client_id]
            log.info("client %s: disconnected (total: %d)", client_id, len(self.clients))

    async def _dispatch(self, client: ConnectedClient, raw: str) -> None:
        """解析 JSON-RPC 请求并路由到对应处理方法."""
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await client.ws.send(make_error(None, PARSE_ERROR, "Parse error: invalid JSON"))
            return

        if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC_VERSION:
            await client.ws.send(make_error(msg.get("id"), INVALID_REQUEST, "Invalid JSON-RPC request"))
            return

        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})

        log.info("client %s: -> %s (id=%s)", client.client_id, method, req_id)

        handler = self._methods.get(method)
        if handler is None:
            await client.ws.send(make_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}"))
            return

        try:
            result = await handler(client, params)
            resp = make_result(req_id, result)
        except Exception as exc:
            log.exception("client %s: method %s raised error", client.client_id, method)
            resp = make_error(req_id, INTERNAL_ERROR, str(exc))

        await client.ws.send(resp)

    # -- RPC 方法实现 ----------------------------------------------------------

    async def _handle_health(self, client: ConnectedClient, params: dict) -> dict:
        """health -- 服务器健康检查."""
        return {
            "status": "ok",
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "connected_clients": len(self.clients),
            "active_sessions": len(self.sessions.list_sessions()),
        }

    async def _handle_chat_send(self, client: ConnectedClient, params: dict) -> dict:
        """
        chat.send -- 发送消息给 Agent 并获取回复.
        使用 LangChain llm_with_tools.ainvoke() 替代 Anthropic client.
        """
        text = params.get("text", "").strip()
        if not text:
            raise ValueError("Parameter 'text' is required and must be non-empty")

        session_key = params.get("session_key", "default")

        # 发送 typing 事件
        await client.ws.send(make_event("chat.typing", {"session_key": session_key}))

        # 调用 Agent (LangChain 异步)
        session = self.sessions.get_or_create(session_key)
        assistant_text = await run_agent(session, text)

        # 广播 done 事件
        done_event = make_event("chat.done", {
            "session_key": session_key,
            "text": assistant_text,
        })
        await self._broadcast(done_event)

        return {
            "text": assistant_text,
            "session_key": session_key,
            "message_count": len(session.messages),
        }

    async def _handle_chat_history(self, client: ConnectedClient, params: dict) -> dict:
        """chat.history -- 获取会话的消息历史."""
        session_key = params.get("session_key", "default")
        limit = params.get("limit", 50)

        messages = self.sessions.get_history(session_key)
        total = len(messages)
        if len(messages) > limit:
            messages = messages[-limit:]

        return {
            "session_key": session_key,
            "messages": messages,
            "total": total,
        }

    async def _handle_channels_status(self, client: ConnectedClient, params: dict) -> dict:
        """channels.status -- 返回各通道的状态."""
        return {
            "channels": [
                {"id": "websocket", "status": "connected", "clients": len(self.clients)},
                {"id": "http_webhook", "status": "listening"},
            ]
        }

    # -- 广播 -----------------------------------------------------------------

    async def _broadcast(self, message: str) -> None:
        """向所有已连接客户端广播消息."""
        if not self.clients:
            return
        tasks = [c.ws.send(message) for c in self.clients.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                log.warning("broadcast: failed to send to a client: %s", result)

    # -- 启动 -----------------------------------------------------------------

    async def start(self) -> None:
        """启动 WebSocket 服务器."""
        log.info("Gateway starting on ws://%s:%d", self.host, self.port)
        if self.token:
            log.info("Authentication: Bearer token required")
        else:
            log.info("Authentication: disabled (no GATEWAY_TOKEN set)")

        async with websockets.serve(
            self._handle_connection,
            self.host,
            self.port,
        ):
            log.info("Gateway ready. Waiting for connections...")
            await asyncio.Future()


# ---------------------------------------------------------------------------
# 测试客户端 -- 用于验证网关工作
# ---------------------------------------------------------------------------


async def test_client() -> None:
    """
    简易测试客户端: 连接到网关, 发送几个 JSON-RPC 请求, 打印结果.
    运行方式: 先启动网关 (python s05_agent.py), 再在另一个终端运行测试客户端:
      python s05_agent.py --test-client
    """
    uri = f"ws://{GATEWAY_HOST}:{GATEWAY_PORT}"
    headers = {}
    if GATEWAY_TOKEN:
        headers["Authorization"] = f"Bearer {GATEWAY_TOKEN}"

    print(f"[test-client] connecting to {uri} ...")

    async with websockets.connect(uri, additional_headers=headers) as ws:
        # 接收欢迎事件
        welcome = json.loads(await ws.recv())
        print(f"[test-client] welcome: {json.dumps(welcome, indent=2)}")

        # -- health ---
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": "h-1",
            "method": "health",
            "params": {},
        }))
        health_resp = json.loads(await ws.recv())
        print(f"[test-client] health: {json.dumps(health_resp, indent=2)}")

        # -- chat.send ---
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": "c-1",
            "method": "chat.send",
            "params": {"text": "What is a gateway in software architecture?", "session_key": "test"},
        }))

        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == "c-1":
                text = msg.get("result", {}).get("text", "")
                print(f"[test-client] chat.send result: {text[:200]}...")
                break
            else:
                event_type = msg.get("params", {}).get("type", "unknown")
                print(f"[test-client] event: {event_type}")

        # -- chat.history ---
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": "h-2",
            "method": "chat.history",
            "params": {"session_key": "test"},
        }))
        history_resp = json.loads(await ws.recv())
        msg_count = history_resp.get("result", {}).get("total", 0)
        print(f"[test-client] chat.history: {msg_count} messages in session")

        # -- channels.status ---
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": "s-1",
            "method": "channels.status",
            "params": {},
        }))
        status_resp = json.loads(await ws.recv())
        print(f"[test-client] channels.status: {json.dumps(status_resp.get('result', {}), indent=2)}")

        # -- unknown method (测试错误处理) ---
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": "e-1",
            "method": "no.such.method",
            "params": {},
        }))
        err_resp = json.loads(await ws.recv())
        print(f"[test-client] error test: {json.dumps(err_resp.get('error', {}))}")

    print("[test-client] done")


# ---------------------------------------------------------------------------
# Main -- 启动网关或测试客户端
# ---------------------------------------------------------------------------


def main() -> None:
    import sys
    if "--test-client" in sys.argv:
        asyncio.run(test_client())
    else:
        print("=" * 60)
        print("  OpenClaw Mini -- Section 05: Gateway Server (LangChain)")
        print("  The switchboard")
        print("=" * 60)
        print(f"  Host:  {GATEWAY_HOST}")
        print(f"  Port:  {GATEWAY_PORT}")
        print(f"  Model: {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
        print(f"  Auth:  {'Bearer token' if GATEWAY_TOKEN else 'disabled'}")
        print()
        print("  Test:  python s05_agent.py --test-client")
        print("=" * 60)
        gateway = GatewayServer(
            host=GATEWAY_HOST,
            port=GATEWAY_PORT,
            token=GATEWAY_TOKEN,
        )
        asyncio.run(gateway.start())


if __name__ == "__main__":
    main()
