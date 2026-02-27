"""
Gateway Server — FastAPI WebSocket + JSON-RPC 2.0

s10 升级: 在 s09 基础上增加 Delivery Queue 可靠投递支持.

端点: ws://host:port/ws

JSON-RPC 2.0 方法:
  health              — 健康检查 (含心跳 + cron + delivery 状态)
  chat.send           — 发送消息给 Agent (自动路由, 回复走投递队列)
  chat.history        — 获取会话历史
  channels.status     — 通道状态
  identify            — 客户端声明通道和身份信息
  routing.resolve     — 诊断: 查看消息会路由到哪个 Agent
  routing.bindings    — 列出所有绑定规则
  sessions.list       — 列出所有活跃会话
  memory.search       — 搜索指定 session 的记忆
  memory.write        — 向指定 session 写入记忆
  heartbeat.status    — 查看心跳运行状态
  heartbeat.trigger   — 手动触发一次心跳
  cron.create         — 创建 cron job
  cron.list           — 列出所有 cron job
  cron.delete         — 删除 cron job
  cron.trigger        — 手动触发 cron job
  cron.log            — 查看最近执行日志
  delivery.enqueue    — 手动入队一条消息 (新增)
  delivery.status     — 查看投递队列状态 (新增)
  delivery.failed     — 列出 failed/ 目录条目 (新增)
  delivery.retry      — 将 failed/ 移回队列重试 (新增)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.agents.chat_agent import ChatAgent
from app.cron.store import CronStore, CronRunLog
from app.cron.service import CronService
from app.heartbeat.runner import HeartbeatRunner, HEARTBEAT_OK_TOKEN
from app.memory.store import get_memory_store
from app.routing import MessageRouter, load_routing_config
from app.sessions.store import SessionStore
from app.soul.system import SoulSystem
from app.services.llm_service import LLMService
from app.tools.cron_tools import cron_create, cron_list, cron_delete, set_cron_store
from app.delivery.queue import DeliveryQueue, MAX_RETRIES
from app.delivery.runner import DeliveryRunner
from app.delivery.mock_channel import MockDeliveryChannel

log = logging.getLogger("gateway.server")

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "60"))
WORKSPACE_DIR = Path(__file__).resolve().parents[3] / "workspace"
CRON_DIR = WORKSPACE_DIR / "cron"

# ---------------------------------------------------------------------------
# JSON-RPC 2.0 helpers
# ---------------------------------------------------------------------------

JSONRPC_VERSION = "2.0"

PARSE_ERROR      = -32700
INVALID_REQUEST  = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR   = -32603
AUTH_ERROR       = -32000


def make_result(req_id: Any, result: Any) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result})


def make_error(req_id: Any, code: int, message: str) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": {"code": code, "message": message}})


def make_event(event_type: str, payload: dict[str, Any]) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "method": "event", "params": {"type": event_type, **payload}})


# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------

class ConnectionManager:
    def __init__(self) -> None:
        self._connections: dict[str, WebSocket] = {}

    def add(self, client_id: str, ws: WebSocket) -> None:
        self._connections[client_id] = ws

    def remove(self, client_id: str) -> None:
        self._connections.pop(client_id, None)

    async def broadcast(self, message: str) -> None:
        if not self._connections:
            return
        results = await asyncio.gather(
            *[ws.send_text(message) for ws in self._connections.values()],
            return_exceptions=True,
        )
        for r in results:
            if isinstance(r, Exception):
                log.warning("broadcast error: %s", r)

    @property
    def count(self) -> int:
        return len(self._connections)


# ---------------------------------------------------------------------------
# Client state
# ---------------------------------------------------------------------------

@dataclass
class ClientState:
    client_id: str
    channel: str = "websocket"
    sender: str = ""
    peer_kind: str = "direct"
    guild_id: str = ""
    account_id: str = ""
    connected_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------

_manager    = ConnectionManager()
_store      = SessionStore()
_start_time = time.time()

_soul = SoulSystem()
_soul.ensure_sample_soul()

_config_path = os.getenv("ROUTING_CONFIG")
_agents, _bindings, _default_agent, _dm_scope = load_routing_config(_config_path)
_router = MessageRouter(_agents, _bindings, _default_agent, _dm_scope)

_agent_cache: dict[str, ChatAgent] = {}

# 互斥锁: 心跳和用户消息共享
_lane_lock = threading.Lock()

# 心跳运行器 (start() 在 lifespan 中调用)
_heartbeat = HeartbeatRunner(
    workspace_dir=WORKSPACE_DIR,
    lock=_lane_lock,
    interval=HEARTBEAT_INTERVAL,
)

# Cron 组件 (在 lifespan 中初始化)
CRON_DIR.mkdir(parents=True, exist_ok=True)
_cron_store_instance = CronStore(CRON_DIR / "jobs.json")
_cron_run_log = CronRunLog(CRON_DIR / "run-log.jsonl")
_cron_service: CronService | None = None

# Delivery 组件 (在 lifespan 中初始化)
_DELIVERY_DIR = WORKSPACE_DIR / "delivery-queue"
_delivery_queue = DeliveryQueue(_DELIVERY_DIR)
_delivery_runner: DeliveryRunner | None = None
_mock_channel = MockDeliveryChannel(name="mock", fail_rate=0.0)


def _get_agent(agent_id: str) -> ChatAgent:
    if agent_id not in _agent_cache:
        agent_cfg = _router.agents.get(agent_id) or _router.agents[_router.default_agent]
        _agent_cache[agent_id] = ChatAgent(
            session_store=_store,
            system_prompt=agent_cfg.system_prompt,
            agent_id=agent_cfg.id,
        )
    return _agent_cache[agent_id]


# ---------------------------------------------------------------------------
# 心跳专用 agent 函数 (同步, 无工具, 单轮)
# ---------------------------------------------------------------------------

def _heartbeat_agent_fn(prompt: str) -> str:
    """心跳使用单轮无工具调用, 降低 token 消耗, 避免副作用."""
    from app.agents.chat_agent import _build_system_prompt
    from langchain_core.messages import HumanMessage, SystemMessage
    try:
        llm = LLMService().get_llm()  # 无工具绑定
        system_prompt = _build_system_prompt("main", "global")
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ]
        response = llm.invoke(messages)
        return response.content if isinstance(response.content, str) else ""
    except Exception as exc:
        log.error("heartbeat agent error: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# 心跳广播后台任务
# ---------------------------------------------------------------------------

async def _heartbeat_broadcast_loop() -> None:
    """定期检查心跳输出队列, 广播给所有连接的客户端."""
    while True:
        await asyncio.sleep(1.0)
        msgs = _heartbeat.drain_output()
        for msg in msgs:
            await _manager.broadcast(make_event("heartbeat.message", {"text": msg}))


async def _cron_broadcast_loop() -> None:
    """定期检查 cron 输出队列, 广播给所有连接的客户端."""
    while True:
        await asyncio.sleep(1.0)
        if _cron_service is not None:
            msgs = _cron_service.drain_output()
            for msg in msgs:
                await _manager.broadcast(make_event("cron.message", {"text": msg}))


# ---------------------------------------------------------------------------
# FastAPI WebSocket router
# ---------------------------------------------------------------------------

ws_router = APIRouter()

GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "")


def _authenticate(headers: Any) -> bool:
    if not GATEWAY_TOKEN:
        return True
    auth = headers.get("authorization", "")
    parts = auth.split(" ", 1)
    return len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip() == GATEWAY_TOKEN


@ws_router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    if not _authenticate(ws.headers):
        await ws.close(code=4001, reason="Unauthorized")
        return

    await ws.accept()
    client_id = str(uuid.uuid4())[:8]
    state = ClientState(client_id=client_id, sender=client_id)
    _manager.add(client_id, ws)
    log.info("client %s: connected (total: %d)", client_id, _manager.count)

    await ws.send_text(make_event("connect.welcome", {
        "client_id": client_id,
        "server_time": time.time(),
    }))

    try:
        while True:
            raw = await ws.receive_text()
            await _dispatch(ws, state, raw)
    except WebSocketDisconnect:
        pass
    finally:
        _manager.remove(client_id)
        log.info("client %s: disconnected (total: %d)", client_id, _manager.count)


# ---------------------------------------------------------------------------
# JSON-RPC dispatcher
# ---------------------------------------------------------------------------

async def _dispatch(ws: WebSocket, state: ClientState, raw: str) -> None:
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        await ws.send_text(make_error(None, PARSE_ERROR, "Parse error: invalid JSON"))
        return

    if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC_VERSION:
        await ws.send_text(make_error(msg.get("id"), INVALID_REQUEST, "Invalid JSON-RPC request"))
        return

    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params", {})

    log.info("client %s: -> %s (id=%s)", state.client_id, method, req_id)

    handlers = {
        "health":             _handle_health,
        "chat.send":          _handle_chat_send,
        "chat.history":       _handle_chat_history,
        "channels.status":    _handle_channels_status,
        "identify":           _handle_identify,
        "routing.resolve":    _handle_routing_resolve,
        "routing.bindings":   _handle_routing_bindings,
        "sessions.list":      _handle_sessions_list,
        "memory.search":      _handle_memory_search,
        "memory.write":       _handle_memory_write,
        "heartbeat.status":   _handle_heartbeat_status,
        "heartbeat.trigger":  _handle_heartbeat_trigger,
        "cron.create":        _handle_cron_create,
        "cron.list":          _handle_cron_list,
        "cron.delete":        _handle_cron_delete,
        "cron.trigger":       _handle_cron_trigger,
        "cron.log":           _handle_cron_log,
        "delivery.enqueue":   _handle_delivery_enqueue,
        "delivery.status":    _handle_delivery_status,
        "delivery.failed":    _handle_delivery_failed,
        "delivery.retry":     _handle_delivery_retry,
    }

    handler = handlers.get(method)
    if handler is None:
        await ws.send_text(make_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}"))
        return

    try:
        result = await handler(ws, state, params)
        await ws.send_text(make_result(req_id, result))
    except Exception as exc:
        log.exception("client %s: method %s error", state.client_id, method)
        await ws.send_text(make_error(req_id, INTERNAL_ERROR, str(exc)))


# ---------------------------------------------------------------------------
# RPC 方法实现
# ---------------------------------------------------------------------------

async def _handle_health(ws: WebSocket, state: ClientState, params: dict) -> dict:
    jobs = _cron_store_instance.load()
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - _start_time, 1),
        "connected_clients": _manager.count,
        "agents": list(_router.agents.keys()),
        "heartbeat": _heartbeat.status(),
        "cron": {
            "total_jobs": len(jobs),
            "enabled_jobs": sum(1 for j in jobs if j.get("enabled")),
        },
        "delivery": (
            _delivery_runner.get_stats() if _delivery_runner else {"pending": 0, "failed": 0}
        ),
    }


async def _handle_identify(ws: WebSocket, state: ClientState, params: dict) -> dict:
    state.channel    = params.get("channel", "websocket")
    state.sender     = params.get("sender", state.client_id)
    state.peer_kind  = params.get("peer_kind", "direct")
    state.guild_id   = params.get("guild_id", "")
    state.account_id = params.get("account_id", "")
    log.info("client %s: identified as channel=%s sender=%s kind=%s",
             state.client_id, state.channel, state.sender, state.peer_kind)
    return {"identified": True, "channel": state.channel, "sender": state.sender}


async def _handle_chat_send(ws: WebSocket, state: ClientState, params: dict) -> dict:
    text = params.get("text", "").strip()
    if not text:
        raise ValueError("Parameter 'text' is required and must be non-empty")

    channel    = params.get("channel", state.channel)
    sender     = params.get("sender", state.sender)
    peer_kind  = params.get("peer_kind", state.peer_kind)
    guild_id   = params.get("guild_id", state.guild_id) or None
    account_id = params.get("account_id", state.account_id) or None

    agent_cfg, session_key = _router.resolve(
        channel=channel, sender=sender, peer_kind=peer_kind,
        guild_id=guild_id, account_id=account_id,
    )

    log.info("chat.send: routed to agent=%s session=%s", agent_cfg.id, session_key)

    await ws.send_text(make_event("chat.typing", {
        "session_key": session_key,
        "agent_id": agent_cfg.id,
    }))

    # 主线程阻塞获取锁 (等心跳完成后立即进入, 用户永远优先)
    _lane_lock.acquire()
    try:
        agent = _get_agent(agent_cfg.id)
        assistant_text = await agent.asend(text, session_key)
    finally:
        _lane_lock.release()

    # s10: 回复走投递队列 (write-ahead), 保证可靠投递
    delivery_id = _delivery_queue.enqueue(channel, sender, assistant_text)
    log.info("chat.send: enqueued delivery %s for session=%s", delivery_id[:8], session_key)

    await _manager.broadcast(make_event("chat.done", {
        "session_key": session_key,
        "text": assistant_text,
        "delivery_id": delivery_id,
    }))

    meta = _store.load_session(session_key)["metadata"]
    return {
        "text": assistant_text,
        "agent_id": agent_cfg.id,
        "session_key": session_key,
        "message_count": meta.get("message_count", 0),
        "delivery_id": delivery_id,
    }


async def _handle_chat_history(ws: WebSocket, state: ClientState, params: dict) -> dict:
    session_key = params.get("session_key", "")
    if not session_key:
        raise ValueError("'session_key' is required")
    limit = int(params.get("limit", 50))
    agent = _get_agent(_router.default_agent)
    messages = agent.get_history(session_key)
    total = len(messages)
    if total > limit:
        messages = messages[-limit:]
    return {"session_key": session_key, "messages": messages, "total": total}


async def _handle_channels_status(ws: WebSocket, state: ClientState, params: dict) -> dict:
    return {
        "channels": [
            {"id": "websocket", "status": "connected", "clients": _manager.count},
            {"id": "http",      "status": "listening"},
            {"id": "webhook",   "status": "listening"},
        ]
    }


async def _handle_routing_resolve(ws: WebSocket, state: ClientState, params: dict) -> dict:
    channel    = params.get("channel", "websocket")
    sender     = params.get("sender", "anonymous")
    peer_kind  = params.get("peer_kind", "direct")
    guild_id   = params.get("guild_id")
    account_id = params.get("account_id")
    agent_cfg, session_key = _router.resolve(
        channel=channel, sender=sender, peer_kind=peer_kind,
        guild_id=guild_id, account_id=account_id,
    )
    return {
        "agent_id": agent_cfg.id,
        "agent_model": agent_cfg.model,
        "session_key": session_key,
        "system_prompt_preview": (
            agent_cfg.system_prompt[:100] + "..."
            if len(agent_cfg.system_prompt) > 100
            else agent_cfg.system_prompt
        ),
    }


async def _handle_routing_bindings(ws: WebSocket, state: ClientState, params: dict) -> dict:
    return {
        "bindings": [
            {"channel": b.channel, "account_id": b.account_id, "peer_id": b.peer_id,
             "peer_kind": b.peer_kind, "guild_id": b.guild_id,
             "agent_id": b.agent_id, "priority": b.priority}
            for b in _router.bindings
        ],
        "default_agent": _router.default_agent,
        "dm_scope":      _router.dm_scope,
    }


async def _handle_sessions_list(ws: WebSocket, state: ClientState, params: dict) -> dict:
    return {"sessions": _store.list_sessions()}


async def _handle_memory_search(ws: WebSocket, state: ClientState, params: dict) -> dict:
    session_key = params.get("session_key", "")
    query       = params.get("query", "").strip()
    top_k       = int(params.get("top_k", 5))
    if not query:
        raise ValueError("'query' is required")
    store = get_memory_store(session_key or "global")
    results = store.search_memory(query, top_k=top_k)
    return {"results": results, "total_found": len(results), "session_key": session_key}


async def _handle_memory_write(ws: WebSocket, state: ClientState, params: dict) -> dict:
    session_key = params.get("session_key", "")
    content     = params.get("content", "").strip()
    category    = params.get("category", "general")
    if not content:
        raise ValueError("'content' is required")
    store = get_memory_store(session_key or "global")
    path = store.write_memory(content, category)
    return {"status": "saved", "path": path, "category": category, "session_key": session_key}


async def _handle_heartbeat_status(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """heartbeat.status — 查看心跳运行状态."""
    return _heartbeat.status()


async def _handle_heartbeat_trigger(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """heartbeat.trigger — 手动触发一次心跳 (忽略 interval 限制)."""
    if not _heartbeat._is_enabled():
        return {"triggered": False, "reason": "disabled (no HEARTBEAT.md)"}
    if not _heartbeat._heartbeat_has_content():
        return {"triggered": False, "reason": "HEARTBEAT.md has no actionable content"}

    result = _heartbeat.run_heartbeat_turn(_heartbeat_agent_fn)
    if result:
        await ws.send_text(make_event("heartbeat.message", {"text": result}))
        return {"triggered": True, "output": result}
    return {"triggered": True, "output": None, "reason": "silent or duplicate"}


# ---------------------------------------------------------------------------
# Cron RPC 方法
# ---------------------------------------------------------------------------

async def _handle_cron_create(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """cron.create — 创建 cron job."""
    result_json = cron_create.invoke(params)
    return json.loads(result_json)


async def _handle_cron_list(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """cron.list — 列出所有 cron job."""
    result_json = cron_list.invoke({})
    return json.loads(result_json)


async def _handle_cron_delete(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """cron.delete — 删除 cron job."""
    job_id = params.get("job_id", "")
    if not job_id:
        raise ValueError("'job_id' is required")
    result_json = cron_delete.invoke({"job_id": job_id})
    return json.loads(result_json)


async def _handle_cron_trigger(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """cron.trigger — 手动触发一个 cron job."""
    job_id = params.get("job_id", "")
    if not job_id:
        raise ValueError("'job_id' is required")
    if _cron_service is None:
        return {"triggered": False, "reason": "cron service not started"}
    result = _cron_service.trigger_job(job_id)
    if result is None:
        return {"triggered": False, "reason": f"Job not found: {job_id}"}
    if result["status"] == "ok" and result["response"]:
        await ws.send_text(make_event("cron.message", {
            "text": f"Job '{result['job_name']}': {result['response']}",
            "job_id": job_id,
        }))
    return {
        "triggered": True,
        "job_id": job_id,
        "status": result["status"],
        "response": result.get("response", "")[:500],
        "error": result.get("error"),
        "duration_ms": result.get("duration_ms"),
    }


async def _handle_cron_log(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """cron.log — 查看最近 cron 执行日志."""
    limit = int(params.get("limit", 20))
    entries = _cron_run_log.read_recent(limit=limit)
    return {"entries": entries, "total": len(entries)}


# ---------------------------------------------------------------------------
# Delivery RPC 方法
# ---------------------------------------------------------------------------

async def _handle_delivery_enqueue(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """delivery.enqueue — 手动将一条消息加入投递队列."""
    channel = params.get("channel", "mock")
    to = params.get("to", "")
    text = params.get("text", "").strip()
    if not text:
        raise ValueError("'text' is required")
    delivery_id = _delivery_queue.enqueue(channel, to or state.sender, text)
    return {"status": "enqueued", "delivery_id": delivery_id, "channel": channel}


async def _handle_delivery_status(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """delivery.status — 查看投递队列状态."""
    stats = _delivery_runner.get_stats() if _delivery_runner else {}
    pending = _delivery_queue.load_pending()
    import time as _time
    now = _time.time()
    return {
        "stats": stats,
        "max_retries": MAX_RETRIES,
        "pending_entries": [
            {
                "id": e.id[:12],
                "channel": e.channel,
                "to": e.to,
                "retry_count": e.retry_count,
                "next_retry_in": max(0, round(e.next_retry_at - now)) if e.next_retry_at > now else 0,
            }
            for e in pending
        ],
    }


async def _handle_delivery_failed(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """delivery.failed — 列出 failed/ 目录下的条目."""
    failed = _delivery_queue.load_failed()
    return {
        "failed": [
            {
                "id": e.id[:12],
                "channel": e.channel,
                "to": e.to,
                "retry_count": e.retry_count,
                "last_error": (e.last_error or "")[:100],
            }
            for e in failed
        ],
        "total": len(failed),
    }


async def _handle_delivery_retry(ws: WebSocket, state: ClientState, params: dict) -> dict:
    """delivery.retry — 将 failed/ 下所有条目移回队列重试."""
    count = _delivery_queue.retry_failed()
    return {"status": "ok", "moved_back": count}
