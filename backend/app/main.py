"""
main.py — FastAPI 服务入口

启动方式:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

提供:
  HTTP  GET  /health                  健康检查
  HTTP  POST /api/v1/chat             单轮对话 (REST)
  HTTP  POST /hook/agent              Webhook 触发 Agent
  WS         /ws                      WebSocket JSON-RPC 2.0 实时对话

s10 升级:
  - lifespan 初始化 DeliveryQueue + DeliveryRunner
  - DeliveryRunner 后台线程: 扫描队列, 指数退避重试
  - MockDeliveryChannel: 可配置失败率, 演示重试逻辑
  - chat.send 回复走投递队列 (write-ahead)
"""

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

from fastapi import FastAPI                          # noqa: E402
from fastapi.middleware.cors import CORSMiddleware   # noqa: E402

from app.api.v1 import health, chat, webhook         # noqa: E402
from app.cron.store import CronStore, CronRunLog, make_cron_job, compute_next_run_at  # noqa: E402
from app.cron.service import CronService             # noqa: E402
from app.gateway.server import (                     # noqa: E402
    ws_router,
    _heartbeat,
    _heartbeat_agent_fn,
    _heartbeat_broadcast_loop,
    _cron_broadcast_loop,
    _cron_store_instance,
    _cron_run_log,
    _delivery_queue,
    _mock_channel,
)
import app.gateway.server as _server                 # noqa: E402
from app.tools.cron_tools import set_cron_store      # noqa: E402
from app.tools.delivery_tools import set_delivery_queue  # noqa: E402
from app.delivery.runner import DeliveryRunner       # noqa: E402

_WORKSPACE = Path(__file__).resolve().parents[2] / "workspace"
_HEARTBEAT_PATH = _WORKSPACE / "HEARTBEAT.md"
_HEARTBEAT_OK_TOKEN = "HEARTBEAT_OK"
_CRON_DIR = _WORKSPACE / "cron"


def _ensure_heartbeat_md() -> None:
    _WORKSPACE.mkdir(parents=True, exist_ok=True)
    if not _HEARTBEAT_PATH.exists():
        _HEARTBEAT_PATH.write_text(
            "# Heartbeat Instructions\n\n"
            "Check the following and report ONLY if action is needed:\n\n"
            "1. Review today's memory log for any unfinished tasks or pending items.\n"
            "2. If the user mentioned a deadline or reminder, check if it is approaching.\n"
            "3. If there are new daily memories, summarize any actionable items.\n\n"
            f"If nothing needs attention, respond with exactly: {_HEARTBEAT_OK_TOKEN}\n",
            encoding="utf-8",
        )


def _ensure_sample_cron_jobs(store: CronStore) -> None:
    """如果 store 为空, 创建示例 cron job."""
    if store.load():
        return
    sample = make_cron_job(
        name="demo-every-minute",
        schedule={"kind": "cron", "expr": "* * * * *"},
        payload={"kind": "agent_turn", "message": (
            "This is a scheduled check. Briefly state: "
            "'Cron check at [current time]. All systems nominal.' "
            "Keep it under 20 words."
        )},
        job_id="demo-cron",
    )
    sample["state"]["next_run_at"] = compute_next_run_at(sample["schedule"], __import__("time").time())

    sample_every = make_cron_job(
        name="demo-every-90s",
        schedule={
            "kind": "every",
            "every_seconds": 90,
            "anchor": datetime.now().astimezone().isoformat(),
        },
        payload={"kind": "agent_turn", "message": (
            "This is an interval check (every 90s). "
            "Reply with a very short status update (under 15 words)."
        )},
        enabled=False,
        job_id="demo-every",
    )
    store.save([sample, sample_every])


def _single_turn_agent_fn(prompt: str) -> str:
    """单轮无工具调用, 供 CronService 使用."""
    return _heartbeat_agent_fn(prompt)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动
    _ensure_heartbeat_md()

    # 初始化 Cron
    _CRON_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_sample_cron_jobs(_cron_store_instance)
    set_cron_store(_cron_store_instance)

    cron_service = CronService(
        store=_cron_store_instance,
        run_log=_cron_run_log,
        agent_fn_factory=lambda: _single_turn_agent_fn,
    )
    _server._cron_service = cron_service

    # 初始化 Delivery
    set_delivery_queue(_delivery_queue)
    delivery_runner = DeliveryRunner(
        queue=_delivery_queue,
        deliver_fn=lambda ch, to, text: _mock_channel.send(to, text),
    )
    _server._delivery_runner = delivery_runner

    # 启动后台线程
    _heartbeat.start(_heartbeat_agent_fn)
    cron_service.start()
    delivery_runner.start()

    # 启动广播协程
    heartbeat_task = asyncio.create_task(_heartbeat_broadcast_loop())
    cron_task = asyncio.create_task(_cron_broadcast_loop())

    yield

    # 关闭
    heartbeat_task.cancel()
    cron_task.cancel()
    _heartbeat.stop()
    cron_service.stop()
    delivery_runner.stop()


app = FastAPI(
    title="Mini-Claw Gateway",
    description="LangChain + DeepSeek multi-channel AI gateway",
    version="0.10.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# HTTP 路由
app.include_router(health.router)
app.include_router(chat.router,    prefix="/api/v1")
app.include_router(webhook.router, prefix="/hook")

# WebSocket 路由
app.include_router(ws_router)
