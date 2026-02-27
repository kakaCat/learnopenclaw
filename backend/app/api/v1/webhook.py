"""
POST /hook/agent — Webhook 触发 Agent

外部系统 (Telegram Bot、Slack、CI 等) 通过此接口触发 Agent 运行.

请求体:
    {"text": "run daily report", "session_key": "webhook:ci"}

响应:
    {"text": "...", "session_key": "..."}
"""

from fastapi import APIRouter
from pydantic import BaseModel

from app.agents.chat_agent import ChatAgent
from app.gateway.core import build_session_key

router = APIRouter()

_agent = ChatAgent()


class WebhookRequest(BaseModel):
    text: str
    session_key: str | None = None


@router.post("/agent")
async def hook_agent(req: WebhookRequest) -> dict:
    if not req.text:
        return {"error": "Missing 'text' field"}
    session_key = req.session_key or build_session_key("webhook", "default")
    reply = await _agent.asend(req.text, session_key)
    return {"text": reply, "session_key": session_key}
