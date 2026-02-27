"""
POST /api/v1/chat — HTTP 单轮对话

请求体:
    {"text": "hello", "session_key": "main:cli:user"}

响应:
    {"text": "...", "session_key": "...", "message_count": 3}

适用场景: webhook 回调、脚本调用、不需要实时流式的场景.
实时对话请使用 WebSocket /ws.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from app.agents.chat_agent import ChatAgent
from app.gateway.core import build_session_key

router = APIRouter()

# 每个进程共享一个 ChatAgent (共享 SessionStore)
_agent = ChatAgent()


class ChatRequest(BaseModel):
    text: str
    session_key: str | None = None


class ChatResponse(BaseModel):
    text: str
    session_key: str
    message_count: int


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    session_key = req.session_key or build_session_key("http", "anonymous")
    text = await _agent.asend(req.text, session_key)
    meta = _agent._store.load_session(session_key)["metadata"]
    return ChatResponse(
        text=text,
        session_key=session_key,
        message_count=meta.get("message_count", 0),
    )
