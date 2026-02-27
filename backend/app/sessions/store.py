"""
SessionStore — JSONL 会话持久化

和 s03_agent.py 的 SessionStore 完全一致, 提取为独立模块.

存储结构:
  workspace/.sessions/
    sessions.json          # 元数据索引
    transcripts/
      main_cli_user_abc.jsonl   # 每个会话一个 JSONL 文件
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------------------
# 默认路径 (可通过构造函数覆盖)
# ---------------------------------------------------------------------------

_BASE = Path(__file__).resolve().parents[3]
WORKSPACE_DIR   = _BASE / "workspace"
SESSIONS_DIR    = WORKSPACE_DIR / ".sessions"
SESSIONS_INDEX  = SESSIONS_DIR / "sessions.json"
TRANSCRIPTS_DIR = SESSIONS_DIR / "transcripts"


class SessionStore:
    """管理会话的持久化存储."""

    def __init__(
        self,
        store_path: Path | None = None,
        transcript_dir: Path | None = None,
    ):
        self.store_path     = store_path or SESSIONS_INDEX
        self.transcript_dir = transcript_dir or TRANSCRIPTS_DIR

        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)

        self._index: dict[str, dict] = self._load_index()

    # -- 索引文件操作 --

    def _load_index(self) -> dict[str, dict]:
        if not self.store_path.exists():
            return {}
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
        return {}

    def _save_index(self) -> None:
        self.store_path.write_text(
            json.dumps(self._index, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # -- 会话生命周期 --

    def create_session(self, session_key: str) -> dict:
        session_id      = uuid.uuid4().hex[:12]
        now             = datetime.now(timezone.utc).isoformat()
        transcript_file = f"{session_key.replace(':', '_')}_{session_id}.jsonl"

        metadata = {
            "session_key":     session_key,
            "session_id":      session_id,
            "created_at":      now,
            "updated_at":      now,
            "message_count":   0,
            "transcript_file": transcript_file,
        }

        self._index[session_key] = metadata
        self._save_index()

        self.append_transcript(session_key, {
            "type":    "session",
            "id":      session_id,
            "key":     session_key,
            "created": now,
        })

        return metadata

    def load_session(self, session_key: str) -> dict:
        """加载会话, 返回 {metadata, history}.

        history 是 LangChain 消息对象列表.
        如果会话不存在, 自动创建.
        """
        if session_key not in self._index:
            metadata = self.create_session(session_key)
            return {"metadata": metadata, "history": []}

        metadata = self._index[session_key]
        history  = self._rebuild_history(metadata["transcript_file"])
        return {"metadata": metadata, "history": history}

    def save_turn(self, session_key: str, user_msg: str, ai_message: AIMessage) -> None:
        """保存一轮对话 (用户消息 + AIMessage)."""
        if session_key not in self._index:
            self.create_session(session_key)

        now = datetime.now(timezone.utc).isoformat()

        self.append_transcript(session_key, {
            "type":    "user",
            "content": user_msg,
            "ts":      now,
        })

        for tc in ai_message.tool_calls or []:
            self.append_transcript(session_key, {
                "type":        "tool_use",
                "name":        tc["name"],
                "tool_use_id": tc["id"],
                "input":       tc["args"],
                "ts":          now,
            })

        if ai_message.content:
            self.append_transcript(session_key, {
                "type":    "assistant",
                "content": ai_message.content,
                "ts":      now,
            })

        metadata = self._index[session_key]
        metadata["updated_at"]    = now
        metadata["message_count"] = metadata.get("message_count", 0) + 1
        self._save_index()

    def save_tool_result(self, session_key: str, tool_call_id: str, output: str) -> None:
        """保存工具调用结果到 transcript."""
        now = datetime.now(timezone.utc).isoformat()
        self.append_transcript(session_key, {
            "type":        "tool_result",
            "tool_use_id": tool_call_id,
            "output":      output,
            "ts":          now,
        })

    # -- Transcript (JSONL) 操作 --

    def append_transcript(self, session_key: str, entry: dict) -> None:
        metadata = self._index.get(session_key)
        if not metadata:
            return
        filepath = self.transcript_dir / metadata["transcript_file"]
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _rebuild_history(self, transcript_file: str) -> list:
        """从 JSONL 重建 LangChain 消息列表.

        type=user        -> HumanMessage
        type=assistant   -> AIMessage(content=...)
        type=tool_use    -> 累积, 合并为 AIMessage(tool_calls=[...])
        type=tool_result -> ToolMessage(content=..., tool_call_id=...)
        """
        filepath = self.transcript_dir / transcript_file
        if not filepath.exists():
            return []

        messages: list             = []
        pending_tool_calls: list   = []

        for line in filepath.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            t = entry.get("type")

            if t == "session":
                continue

            elif t == "user":
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(HumanMessage(content=entry.get("content", "")))

            elif t == "assistant":
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(AIMessage(content=entry.get("content", "")))

            elif t == "tool_use":
                pending_tool_calls.append({
                    "name": entry.get("name", ""),
                    "args": entry.get("input", {}),
                    "id":   entry.get("tool_use_id", ""),
                    "type": "tool_call",
                })

            elif t == "tool_result":
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(ToolMessage(
                    content=entry.get("output", ""),
                    tool_call_id=entry.get("tool_use_id", ""),
                ))

        if pending_tool_calls:
            messages.append(AIMessage(content="", tool_calls=pending_tool_calls))

        return messages

    # -- 列举 / 查询 --

    def list_sessions(self) -> list[dict]:
        sessions = list(self._index.values())
        sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
        return sessions

    def session_exists(self, session_key: str) -> bool:
        return session_key in self._index

    def delete_session(self, session_key: str) -> bool:
        if session_key not in self._index:
            return False
        metadata = self._index.pop(session_key)
        self._save_index()
        filepath = self.transcript_dir / metadata["transcript_file"]
        if filepath.exists():
            filepath.unlink()
        return True

    # -- 辅助 --

    def format_summary(self, meta: dict) -> str:
        key     = meta.get("session_key", "?")
        updated = meta.get("updated_at", "?")[:19]
        count   = meta.get("message_count", 0)
        return f"  {key}  ({count} msgs, last: {updated})"
