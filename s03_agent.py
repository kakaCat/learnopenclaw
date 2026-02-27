"""
s03_agent.py  --  Session Persistence (LangChain + DeepSeek 版本)
"Conversations that survive restarts"

对照 s03_sessions.py 的 Anthropic 版本, 用 LangChain 重写同一个循环.

=== Part 3 of 8: Build OpenClaw from Scratch ===

    s01: agent loop (REPL + LLM)
    s02: tool use  (function calling)
 >> s03: session persistence (stateful across restarts) <<

[KEY INSIGHT]
  和 s03_sessions.py 完全一致的持久化层:
  - session key: 唯一标识一个会话
  - JSONL transcript: 只追加的完整消息日志
  - session store: JSON 文件, 记录所有会话的元数据索引

  LangChain 版本的差异:
  - 消息用 HumanMessage / AIMessage / ToolMessage 对象 (而非 dict)
  - _rebuild_history 返回 LangChain 消息列表
  - tool_result 用 ToolMessage (而非 user role dict)

[ARCHITECTURE]

              sessions.json (metadata index)
                   |
User --> Agent Loop --> SessionStore --> transcripts/
                   |                      session_abc.jsonl
              load/save                   session_def.jsonl

[COMMANDS]
  /new           -- 创建新会话
  /sessions      -- 列出所有会话
  /switch <key>  -- 切换到指定会话
  /history       -- 显示当前会话历史
  /quit          -- 退出

[TOOLS]
  本节的工具: read_file, list_directory, get_current_time

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    DEEPSEEK_BASE_URL=https://api.deepseek.com   # 可选
    DEEPSEEK_MODEL=deepseek-chat                  # 可选
"""

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL    = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPT = """\
You are a helpful assistant with access to local tools.
You can read files and list directories on the user's machine.
Keep answers concise. When using tools, explain what you found."""

# 会话数据存储在 workspace 目录下
WORKSPACE_DIR   = Path(__file__).resolve().parent.parent / "workspace"
SESSIONS_DIR    = WORKSPACE_DIR / ".sessions"
SESSIONS_INDEX  = SESSIONS_DIR / "sessions.json"
TRANSCRIPTS_DIR = SESSIONS_DIR / "transcripts"

# 允许工具读取的目录 (安全边界)
ALLOWED_ROOT = WORKSPACE_DIR

# ---------------------------------------------------------------------------
# 工具实现 (LangChain @tool 装饰器)
# ---------------------------------------------------------------------------


def _resolve_safe_path(relative: str) -> Path:
    """将相对路径解析为绝对路径, 并检查是否在允许范围内."""
    target = (ALLOWED_ROOT / relative).resolve()
    if not str(target).startswith(str(ALLOWED_ROOT.resolve())):
        raise PermissionError(f"Access denied: {relative} is outside workspace")
    return target


@tool
def read_file(path: str) -> str:
    """Read the contents of a file. Path must be within the workspace directory."""
    try:
        target = _resolve_safe_path(path)
        if not target.is_file():
            return f"Error: file not found: {path}"
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > 10000:
            return content[:10000] + "\n... [truncated]"
        return content
    except PermissionError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def list_directory(path: str = ".") -> str:
    """List files and directories at the given path. Path must be within the workspace directory."""
    try:
        target = _resolve_safe_path(path)
        if not target.is_dir():
            return f"Error: not a directory: {path}"
        entries = []
        for entry in sorted(target.iterdir()):
            if entry.name.startswith("."):
                continue
            kind = "dir" if entry.is_dir() else "file"
            size = entry.stat().st_size if entry.is_file() else 0
            entries.append(f"  [{kind}] {entry.name}" + (f"  ({size} bytes)" if size else ""))
        return "\n".join(entries) if entries else "(empty directory)"
    except PermissionError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


TOOLS = [read_file, list_directory, get_current_time]

TOOL_HANDLERS: dict = {
    "read_file": read_file,
    "list_directory": list_directory,
    "get_current_time": get_current_time,
}

# ---------------------------------------------------------------------------
# LLM (绑定工具)
# ---------------------------------------------------------------------------

llm = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)

llm_with_tools = llm.bind_tools(TOOLS)

# ---------------------------------------------------------------------------
# SessionStore -- 会话持久化的核心
# ---------------------------------------------------------------------------
# 和 s03_sessions.py 的 SessionStore 完全一致, 只有一处差异:
#   _rebuild_history 返回 LangChain 消息对象列表, 而非 Anthropic dict 列表.
#
# LangChain 消息类型映射:
#   type=user        -> HumanMessage(content=...)
#   type=assistant   -> AIMessage(content=...)
#   type=tool_use    -> 累积后合并进 AIMessage(tool_calls=[...])
#   type=tool_result -> ToolMessage(content=..., tool_call_id=...)
# ---------------------------------------------------------------------------


class SessionStore:
    """管理会话的持久化存储."""

    def __init__(
        self,
        store_path: Path | None = None,
        transcript_dir: Path | None = None,
    ):
        self.store_path = store_path or SESSIONS_INDEX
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
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        transcript_file = f"{session_key.replace(':', '_')}_{session_id}.jsonl"

        metadata = {
            "session_key": session_key,
            "session_id": session_id,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "transcript_file": transcript_file,
        }

        self._index[session_key] = metadata
        self._save_index()

        self.append_transcript(session_key, {
            "type": "session",
            "id": session_id,
            "key": session_key,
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
        history = self._rebuild_history(metadata["transcript_file"])

        return {"metadata": metadata, "history": history}

    def save_turn(self, session_key: str, user_msg: str, ai_message: AIMessage) -> None:
        """保存一轮对话 (用户消息 + AIMessage).

        和 s03_sessions.py 的差异:
          - assistant_blocks 换成 AIMessage 对象
          - tool_calls 从 ai_message.tool_calls 提取
        """
        if session_key not in self._index:
            self.create_session(session_key)

        now = datetime.now(timezone.utc).isoformat()

        self.append_transcript(session_key, {
            "type": "user",
            "content": user_msg,
            "ts": now,
        })

        # 记录工具调用
        for tc in ai_message.tool_calls or []:
            self.append_transcript(session_key, {
                "type": "tool_use",
                "name": tc["name"],
                "tool_use_id": tc["id"],
                "input": tc["args"],
                "ts": now,
            })

        # 记录文本回复 (如果有)
        if ai_message.content:
            self.append_transcript(session_key, {
                "type": "assistant",
                "content": ai_message.content,
                "ts": now,
            })

        metadata = self._index[session_key]
        metadata["updated_at"] = now
        metadata["message_count"] = metadata.get("message_count", 0) + 1
        self._save_index()

    def save_tool_result(self, session_key: str, tool_call_id: str, output: str) -> None:
        """保存工具调用结果到 transcript."""
        now = datetime.now(timezone.utc).isoformat()
        self.append_transcript(session_key, {
            "type": "tool_result",
            "tool_use_id": tool_call_id,
            "output": output,
            "ts": now,
        })

    # -- Transcript (JSONL) 操作 --

    def append_transcript(self, session_key: str, entry: dict) -> None:
        metadata = self._index.get(session_key)
        if not metadata:
            return
        filepath = self.transcript_dir / metadata["transcript_file"]
        line = json.dumps(entry, ensure_ascii=False)
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _rebuild_history(self, transcript_file: str) -> list:
        """从 JSONL 文件重建 LangChain 消息列表.

        映射关系:
          type=user        -> HumanMessage
          type=assistant   -> AIMessage(content=...)
          type=tool_use    -> 累积, 合并为 AIMessage(tool_calls=[...])
          type=tool_result -> ToolMessage(content=..., tool_call_id=...)
        """
        filepath = self.transcript_dir / transcript_file
        if not filepath.exists():
            return []

        messages: list = []
        pending_tool_calls: list[dict] = []

        for line in filepath.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            entry_type = entry.get("type")

            if entry_type == "session":
                continue

            if entry_type == "user":
                # 如果有未处理的 tool_use, 先刷出 AIMessage
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(HumanMessage(content=entry.get("content", "")))

            elif entry_type == "assistant":
                # 如果有未处理的 tool_use, 先刷出
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(AIMessage(content=entry.get("content", "")))

            elif entry_type == "tool_use":
                # 累积工具调用, 等待一起刷出
                pending_tool_calls.append({
                    "name": entry.get("name", ""),
                    "args": entry.get("input", {}),
                    "id": entry.get("tool_use_id", ""),
                    "type": "tool_call",
                })

            elif entry_type == "tool_result":
                # tool_result 需要先刷出 pending tool_calls 作为 AIMessage
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(ToolMessage(
                    content=entry.get("output", ""),
                    tool_call_id=entry.get("tool_use_id", ""),
                ))

        # 刷出最后的 pending tool_calls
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


# ---------------------------------------------------------------------------
# 核心: Agent 循环 (带会话持久化)
# ---------------------------------------------------------------------------
# 和 s02_agent.py 的区别:
#   1. 每轮对话前, 从 SessionStore 加载历史 (LangChain 消息列表)
#   2. 每轮对话后, 保存到 SessionStore
#   3. 工具调用结果也被持久化
#
# 和 s03_sessions.py 的区别:
#   - 消息用 LangChain 对象 (HumanMessage/AIMessage/ToolMessage)
#   - finish_reason 是 "stop" / "tool_calls" (而非 "end_turn" / "tool_use")
#   - 每个 ToolMessage 单独追加 (而非打包成一条 user 消息)
# ---------------------------------------------------------------------------


def agent_loop(
    user_input: str,
    session_key: str,
    session_store: SessionStore,
) -> str:
    """处理一轮用户输入, 调用 LLM (含工具循环), 返回最终文本回复.

    完整流程:
    1. 从 session_store 加载历史 messages (LangChain 格式)
    2. 追加 SystemMessage + 本轮 HumanMessage
    3. 调用 LLM, 处理工具调用循环
    4. 保存本轮消息到 session_store
    5. 返回最终文本
    """
    # 加载会话历史 (LangChain 消息列表)
    session_data = session_store.load_session(session_key)
    messages: list = [SystemMessage(content=SYSTEM_PROMPT)] + session_data["history"]

    # 追加用户消息
    messages.append(HumanMessage(content=user_input))

    # 工具调用循环
    while True:
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        finish_reason = response.response_metadata.get("finish_reason", "stop")

        if finish_reason == "tool_calls" and response.tool_calls:
            # 持久化: 用户消息 + 本次 AIMessage (含 tool_calls)
            session_store.save_turn(session_key, user_input, response)
            # 清空 user_input, 避免后续循环重复保存
            user_input = ""

            # 执行每个工具调用
            for tool_call in response.tool_calls:
                name    = tool_call["name"]
                args    = tool_call["args"]
                call_id = tool_call["id"]

                print(f"  [tool] {name}({json.dumps(args, ensure_ascii=False)})")

                handler = TOOL_HANDLERS.get(name)
                if handler is None:
                    result = f"Error: Unknown tool '{name}'"
                else:
                    try:
                        result = handler.invoke(args)
                    except Exception as exc:
                        result = f"Error: {name} failed: {exc}"

                # 持久化工具结果
                session_store.save_tool_result(session_key, call_id, str(result))

                # 追加 ToolMessage
                messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=call_id,
                ))

            continue

        # 没有更多工具调用, 提取最终文本
        final_text = response.content if isinstance(response.content, str) else ""

        # 如果 user_input 还没保存 (本轮没有工具调用), 现在保存
        if user_input:
            session_store.save_turn(session_key, user_input, response)

        return final_text


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def generate_session_key(agent_id: str = "main", channel: str = "cli", peer: str = "user") -> str:
    return f"{agent_id}:{channel}:{peer}"


def format_session_summary(meta: dict) -> str:
    key     = meta.get("session_key", "?")
    updated = meta.get("updated_at", "?")
    count   = meta.get("message_count", 0)
    if len(updated) > 19:
        updated = updated[:19]
    return f"  {key}  ({count} msgs, last: {updated})"


def print_session_history(session_store: SessionStore, session_key: str) -> None:
    """打印会话历史的可读版本 (LangChain 消息格式)."""
    session_data = session_store.load_session(session_key)
    messages = session_data["history"]
    if not messages:
        print("  (empty session)")
        return
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            print(f"  [user] {text}")
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  [assistant:tool_use] {tc['name']}(...)")
            if msg.content:
                text = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
                print(f"  [assistant] {text}")
        elif isinstance(msg, ToolMessage):
            text = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            print(f"  [tool_result] {text}")


# ---------------------------------------------------------------------------
# REPL 主循环
# ---------------------------------------------------------------------------


def main() -> None:
    if not DEEPSEEK_API_KEY:
        print("Error: DEEPSEEK_API_KEY not set.")
        print("Add DEEPSEEK_API_KEY=sk-... to your .env file.")
        sys.exit(1)

    session_store = SessionStore()
    current_key   = generate_session_key()

    session_data = session_store.load_session(current_key)
    msg_count    = session_data["metadata"].get("message_count", 0)

    print("=" * 60)
    print("  claw0 s03: Session Persistence (LangChain)")
    print("  Model:", DEEPSEEK_MODEL, " via ", DEEPSEEK_BASE_URL)
    print("  Session:", current_key)
    if msg_count > 0:
        print(f"  Restored: {msg_count} previous turns")
    print()
    print("  Commands:")
    print("    /new              Create a new session")
    print("    /sessions         List all sessions")
    print("    /switch <key>     Switch to session")
    print("    /history          Show current session history")
    print("    /delete <key>     Delete a session")
    print("    /quit             Exit")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input(f"[{current_key}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("Bye.")
            break

        if user_input == "/new":
            ts_suffix   = datetime.now(timezone.utc).strftime("%H%M%S")
            current_key = generate_session_key(peer=f"user_{ts_suffix}")
            session_store.create_session(current_key)
            print(f"  New session: {current_key}")
            continue

        if user_input == "/sessions":
            sessions = session_store.list_sessions()
            if not sessions:
                print("  (no sessions)")
            else:
                print(f"  {len(sessions)} session(s):")
                for meta in sessions:
                    marker = " *" if meta["session_key"] == current_key else ""
                    print(format_session_summary(meta) + marker)
            continue

        if user_input.startswith("/switch"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("  Usage: /switch <session_key>")
                continue
            target_key = parts[1].strip()
            if not session_store.session_exists(target_key):
                print(f"  Session not found: {target_key}")
                print("  Use /sessions to list available sessions.")
                continue
            current_key = target_key
            meta = session_store.load_session(current_key)["metadata"]
            print(f"  Switched to: {current_key} ({meta.get('message_count', 0)} msgs)")
            continue

        if user_input == "/history":
            print(f"  Session: {current_key}")
            print_session_history(session_store, current_key)
            continue

        if user_input.startswith("/delete"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("  Usage: /delete <session_key>")
                continue
            target_key = parts[1].strip()
            if target_key == current_key:
                print("  Cannot delete the current session. Switch first.")
                continue
            if session_store.delete_session(target_key):
                print(f"  Deleted: {target_key}")
            else:
                print(f"  Session not found: {target_key}")
            continue

        if user_input.startswith("/"):
            print(f"  Unknown command: {user_input}")
            continue

        # -- 调用 agent loop --
        try:
            response = agent_loop(user_input, current_key, session_store)
            print()
            print(response)
            print()
        except Exception as exc:
            print(f"\n  Error: {exc}\n")


if __name__ == "__main__":
    main()

