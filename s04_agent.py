"""
s04_agent.py  --  Multi-Channel Abstraction (LangChain + DeepSeek 版本)
"Same brain, many mouths"

对照 s04_multi_channel.py 的 Anthropic 版本, 用 LangChain 重写同一个循环.

=== Part 4 of 8: Build OpenClaw from Scratch ===

    s01: agent loop (REPL + LLM)
    s02: tool use  (function calling)
    s03: session persistence
 >> s04: multi-channel abstraction <<
    s05: ...

[KEY INSIGHT]
  和 s04_multi_channel.py 完全一致的多通道架构:
  - InboundMessage: 统一的入站消息格式
  - Channel ABC: 通道插件抽象基类
  - CLIChannel / FileChannel / MockTelegramChannel: 三种通道实现
  - ChannelRegistry: 通道注册表
  - Gateway: 多通道消息分发

  LangChain 版本的差异:
  - 消息用 HumanMessage / AIMessage / ToolMessage 对象
  - SessionStore._rebuild_history 返回 LangChain 消息列表
  - agent_loop 使用 llm_with_tools.invoke()

[ARCHITECTURE]

  Telegram     Discord      CLI       File (webhook sim)
     |            |           |            |
     v            v           v            v
  +------------ ChannelRegistry -----------+
  |          receive() / send()            |
  +----------------------------------------+
                    |
              InboundMessage
                    |
           Agent Loop + SessionStore (LangChain)
                    |
              response text
                    |
  +----------------------------------------+
  |     channel.send(chunked text)         |
  +------------ ChannelRegistry -----------+

[COMMANDS]
  /channels        -- 列出已注册通道
  /poll            -- 手动触发一次全通道轮询
  /send <ch> <msg> -- 通过指定通道发送消息 (测试用)
  /new             -- 创建新会话
  /sessions        -- 列出所有会话
  /history         -- 显示当前会话历史
  /quit            -- 退出

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    DEEPSEEK_BASE_URL=https://api.deepseek.com   # 可选
    DEEPSEEK_MODEL=deepseek-chat                  # 可选
"""

import json
import os
import sys
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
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

WORKSPACE_DIR   = Path(__file__).resolve().parent.parent / "workspace"
SESSIONS_DIR    = WORKSPACE_DIR / ".sessions"
SESSIONS_INDEX  = SESSIONS_DIR / "sessions.json"
TRANSCRIPTS_DIR = SESSIONS_DIR / "transcripts"
ALLOWED_ROOT    = WORKSPACE_DIR

# FileChannel 的监视文件 (模拟 webhook 接收)
FILE_CHANNEL_INBOX  = WORKSPACE_DIR / ".channels" / "file_inbox.txt"
FILE_CHANNEL_OUTBOX = WORKSPACE_DIR / ".channels" / "file_outbox.txt"

# MockTelegramChannel 的监视文件
MOCK_TELEGRAM_INBOX  = WORKSPACE_DIR / ".channels" / "telegram_inbox.txt"
MOCK_TELEGRAM_OUTBOX = WORKSPACE_DIR / ".channels" / "telegram_outbox.txt"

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
# SessionStore (从 s03_agent.py 继承, 完整复制以保持 self-contained)
# ---------------------------------------------------------------------------
#
# 和 s03_agent.py 完全一致, 只是路径常量使用本文件的配置.
# _rebuild_history 返回 LangChain 消息对象列表.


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
        """加载会话, 返回 {metadata, history}. history 是 LangChain 消息列表."""
        if session_key not in self._index:
            metadata = self.create_session(session_key)
            return {"metadata": metadata, "history": []}
        metadata = self._index[session_key]
        history = self._rebuild_history(metadata["transcript_file"])
        return {"metadata": metadata, "history": history}

    def save_turn(self, session_key: str, user_msg: str, ai_message: AIMessage) -> None:
        """保存一轮对话 (用户消息 + AIMessage)."""
        if session_key not in self._index:
            self.create_session(session_key)
        now = datetime.now(timezone.utc).isoformat()
        self.append_transcript(session_key, {
            "type": "user",
            "content": user_msg,
            "ts": now,
        })
        for tc in ai_message.tool_calls or []:
            self.append_transcript(session_key, {
                "type": "tool_use",
                "name": tc["name"],
                "tool_use_id": tc["id"],
                "input": tc["args"],
                "ts": now,
            })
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
        now = datetime.now(timezone.utc).isoformat()
        self.append_transcript(session_key, {
            "type": "tool_result",
            "tool_use_id": tool_call_id,
            "output": output,
            "ts": now,
        })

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
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(HumanMessage(content=entry.get("content", "")))

            elif entry_type == "assistant":
                if pending_tool_calls:
                    messages.append(AIMessage(content="", tool_calls=pending_tool_calls))
                    pending_tool_calls = []
                messages.append(AIMessage(content=entry.get("content", "")))

            elif entry_type == "tool_use":
                pending_tool_calls.append({
                    "name": entry.get("name", ""),
                    "args": entry.get("input", {}),
                    "id": entry.get("tool_use_id", ""),
                    "type": "tool_call",
                })

            elif entry_type == "tool_result":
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

    def list_sessions(self) -> list[dict]:
        sessions = list(self._index.values())
        sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
        return sessions

    def session_exists(self, session_key: str) -> bool:
        return session_key in self._index


# ---------------------------------------------------------------------------
# InboundMessage -- 统一的入站消息格式
# ---------------------------------------------------------------------------


@dataclass
class InboundMessage:
    """标准化的入站消息."""
    channel: str
    sender: str
    text: str
    media_urls: list[str] = field(default_factory=list)
    thread_id: str | None = None
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Channel -- 通道抽象基类
# ---------------------------------------------------------------------------


class Channel(ABC):
    """通道插件的抽象基类."""

    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def label(self) -> str: ...

    @property
    @abstractmethod
    def max_text_length(self) -> int: ...

    @abstractmethod
    def receive(self) -> InboundMessage | None: ...

    @abstractmethod
    def send(self, text: str, media: list | None = None) -> None: ...

    def chunk_text(self, text: str) -> list[str]:
        """将长文本按通道限制拆分为多段."""
        max_len = self.max_text_length
        if len(text) <= max_len:
            return [text]

        chunks = []
        remaining = text

        while remaining:
            if len(remaining) <= max_len:
                chunks.append(remaining)
                break

            cut = remaining[:max_len]
            split_pos = cut.rfind("\n\n")

            if split_pos < max_len // 4:
                split_pos = cut.rfind("\n")

            if split_pos < max_len // 4:
                split_pos = cut.rfind(" ")

            if split_pos < max_len // 4:
                split_pos = max_len

            chunks.append(remaining[:split_pos].rstrip())
            remaining = remaining[split_pos:].lstrip()

        return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# CLIChannel
# ---------------------------------------------------------------------------


class CLIChannel(Channel):
    """命令行交互通道."""

    def __init__(self):
        self._pending: InboundMessage | None = None

    @property
    def id(self) -> str:
        return "cli"

    @property
    def label(self) -> str:
        return "CLI (stdin/stdout)"

    @property
    def max_text_length(self) -> int:
        return 8000

    def enqueue(self, text: str, sender: str = "user") -> None:
        self._pending = InboundMessage(channel=self.id, sender=sender, text=text)

    def receive(self) -> InboundMessage | None:
        msg = self._pending
        self._pending = None
        return msg

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        for i, chunk in enumerate(chunks):
            if i > 0:
                print("---")
            print(chunk)


# ---------------------------------------------------------------------------
# FileChannel
# ---------------------------------------------------------------------------


class FileChannel(Channel):
    """基于文件监视的通道, 模拟 webhook 行为."""

    def __init__(
        self,
        inbox_path: Path | None = None,
        outbox_path: Path | None = None,
    ):
        self._inbox = inbox_path or FILE_CHANNEL_INBOX
        self._outbox = outbox_path or FILE_CHANNEL_OUTBOX

        self._inbox.parent.mkdir(parents=True, exist_ok=True)
        if not self._inbox.exists():
            self._inbox.write_text("", encoding="utf-8")
        if not self._outbox.exists():
            self._outbox.write_text("", encoding="utf-8")

        self._read_offset: int = self._inbox.stat().st_size

    @property
    def id(self) -> str:
        return "file"

    @property
    def label(self) -> str:
        return f"File ({self._inbox.name})"

    @property
    def max_text_length(self) -> int:
        return 4000

    def receive(self) -> InboundMessage | None:
        current_size = self._inbox.stat().st_size
        if current_size <= self._read_offset:
            return None

        with open(self._inbox, "r", encoding="utf-8") as f:
            f.seek(self._read_offset)
            new_content = f.read()
        self._read_offset = current_size

        lines = [line.strip() for line in new_content.strip().splitlines() if line.strip()]
        if not lines:
            return None

        return InboundMessage(channel=self.id, sender="file_user", text=lines[-1])

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(self._outbox, "a", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(f"[{now}] {chunk}\n")
                f.write("---\n")


# ---------------------------------------------------------------------------
# MockTelegramChannel
# ---------------------------------------------------------------------------


class MockTelegramChannel(Channel):
    """模拟 Telegram Bot 行为的通道."""

    def __init__(
        self,
        inbox_path: Path | None = None,
        outbox_path: Path | None = None,
    ):
        self._inbox = inbox_path or MOCK_TELEGRAM_INBOX
        self._outbox = outbox_path or MOCK_TELEGRAM_OUTBOX

        self._inbox.parent.mkdir(parents=True, exist_ok=True)
        if not self._inbox.exists():
            self._inbox.write_text("", encoding="utf-8")
        if not self._outbox.exists():
            self._outbox.write_text("", encoding="utf-8")

        self._read_offset: int = self._inbox.stat().st_size
        self._update_id: int = 0

    @property
    def id(self) -> str:
        return "telegram"

    @property
    def label(self) -> str:
        return "Telegram (Mock)"

    @property
    def max_text_length(self) -> int:
        return 4096

    def receive(self) -> InboundMessage | None:
        current_size = self._inbox.stat().st_size
        if current_size <= self._read_offset:
            return None

        with open(self._inbox, "r", encoding="utf-8") as f:
            f.seek(self._read_offset)
            new_content = f.read()
        self._read_offset = current_size

        lines = [line.strip() for line in new_content.strip().splitlines() if line.strip()]
        if not lines:
            return None

        self._update_id += 1
        return InboundMessage(
            channel=self.id,
            sender=f"tg_user_{self._update_id}",
            text=lines[-1],
            thread_id=None,
        )

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(self._outbox, "a", encoding="utf-8") as f:
            for chunk in chunks:
                envelope = {
                    "ok": True,
                    "result": {
                        "message_id": self._update_id,
                        "date": now,
                        "text": chunk,
                    },
                }
                f.write(json.dumps(envelope, ensure_ascii=False) + "\n")

    def chunk_text(self, text: str) -> list[str]:
        return super().chunk_text(text)


# ---------------------------------------------------------------------------
# ChannelRegistry -- 通道注册表
# ---------------------------------------------------------------------------


class ChannelRegistry:
    """通道注册表: 管理所有通道插件的注册和查找."""

    def __init__(self):
        self._channels: dict[str, Channel] = {}

    def register(self, channel: Channel) -> None:
        if channel.id in self._channels:
            raise ValueError(f"Channel already registered: {channel.id}")
        self._channels[channel.id] = channel

    def get(self, channel_id: str) -> Channel | None:
        return self._channels.get(channel_id)

    def list_channels(self) -> list[Channel]:
        return list(self._channels.values())

    @property
    def channels(self) -> list[Channel]:
        return list(self._channels.values())

    def poll_all(self) -> list[InboundMessage]:
        """轮询所有通道, 收集新消息."""
        messages = []
        for channel in self._channels.values():
            msg = channel.receive()
            if msg is not None:
                messages.append(msg)
        return messages


# ---------------------------------------------------------------------------
# Agent Loop (LangChain + 多通道支持)
# ---------------------------------------------------------------------------
#
# 和 s03_agent.py 的区别:
#   1. session key 的 channel 部分来自消息的通道 ID
#   2. 回复通过对应通道发送
#   3. 支持从任意通道接收消息
#
# 和 s04_multi_channel.py 的区别:
#   - 消息用 LangChain 对象 (HumanMessage/AIMessage/ToolMessage)
#   - finish_reason 是 "stop" / "tool_calls" (而非 "end_turn" / "tool_use")
#   - 每个 ToolMessage 单独追加 (而非打包成一条 user 消息)


def build_session_key(channel_id: str, sender: str, agent_id: str = "main") -> str:
    """根据通道和发送者构建 session key.

    格式: <agent_id>:<channel>:<sender>
    这样每个通道的每个用户都有独立的会话.
    """
    safe_sender = sender.replace(":", "_").replace("/", "_")
    return f"{agent_id}:{channel_id}:{safe_sender}"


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
    session_data = session_store.load_session(session_key)
    messages: list = [SystemMessage(content=SYSTEM_PROMPT)] + session_data["history"]
    messages.append(HumanMessage(content=user_input))

    while True:
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        finish_reason = response.response_metadata.get("finish_reason", "stop")

        if finish_reason == "tool_calls" and response.tool_calls:
            # 持久化: 用户消息 + 本次 AIMessage (含 tool_calls)
            session_store.save_turn(session_key, user_input, response)
            user_input = ""  # 避免后续循环重复保存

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

                session_store.save_tool_result(session_key, call_id, str(result))
                messages.append(ToolMessage(content=str(result), tool_call_id=call_id))

            continue

        final_text = response.content if isinstance(response.content, str) else ""

        if user_input:
            session_store.save_turn(session_key, user_input, response)

        return final_text


# ---------------------------------------------------------------------------
# Gateway -- 多通道消息分发
# ---------------------------------------------------------------------------


def gateway_poll_once(
    registry: ChannelRegistry,
    session_store: SessionStore,
) -> int:
    """执行一次全通道轮询, 返回处理的消息数."""
    messages = registry.poll_all()
    processed = 0

    for msg in messages:
        channel = registry.get(msg.channel)
        if not channel:
            print(f"  [gateway] Unknown channel: {msg.channel}, skipping")
            continue

        session_key = build_session_key(msg.channel, msg.sender)
        print(f"  [gateway] {msg.channel}:{msg.sender} -> session {session_key}")
        print(f"  [gateway] message: {msg.text[:80]}{'...' if len(msg.text) > 80 else ''}")

        try:
            response = agent_loop(msg.text, session_key, session_store)
            channel.send(response)
            processed += 1
            print(f"  [gateway] replied via {msg.channel}")
        except Exception as exc:
            error_msg = f"Error processing message: {exc}"
            print(f"  [gateway] {error_msg}")
            channel.send(f"[Error] {error_msg}")

    return processed


# ---------------------------------------------------------------------------
# REPL 主循环
# ---------------------------------------------------------------------------


def main() -> None:
    if not DEEPSEEK_API_KEY:
        print("Error: DEEPSEEK_API_KEY not set.")
        print("Add DEEPSEEK_API_KEY=sk-... to your .env file.")
        sys.exit(1)

    # 初始化 SessionStore
    session_store = SessionStore()

    # 初始化通道注册表
    registry = ChannelRegistry()

    # 注册通道
    cli_channel = CLIChannel()
    registry.register(cli_channel)
    registry.register(FileChannel())
    registry.register(MockTelegramChannel())

    # CLI 通道的默认 session key
    cli_session_key = build_session_key("cli", "user")

    print("=" * 60)
    print("  claw0 s04: Multi-Channel Gateway (LangChain)")
    print("  Model:", DEEPSEEK_MODEL, " via ", DEEPSEEK_BASE_URL)
    print("  Session:", cli_session_key)
    print()
    print("  Registered channels:")
    for ch in registry.list_channels():
        print(f"    [{ch.id}] {ch.label} (max {ch.max_text_length} chars)")
    print()
    print("  Commands:")
    print("    /channels         List registered channels")
    print("    /poll             Poll all channels for messages")
    print("    /send <ch> <msg>  Inject a test message into a channel")
    print("    /new              Create a new CLI session")
    print("    /sessions         List all sessions")
    print("    /history          Show current session history")
    print("    /quit             Exit")
    print()
    print("  File channel inbox:", FILE_CHANNEL_INBOX)
    print("  Telegram inbox:    ", MOCK_TELEGRAM_INBOX)
    print("  (echo messages into these files from another terminal)")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input(f"[{cli_session_key}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        # -- 命令处理 --

        if user_input == "/quit":
            print("Bye.")
            break

        if user_input == "/channels":
            print("  Registered channels:")
            for ch in registry.list_channels():
                print(f"    [{ch.id}] {ch.label}")
                print(f"      max_text_length: {ch.max_text_length}")
            continue

        if user_input == "/poll":
            print("  Polling all channels...")
            count = gateway_poll_once(registry, session_store)
            print(f"  Processed {count} message(s) from non-CLI channels.")
            continue

        if user_input.startswith("/send"):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3:
                print("  Usage: /send <channel_id> <message>")
                continue
            target_ch_id = parts[1]
            inject_text = parts[2]
            target_ch = registry.get(target_ch_id)
            if not target_ch:
                print(f"  Unknown channel: {target_ch_id}")
                print(f"  Available: {', '.join(ch.id for ch in registry.list_channels())}")
                continue
            if target_ch_id == "file":
                with open(FILE_CHANNEL_INBOX, "a", encoding="utf-8") as f:
                    f.write(inject_text + "\n")
                print(f"  Injected into {target_ch_id} inbox. Use /poll to process.")
            elif target_ch_id == "telegram":
                with open(MOCK_TELEGRAM_INBOX, "a", encoding="utf-8") as f:
                    f.write(inject_text + "\n")
                print(f"  Injected into {target_ch_id} inbox. Use /poll to process.")
            else:
                print(f"  Direct injection not supported for channel: {target_ch_id}")
            continue

        if user_input == "/new":
            ts_suffix = datetime.now(timezone.utc).strftime("%H%M%S")
            cli_session_key = build_session_key("cli", f"user_{ts_suffix}")
            session_store.create_session(cli_session_key)
            print(f"  New session: {cli_session_key}")
            continue

        if user_input == "/sessions":
            sessions = session_store.list_sessions()
            if not sessions:
                print("  (no sessions)")
            else:
                print(f"  {len(sessions)} session(s):")
                for meta in sessions:
                    key = meta.get("session_key", "?")
                    updated = meta.get("updated_at", "?")[:19]
                    count = meta.get("message_count", 0)
                    marker = " *" if key == cli_session_key else ""
                    print(f"    {key}  ({count} msgs, last: {updated}){marker}")
            continue

        if user_input == "/history":
            session_data = session_store.load_session(cli_session_key)
            history = session_data["history"]
            if not history:
                print("  (empty session)")
            else:
                for msg in history:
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
            continue

        if user_input.startswith("/"):
            print(f"  Unknown command: {user_input}")
            continue

        # -- CLI 通道: 直接处理用户输入 --

        try:
            response = agent_loop(user_input, cli_session_key, session_store)
            print()
            cli_channel.send(response)
            print()
        except Exception as exc:
            print(f"\n  Error: {exc}\n")

        # -- 顺便轮询其他通道 --
        other_count = 0
        for ch in registry.list_channels():
            if ch.id == "cli":
                continue
            msg = ch.receive()
            if msg is not None:
                other_count += 1
                sk = build_session_key(msg.channel, msg.sender)
                print(f"  [auto-poll] New message from {msg.channel}:{msg.sender}")
                try:
                    resp = agent_loop(msg.text, sk, session_store)
                    ch.send(resp)
                    print(f"  [auto-poll] Replied via {msg.channel}")
                except Exception as exc:
                    print(f"  [auto-poll] Error: {exc}")

        if other_count > 0:
            print(f"  [auto-poll] Processed {other_count} message(s) from other channels.")


if __name__ == "__main__":
    main()
