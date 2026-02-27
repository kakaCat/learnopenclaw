"""
Agent Loop — REPL 循环 (带会话管理)

和 s03_agent.py 的 main() REPL 逻辑一致, 提取为独立模块.

新增会话命令:
  /new              创建新会话
  /sessions         列出所有会话
  /switch <key>     切换会话
  /history          显示当前会话历史
  /delete <key>     删除会话
  quit / exit       退出
"""

import os
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style

from app.agents.chat_agent import ChatAgent
from app.sessions.store import SessionStore

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
GREEN  = "\033[32m"
YELLOW = "\033[33m"
DIM    = "\033[2m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

PT_STYLE = Style.from_dict({"prompt": "cyan bold"})


def _print_reply(text: str) -> None:
    print(f"\n{GREEN}{BOLD}Assistant:{RESET} {text}\n")


def _print_info(text: str) -> None:
    print(f"{DIM}{text}{RESET}")


def _generate_session_key(agent_id: str = "main", channel: str = "cli", peer: str = "user") -> str:
    return f"{agent_id}:{channel}:{peer}"


def _print_history(store: SessionStore, session_key: str) -> None:
    """打印会话历史的可读版本."""
    messages = store.load_session(session_key)["history"]
    if not messages:
        print("  (empty session)")
        return
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            print(f"  [user] {text}")
        elif isinstance(msg, AIMessage):
            for tc in msg.tool_calls or []:
                print(f"  [assistant:tool_use] {tc['name']}(...)")
            if msg.content:
                text = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
                print(f"  [assistant] {text}")
        elif isinstance(msg, ToolMessage):
            text = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            print(f"  [tool_result] {text}")


def run(agent: ChatAgent, initial_session_key: str | None = None) -> None:
    """启动 REPL 循环, 直到用户退出."""
    store       = agent._store
    current_key = initial_session_key or _generate_session_key()

    session_data = store.load_session(current_key)
    msg_count    = session_data["metadata"].get("message_count", 0)

    pt_session: PromptSession = PromptSession(
        history=InMemoryHistory(),
        style=PT_STYLE,
    )

    from app.tools.file_tools import TOOLS, WORKDIR

    _print_info("=" * 60)
    _print_info("  Mini-Claw  |  Section 03: Session Persistence (backend)")
    _print_info(f"  Model: {os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')}")
    _print_info(f"  Workdir: {WORKDIR}")
    _print_info(f"  Tools: {', '.join(t.name for t in TOOLS)}")
    _print_info(f"  Session: {current_key}")
    if msg_count > 0:
        _print_info(f"  Restored: {msg_count} previous turns")
    _print_info("")
    _print_info("  Commands: /new  /sessions  /switch <key>  /history  /delete <key>  quit")
    _print_info("=" * 60)
    print()

    while True:
        try:
            user_input = pt_session.prompt(
                [("class:prompt", f"[{current_key}] > ")]
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}Goodbye.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print(f"{DIM}Goodbye.{RESET}")
            break

        # -- 会话命令 --

        if user_input == "/new":
            ts_suffix   = datetime.now(timezone.utc).strftime("%H%M%S")
            current_key = _generate_session_key(peer=f"user_{ts_suffix}")
            store.create_session(current_key)
            print(f"  New session: {current_key}")
            continue

        if user_input == "/sessions":
            sessions = store.list_sessions()
            if not sessions:
                print("  (no sessions)")
            else:
                print(f"  {len(sessions)} session(s):")
                for meta in sessions:
                    marker = " *" if meta["session_key"] == current_key else ""
                    print(store.format_summary(meta) + marker)
            continue

        if user_input.startswith("/switch"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("  Usage: /switch <session_key>")
                continue
            target_key = parts[1].strip()
            if not store.session_exists(target_key):
                print(f"  Session not found: {target_key}")
                print("  Use /sessions to list available sessions.")
                continue
            current_key = target_key
            meta = store.load_session(current_key)["metadata"]
            print(f"  Switched to: {current_key} ({meta.get('message_count', 0)} msgs)")
            continue

        if user_input == "/history":
            print(f"  Session: {current_key}")
            _print_history(store, current_key)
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
            if store.delete_session(target_key):
                print(f"  Deleted: {target_key}")
            else:
                print(f"  Session not found: {target_key}")
            continue

        if user_input.startswith("/"):
            print(f"  Unknown command: {user_input}")
            continue

        # -- 调用 agent --
        try:
            reply = agent.send(user_input, current_key)
            _print_reply(reply)
        except Exception as exc:
            print(f"\n{YELLOW}Error: {exc}{RESET}\n")
