"""
Gateway Loop — 多通道 REPL

对应 s04_multi_channel.py 的 main() 多通道版本.

和 agent_loop.py 的区别:
  - 注册 CLIChannel / FileChannel / MockTelegramChannel
  - 每次 CLI 输入后自动轮询其他通道
  - 新增 /channels / /poll / /send 命令
"""

import os
from datetime import datetime, timezone
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.chat_agent import ChatAgent
from app.channels import CLIChannel, FileChannel, MockTelegramChannel, ChannelRegistry
from app.channels.file import FILE_CHANNEL_INBOX
from app.channels.telegram import MOCK_TELEGRAM_INBOX
from app.gateway.core import build_session_key, gateway_poll_once
from app.tools.file_tools import TOOLS, WORKDIR

# ---------------------------------------------------------------------------
# 颜色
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


def run(agent: ChatAgent, initial_session_key: str | None = None) -> None:
    """启动多通道 Gateway REPL, 直到用户退出."""
    store = agent._store

    # -- 初始化通道 --
    registry    = ChannelRegistry()
    cli_channel = CLIChannel()
    registry.register(cli_channel)
    registry.register(FileChannel())
    registry.register(MockTelegramChannel())

    cli_session_key = initial_session_key or build_session_key("cli", "user")
    store.load_session(cli_session_key)  # 确保会话存在

    pt_session: PromptSession = PromptSession(
        history=InMemoryHistory(),
        style=PT_STYLE,
    )

    _print_info("=" * 60)
    _print_info("  Mini-Claw  |  Section 04: Multi-Channel Gateway (backend)")
    _print_info(f"  Model: {os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')}")
    _print_info(f"  Workdir: {WORKDIR}")
    _print_info(f"  Tools: {', '.join(t.name for t in TOOLS)}")
    _print_info(f"  Session: {cli_session_key}")
    _print_info("")
    _print_info("  Registered channels:")
    for ch in registry.list_channels():
        _print_info(f"    [{ch.id}] {ch.label} (max {ch.max_text_length} chars)")
    _print_info("")
    _print_info("  Commands:")
    _print_info("    /channels         List registered channels")
    _print_info("    /poll             Poll all channels for messages")
    _print_info("    /send <ch> <msg>  Inject a test message into a channel")
    _print_info("    /new  /sessions  /switch <key>  /history  /delete <key>  quit")
    _print_info("")
    _print_info(f"  File channel inbox:    {FILE_CHANNEL_INBOX}")
    _print_info(f"  Telegram inbox:        {MOCK_TELEGRAM_INBOX}")
    _print_info("  (echo messages into these files from another terminal)")
    _print_info("=" * 60)
    print()

    while True:
        try:
            user_input = pt_session.prompt(
                [("class:prompt", f"[{cli_session_key}] > ")]
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}Goodbye.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print(f"{DIM}Goodbye.{RESET}")
            break

        # -- 通道命令 --

        if user_input == "/channels":
            print("  Registered channels:")
            for ch in registry.list_channels():
                print(f"    [{ch.id}] {ch.label}  (max {ch.max_text_length} chars)")
            continue

        if user_input == "/poll":
            print("  Polling all channels...")
            count = gateway_poll_once(registry, agent)
            print(f"  Processed {count} message(s) from non-CLI channels.")
            continue

        if user_input.startswith("/send"):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3:
                print("  Usage: /send <channel_id> <message>")
                continue
            target_ch_id = parts[1]
            inject_text  = parts[2]
            target_ch    = registry.get(target_ch_id)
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

        # -- 会话命令 --

        if user_input == "/new":
            ts_suffix       = datetime.now(timezone.utc).strftime("%H%M%S")
            cli_session_key = build_session_key("cli", f"user_{ts_suffix}")
            store.create_session(cli_session_key)
            print(f"  New session: {cli_session_key}")
            continue

        if user_input == "/sessions":
            sessions = store.list_sessions()
            if not sessions:
                print("  (no sessions)")
            else:
                print(f"  {len(sessions)} session(s):")
                for meta in sessions:
                    marker = " *" if meta["session_key"] == cli_session_key else ""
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
            cli_session_key = target_key
            meta = store.load_session(cli_session_key)["metadata"]
            print(f"  Switched to: {cli_session_key} ({meta.get('message_count', 0)} msgs)")
            continue

        if user_input == "/history":
            print(f"  Session: {cli_session_key}")
            messages = store.load_session(cli_session_key)["history"]
            if not messages:
                print("  (empty session)")
            else:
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
            continue

        if user_input.startswith("/delete"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("  Usage: /delete <session_key>")
                continue
            target_key = parts[1].strip()
            if target_key == cli_session_key:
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

        # -- CLI 通道: 直接处理用户输入 --
        try:
            reply = agent.send(user_input, cli_session_key)
            _print_reply(reply)
        except Exception as exc:
            print(f"\n{YELLOW}Error: {exc}{RESET}\n")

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
                    resp = agent.send(msg.text, sk)
                    ch.send(resp)
                    print(f"  [auto-poll] Replied via {msg.channel}")
                except Exception as exc:
                    print(f"  [auto-poll] Error: {exc}")

        if other_count > 0:
            print(f"  [auto-poll] Processed {other_count} message(s) from other channels.")
