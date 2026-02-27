"""
Section 02: Tool Use (LangChain + DeepSeek 版本)
"Give the model hands"

对照 s02_tool_use.py 的 Anthropic 版本, 用 LangChain 重写同一个循环.
不引入 LangGraph —— 纯工具循环不需要状态机.

架构图 (与原版完全一致):

    User --> LLM --> finish_reason == "tool_calls"?
                          |
                  TOOL_HANDLERS[name].invoke(args)
                          |
                  ToolMessage --> back to LLM
                          |
                   finish_reason == "stop"?
                          |
                       Print

工具清单:
    - bash        : 执行 shell 命令
    - read_file   : 读取文件内容
    - write_file  : 写入文件
    - edit_file   : 精确替换文件中的文本 (类似 OpenClaw 的 edit 工具)

运行方式:
    python s02_agent.py

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    DEEPSEEK_BASE_URL=https://api.deepseek.com   # 可选
    DEEPSEEK_MODEL=deepseek-chat                  # 可选
"""

# ---------------------------------------------------------------------------
# 导入
# ---------------------------------------------------------------------------
import os
import sys
import subprocess
from pathlib import Path
from typing import Any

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

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to tools.\n"
    "Use the tools to help the user with file operations and shell commands.\n"
    "Always read a file before editing it.\n"
    "When using edit_file, the old_string must match EXACTLY (including whitespace)."
)

# 工具输出最大字符数 -- 防止超大输出撑爆上下文
MAX_TOOL_OUTPUT = 50000

# 工作目录 -- 所有文件操作相对于此目录, 防止路径穿越
WORKDIR = Path.cwd()

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN   = "\033[36m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
DIM    = "\033[2m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


def colored_prompt() -> str:
    return f"{CYAN}{BOLD}You > {RESET}"


def print_assistant(text: str) -> None:
    print(f"\n{GREEN}{BOLD}Assistant:{RESET} {text}\n")


def print_tool(name: str, detail: str) -> None:
    """打印工具调用信息."""
    print(f"  {DIM}[tool: {name}] {detail}{RESET}")


def print_info(text: str) -> None:
    print(f"{DIM}{text}{RESET}")


# ---------------------------------------------------------------------------
# 安全辅助函数
# ---------------------------------------------------------------------------


def safe_path(raw: str) -> Path:
    """
    将用户/模型传入的路径解析为安全的绝对路径.
    防止路径穿越: 最终路径必须在 WORKDIR 之下.
    """
    target = (WORKDIR / raw).resolve()
    if not str(target).startswith(str(WORKDIR)):
        raise ValueError(f"Path traversal blocked: {raw} resolves outside WORKDIR")
    return target


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    """截断过长的输出, 并附上提示."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text)} total chars]"


# ---------------------------------------------------------------------------
# 工具实现 (LangChain @tool 装饰器)
# ---------------------------------------------------------------------------
# 关键认知:
#   @tool 装饰器做了两件事:
#   1. 从函数签名和 docstring 自动生成 JSON Schema (传给模型)
#   2. 保留原始函数逻辑, 通过 .invoke(args_dict) 调用
# ---------------------------------------------------------------------------


@tool
def bash(command: str, timeout: int = 30) -> str:
    """Run a shell command and return its output. Use for system commands, git, package managers, etc."""
    # 基础安全检查: 拒绝明显危险的命令
    dangerous = ["rm -rf /", "mkfs", "> /dev/sd", "dd if="]
    for pattern in dangerous:
        if pattern in command:
            return f"Error: Refused to run dangerous command containing '{pattern}'"

    print_tool("bash", command)
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(WORKDIR),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" + result.stderr) if output else result.stderr
        if result.returncode != 0:
            output += f"\n[exit code: {result.returncode}]"
        return truncate(output) if output else "[no output]"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout}s"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def read_file(file_path: str) -> str:
    """Read the contents of a file."""
    print_tool("read_file", file_path)
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"Error: File not found: {file_path}"
        if not target.is_file():
            return f"Error: Not a file: {file_path}"
        content = target.read_text(encoding="utf-8")
        return truncate(content)
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file. Creates parent directories if needed. Overwrites existing content."""
    print_tool("write_file", file_path)
    try:
        target = safe_path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} chars to {file_path}"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def edit_file(file_path: str, old_string: str, new_string: str) -> str:
    """
    Replace an exact string in a file with a new string.
    The old_string must appear exactly once in the file.
    Always read the file first to get the exact text to replace.
    """
    print_tool("edit_file", f"{file_path} (replace {len(old_string)} chars)")
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"Error: File not found: {file_path}"

        content = target.read_text(encoding="utf-8")
        count = content.count(old_string)

        if count == 0:
            return "Error: old_string not found in file. Make sure it matches exactly."
        if count > 1:
            return (
                f"Error: old_string found {count} times. "
                "It must be unique. Provide more surrounding context."
            )

        new_content = content.replace(old_string, new_string, 1)
        target.write_text(new_content, encoding="utf-8")
        return f"Successfully edited {file_path}"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# 工具注册表
# ---------------------------------------------------------------------------
# 关键认知:
#   TOOLS 列表 = 传给 llm.bind_tools(), 告诉模型有哪些工具可用
#   TOOL_HANDLERS 字典 = 收到工具调用时, 通过 name 找到对应函数执行
#   两者通过工具名关联. 和 s02_tool_use.py 的结构完全一致.
# ---------------------------------------------------------------------------

TOOLS = [bash, read_file, write_file, edit_file]

TOOL_HANDLERS: dict[str, Any] = {
    "bash": bash,
    "read_file": read_file,
    "write_file": write_file,
    "edit_file": edit_file,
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

# bind_tools 告诉模型工具的 schema, 对应 Anthropic 版本的 tools=TOOLS 参数
llm_with_tools = llm.bind_tools(TOOLS)


# ---------------------------------------------------------------------------
# 核心: Agent 循环
# ---------------------------------------------------------------------------
# 和 s01_agent_loop_langchain.py 的区别:
#   1. 使用 llm_with_tools 而非 llm
#   2. finish_reason == "tool_calls" 时, 执行工具并把 ToolMessage 送回模型
#   3. 用一个内层 while 循环处理连续工具调用
#
# 和 s02_tool_use.py (Anthropic 版) 的区别:
#   - tool_result 用 ToolMessage 对象表示 (而非 dict)
#   - 每个 ToolMessage 单独追加 (而非打包成一条 user 消息)
#   - finish_reason 是 "stop" / "tool_calls" (而非 "end_turn" / "tool_use")
# ---------------------------------------------------------------------------


def agent_loop() -> None:
    """主 agent 循环 —— 带工具的 REPL."""

    # 系统提示固定放在首位
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    print_info("=" * 60)
    print_info("  Mini-Claw  |  Section 02: Tool Use (LangChain)")
    print_info(f"  Model: {DEEPSEEK_MODEL}  via  {DEEPSEEK_BASE_URL}")
    print_info(f"  Workdir: {WORKDIR}")
    print_info(f"  Tools: {', '.join(TOOL_HANDLERS.keys())}")
    print_info("  Type 'quit' or 'exit' to leave. Ctrl+C also works.")
    print_info("=" * 60)
    print()

    while True:
        # --- Step 1: 获取用户输入 ---
        try:
            user_input = input(colored_prompt()).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}Goodbye.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print(f"{DIM}Goodbye.{RESET}")
            break

        # --- Step 2: 追加 HumanMessage 到历史 ---
        messages.append(HumanMessage(content=user_input))

        # --- Step 3: Agent 内循环 ---
        # 模型可能连续调用多个工具才最终给出文本回复.
        # 所以我们用 while True 循环, 直到 finish_reason != "tool_calls"
        while True:
            try:
                response: AIMessage = llm_with_tools.invoke(messages)
            except Exception as exc:
                print(f"\n{YELLOW}API Error: {exc}{RESET}\n")
                # 出错时回滚本轮所有消息到最近的 HumanMessage
                while messages and not isinstance(messages[-1], HumanMessage):
                    messages.pop()
                if messages:
                    messages.pop()
                break

            # 追加 assistant 回复到历史
            messages.append(response)

            # --- 检查 finish_reason ---
            finish_reason = response.response_metadata.get("finish_reason", "stop")

            if finish_reason == "stop":
                # 模型说完了, 打印文本回复
                if response.content:
                    print_assistant(response.content)
                # 跳出内循环, 等待下一次用户输入
                break

            elif finish_reason == "tool_calls":
                # 模型想调用工具
                # response.tool_calls 是工具调用列表 (可能有多个, 并行调用)
                for tool_call in response.tool_calls:
                    name     = tool_call["name"]
                    args     = tool_call["args"]
                    call_id  = tool_call["id"]

                    # 执行工具
                    handler = TOOL_HANDLERS.get(name)
                    if handler is None:
                        result = f"Error: Unknown tool '{name}'"
                    else:
                        try:
                            result = handler.invoke(args)
                        except Exception as exc:
                            result = f"Error: {name} failed: {exc}"

                    # 每个工具结果作为独立的 ToolMessage 追加
                    # (LangChain 要求 ToolMessage 紧跟在对应的 AIMessage 之后)
                    messages.append(ToolMessage(
                        content=str(result),
                        tool_call_id=call_id,
                    ))

                # 继续内循环 -- 模型会看到工具结果并决定下一步
                continue

            else:
                # length (max_tokens) 或其他情况
                print_info(f"[finish_reason={finish_reason}]")
                if response.content:
                    print_assistant(response.content)
                break


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> None:
    if not DEEPSEEK_API_KEY:
        print(f"{YELLOW}Error: DEEPSEEK_API_KEY not set.{RESET}")
        print(f"{DIM}Add DEEPSEEK_API_KEY=sk-... to your .env file.{RESET}")
        sys.exit(1)

    agent_loop()


if __name__ == "__main__":
    main()
