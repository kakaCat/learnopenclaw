"""
Section 01: The Agent Loop (LangChain + DeepSeek 版本)
"One loop to rule them all"

对照 s01_agent_loop.py 的 Anthropic 版本, 用 LangChain 重写同一个循环.
不引入 LangGraph —— 纯对话循环不需要状态机.

架构图 (与原版完全一致):

    User Input --> [messages[]] --> LLM API
                                     |
                              stop_reason?
                             /           \\
                       finish          tool_call
                          |              |
                       Print          (next section)

运行方式:
    python s01_agent_loop_langchain.py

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
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL    = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPT = "You are a helpful AI assistant. Answer questions directly."

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN  = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM   = "\033[2m"
RESET = "\033[0m"
BOLD  = "\033[1m"


def colored_prompt() -> str:
    return f"{CYAN}{BOLD}You > {RESET}"


def print_assistant(text: str) -> None:
    print(f"\n{GREEN}{BOLD}Assistant:{RESET} {text}\n")


def print_info(text: str) -> None:
    print(f"{DIM}{text}{RESET}")


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
# DeepSeek 兼容 OpenAI 接口, 直接用 ChatOpenAI 指定 base_url 即可

llm = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)

# ---------------------------------------------------------------------------
# 核心: Agent 循环
# ---------------------------------------------------------------------------

def agent_loop() -> None:
    """主 agent 循环 —— 对话式 REPL."""

    # messages 是整个 agent 的 "记忆", 对应原版的 messages: list[dict]
    # 系统提示固定放在首位
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    print_info("=" * 60)
    print_info("  Mini-Claw  |  Section 01: Agent Loop (LangChain)")
    print_info(f"  Model: {DEEPSEEK_MODEL}  via  {DEEPSEEK_BASE_URL}")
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

        # --- Step 3: 调用 LLM ---
        try:
            response: AIMessage = llm.invoke(messages)
        except Exception as exc:
            print(f"\n{YELLOW}API Error: {exc}{RESET}\n")
            messages.pop()  # 回滚, 让用户可以重试
            continue

        # --- Step 4: 检查 stop_reason ---
        # LangChain 把 finish_reason 放在 response.response_metadata 里
        finish_reason = response.response_metadata.get("finish_reason", "stop")

        if finish_reason == "stop":
            print_assistant(response.content)
            messages.append(response)

        elif finish_reason == "tool_calls":
            # 本节没有工具, 给出提示 (对应原版 stop_reason == "tool_use")
            print_info("[finish_reason=tool_calls] No tools available in this section.")
            print_info("See s02_tool_use_langchain.py for tool support.")
            messages.append(response)

        else:
            # length (max_tokens) 等其他情况
            print_info(f"[finish_reason={finish_reason}]")
            if response.content:
                print_assistant(response.content)
            messages.append(response)

        # --- 循环继续, 等待下一次用户输入 ---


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
