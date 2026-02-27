"""
Prompts — agent 系统提示词

s07 升级: 新增 BASE_SYSTEM_PROMPT (带日期占位符),
供 ChatAgent 每轮动态注入 soul + memory 后使用.
CHAT_SYSTEM_PROMPT 保留作为无 soul 时的回退.
"""

from datetime import date

# 基础提示 — 会被 SoulSystem.build_system_prompt() 包裹
# {date} 占位符在运行时填入当天日期
BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant running on the claw0 framework.\n"
    "Current date: {date}\n"
    "You have access to file tools and memory tools.\n"
    "Use memory_write to store important information the user shares "
    "(preferences, facts, decisions).\n"
    "Use memory_search to recall past information when the user asks "
    "about something discussed before.\n"
    "Always read a file before editing it.\n"
    "When using edit_file, the old_string must match EXACTLY (including whitespace)."
)

# 无 soul / 无 memory 时的静态回退 (兼容旧代码)
CHAT_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT.format(date=date.today().isoformat())
