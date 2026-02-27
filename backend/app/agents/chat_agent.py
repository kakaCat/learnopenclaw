"""
Chat Agent — 手动工具循环 + SessionStore 持久化 + Soul + Memory + Cron

s09 升级 (在 s08 基础上):
  - 注册 cron_create / cron_list / cron_delete 工具
  - system prompt 中注入当前 cron job 状态
"""

import json
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.prompts import BASE_SYSTEM_PROMPT
from app.memory.store import get_memory_store
from app.services.llm_service import LLMService
from app.sessions.store import SessionStore
from app.soul.system import SoulSystem
from app.tools.file_tools import TOOLS as FILE_TOOLS
from app.tools.memory_tools import MEMORY_TOOLS, set_session_key
from app.tools.cron_tools import CRON_TOOLS, _cron_store

DIM   = "\033[2m"
RESET = "\033[0m"

ALL_TOOLS = FILE_TOOLS + MEMORY_TOOLS + CRON_TOOLS
_TOOL_HANDLERS: dict = {t.name: t for t in ALL_TOOLS}

_soul_system = SoulSystem()


def _serialize_history(messages: list) -> list[dict]:
    result = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content or ""})
    return result


def _build_system_prompt(agent_id: str, session_key: str) -> str:
    """每轮重建 system prompt: soul + base + evergreen memory + recent memory + cron context."""
    base = BASE_SYSTEM_PROMPT.format(date=date.today().isoformat())
    prompt = _soul_system.build_system_prompt(base, agent_id)

    memory = get_memory_store(session_key)

    evergreen = memory.load_evergreen()
    if evergreen:
        prompt += f"\n\n---\n\n## Evergreen Memory\n\n{evergreen}"

    recent = memory.get_recent_memories(days=3)
    if recent:
        prompt += "\n\n---\n\n## Recent Memory Context\n"
        for entry in recent:
            prompt += f"\n### {entry['date']}\n{entry['content'][:500]}\n"

    # cron context: 让 agent 知道当前调度任务状态
    if _cron_store is not None:
        jobs = _cron_store.load()
        if jobs:
            prompt += "\n\n---\n\n## Active Cron Jobs\n"
            for job in jobs:
                status = "enabled" if job.get("enabled") else "disabled"
                prompt += f"- [{status}] {job.get('name', '?')} (id={job.get('id', '?')})\n"

    return prompt


class ChatAgent:
    def __init__(
        self,
        session_store: SessionStore | None = None,
        system_prompt: str | None = None,
        agent_id: str = "main",
    ) -> None:
        self._llm           = LLMService().get_llm().bind_tools(ALL_TOOLS)  # includes cron tools
        self._store         = session_store or SessionStore()
        self._static_prompt = system_prompt  # 兼容旧调用
        self._agent_id      = agent_id

    def _get_system_prompt(self, session_key: str) -> str:
        """动态构建 system prompt (soul + memory).
        如果外部传入了 static_prompt, 仍以 soul 包裹它."""
        if self._static_prompt:
            return _soul_system.build_system_prompt(self._static_prompt, self._agent_id)
        return _build_system_prompt(self._agent_id, session_key)

    def get_history(self, session_key: str) -> list[dict]:
        return _serialize_history(self._store.load_session(session_key)["history"])

    def send(self, user_input: str, session_key: str) -> str:
        """同步版本."""
        set_session_key(session_key)

        session_data = self._store.load_session(session_key)
        system_prompt = self._get_system_prompt(session_key)
        messages: list = [SystemMessage(content=system_prompt)] + session_data["history"]
        messages.append(HumanMessage(content=user_input))

        while True:
            response: AIMessage = self._llm.invoke(messages)
            messages.append(response)

            finish_reason = response.response_metadata.get("finish_reason", "stop")

            if finish_reason == "tool_calls" and response.tool_calls:
                self._store.save_turn(session_key, user_input, response)
                user_input = ""

                for tc in response.tool_calls:
                    name, args, call_id = tc["name"], tc["args"], tc["id"]
                    print(f"  {DIM}[tool] {name}({json.dumps(args, ensure_ascii=False)}){RESET}")

                    handler = _TOOL_HANDLERS.get(name)
                    result = handler.invoke(args) if handler else f"Error: Unknown tool '{name}'"
                    self._store.save_tool_result(session_key, call_id, str(result))
                    messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
                continue

            final_text = response.content if isinstance(response.content, str) else ""
            if user_input:
                self._store.save_turn(session_key, user_input, response)
            return final_text

    async def asend(self, user_input: str, session_key: str) -> str:
        """异步版本, 供 WebSocket gateway 使用."""
        set_session_key(session_key)

        session_data = self._store.load_session(session_key)
        system_prompt = self._get_system_prompt(session_key)
        messages: list = [SystemMessage(content=system_prompt)] + session_data["history"]
        messages.append(HumanMessage(content=user_input))

        while True:
            response: AIMessage = await self._llm.ainvoke(messages)
            messages.append(response)

            finish_reason = response.response_metadata.get("finish_reason", "stop")

            if finish_reason == "tool_calls" and response.tool_calls:
                self._store.save_turn(session_key, user_input, response)
                user_input = ""

                for tc in response.tool_calls:
                    name, args, call_id = tc["name"], tc["args"], tc["id"]

                    handler = _TOOL_HANDLERS.get(name)
                    result = handler.invoke(args) if handler else f"Error: Unknown tool '{name}'"
                    self._store.save_tool_result(session_key, call_id, str(result))
                    messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
                continue

            final_text = response.content if isinstance(response.content, str) else ""
            if user_input:
                self._store.save_turn(session_key, user_input, response)
            return final_text
