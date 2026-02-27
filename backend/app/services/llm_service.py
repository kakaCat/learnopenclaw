"""
LLM Service — 封装 DeepSeek / 任意 OpenAI 兼容模型

职责:
  - 持有 ChatOpenAI 实例
  - 提供 get_llm() 供 agent 层使用
"""

import os

from langchain_openai import ChatOpenAI


class LLMService:
    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            temperature=0,
        )

    def get_llm(self) -> ChatOpenAI:
        return self._llm
