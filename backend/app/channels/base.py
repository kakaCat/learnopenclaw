"""
Channel 抽象基类 + InboundMessage

对应 s04_multi_channel.py 的 Channel ABC 和 InboundMessage dataclass.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class InboundMessage:
    """标准化的入站消息. 无论来自哪个通道, 进入 agent 前统一为此格式."""
    channel: str
    sender: str
    text: str
    media_urls: list[str] = field(default_factory=list)
    thread_id: str | None = None
    timestamp: float = field(default_factory=time.time)


class Channel(ABC):
    """通道插件的抽象基类. 每个通道必须实现 id / label / max_text_length / receive / send."""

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
        """将长文本按通道限制拆分为多段, 尽量在段落/换行/空格处断开."""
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
