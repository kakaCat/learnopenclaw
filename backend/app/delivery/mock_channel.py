"""
MockDeliveryChannel — 模拟投递渠道, 支持可配置的失败率.

用于演示和测试 DeliveryQueue 的重试逻辑.
"""

from __future__ import annotations

import logging
import random

log = logging.getLogger(__name__)


class MockDeliveryChannel:
    """模拟投递渠道.

    fail_rate: 0.0 = 永不失败, 1.0 = 永远失败.
    """

    def __init__(self, name: str, fail_rate: float = 0.0):
        self.name = name
        self.fail_rate = fail_rate

    def send(self, to: str, text: str) -> None:
        """投递消息. fail_rate > 0 时随机抛出 ConnectionError."""
        if random.random() < self.fail_rate:
            raise ConnectionError(
                f"channel={self.name}: connection refused (simulated)"
            )
        preview = text[:80].replace("\n", " ")
        if len(text) > 80:
            preview += "..."
        log.info("[%s -> %s] %s", self.name, to, preview)

    def set_fail_rate(self, rate: float) -> None:
        self.fail_rate = max(0.0, min(1.0, rate))
