"""app/delivery — 磁盘持久化投递队列."""
from .queue import QueuedDelivery, DeliveryQueue, BACKOFF_MS, MAX_RETRIES
from .runner import DeliveryRunner
from .mock_channel import MockDeliveryChannel

__all__ = [
    "QueuedDelivery", "DeliveryQueue", "BACKOFF_MS", "MAX_RETRIES",
    "DeliveryRunner", "MockDeliveryChannel",
]
