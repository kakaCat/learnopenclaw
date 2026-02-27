"""
app/tools/delivery_tools.py — Delivery Queue 工具

对应 s10_delivery.py 中的投递队列操作.
提供三个 LangChain tools:
  - delivery_enqueue: 将消息加入投递队列
  - delivery_status: 查看队列状态
  - delivery_retry_failed: 将 failed/ 移回队列重试

通过 set_delivery_queue() 在 lifespan 中绑定 DeliveryQueue 实例.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

from langchain_core.tools import tool

from app.delivery.queue import DeliveryQueue, MAX_RETRIES

# 由 main.py 在 lifespan 中绑定
_delivery_queue: DeliveryQueue | None = None


def set_delivery_queue(queue: DeliveryQueue) -> None:
    global _delivery_queue
    _delivery_queue = queue


@tool
def delivery_enqueue(channel: str, to: str, text: str) -> str:
    """Enqueue a message for reliable delivery.
    channel: the delivery channel name (e.g. 'telegram', 'email').
    to: the recipient identifier.
    text: the message text to deliver.
    Returns the delivery ID."""
    if _delivery_queue is None:
        return json.dumps({"error": "delivery queue not initialized"})
    delivery_id = _delivery_queue.enqueue(channel, to, text)
    return json.dumps({"status": "enqueued", "delivery_id": delivery_id,
                       "channel": channel, "to": to})


@tool
def delivery_status() -> str:
    """Get the current delivery queue status: pending count, failed count, and stats."""
    if _delivery_queue is None:
        return json.dumps({"error": "delivery queue not initialized"})
    pending = _delivery_queue.load_pending()
    failed = _delivery_queue.load_failed()
    now = time.time()
    pending_info = []
    for e in pending:
        pending_info.append({
            "id": e.id[:12],
            "channel": e.channel,
            "to": e.to,
            "retry_count": e.retry_count,
            "next_retry_in": max(0, round(e.next_retry_at - now)) if e.next_retry_at > now else 0,
            "enqueued_at": datetime.fromtimestamp(e.enqueued_at).strftime("%H:%M:%S"),
        })
    return json.dumps({
        "pending": len(pending),
        "failed": len(failed),
        "max_retries": MAX_RETRIES,
        "pending_entries": pending_info,
    })


@tool
def delivery_retry_failed() -> str:
    """Move all entries from the failed/ directory back to the queue for retry.
    Returns the number of entries moved."""
    if _delivery_queue is None:
        return json.dumps({"error": "delivery queue not initialized"})
    count = _delivery_queue.retry_failed()
    return json.dumps({"status": "ok", "moved_back": count})


DELIVERY_TOOLS = [delivery_enqueue, delivery_status, delivery_retry_failed]
