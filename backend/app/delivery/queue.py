"""
DeliveryQueue — 磁盘持久化投递队列.

对应 s10_delivery.py 中的 DeliveryQueue + QueuedDelivery.
对应 OpenClaw src/infra/outbound/delivery-queue.ts.

设计要点:
  - enqueue: 原子写入 (tmp + rename)
  - ack: 成功后删除文件
  - fail: 更新 retry_count + 退避时间
  - move_to_failed: 超过 MAX_RETRIES 移入 failed/
  - retry_failed: 将 failed/ 移回队列重试
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# 退避时间表 (ms): retry1=5s, retry2=25s, retry3=2m, retry4+=10m
BACKOFF_MS = [5_000, 25_000, 120_000, 600_000]
MAX_RETRIES = 5


@dataclass
class QueuedDelivery:
    """一条待投递的消息记录."""
    id: str
    channel: str
    to: str
    text: str
    retry_count: int = 0
    last_error: str | None = None
    enqueued_at: float = field(default_factory=time.time)
    next_retry_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id, "channel": self.channel, "to": self.to,
            "text": self.text, "retry_count": self.retry_count,
            "last_error": self.last_error, "enqueued_at": self.enqueued_at,
            "next_retry_at": self.next_retry_at,
        }

    @staticmethod
    def from_dict(data: dict) -> "QueuedDelivery":
        return QueuedDelivery(
            id=data["id"], channel=data["channel"], to=data["to"],
            text=data["text"], retry_count=data.get("retry_count", 0),
            last_error=data.get("last_error"),
            enqueued_at=data.get("enqueued_at", 0.0),
            next_retry_at=data.get("next_retry_at", 0.0),
        )


class DeliveryQueue:
    """磁盘持久化的消息投递队列.

    目录结构:
      delivery-queue/
        {id}.json        -- 待投递
        failed/
          {id}.json      -- 超过最大重试次数
    """

    def __init__(self, queue_dir: Path):
        self.queue_dir = queue_dir
        self.failed_dir = queue_dir / "failed"
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

    def enqueue(self, channel: str, to: str, text: str) -> str:
        """将消息写入队列, 返回投递 ID."""
        delivery_id = uuid.uuid4().hex[:16]
        entry = QueuedDelivery(
            id=delivery_id, channel=channel, to=to, text=text,
            enqueued_at=time.time(), next_retry_at=0.0,
        )
        self._write_entry(entry)
        return delivery_id

    def ack(self, delivery_id: str) -> None:
        """确认投递成功, 删除队列文件."""
        try:
            self._entry_path(delivery_id).unlink()
        except FileNotFoundError:
            pass

    def fail(self, delivery_id: str, error: str) -> None:
        """记录投递失败, 更新退避时间. 超过 MAX_RETRIES 则移入 failed/."""
        entry = self._read_entry(delivery_id)
        if entry is None:
            return
        entry.retry_count += 1
        entry.last_error = error
        if entry.retry_count > MAX_RETRIES:
            self.move_to_failed(delivery_id)
            return
        backoff_ms = self.compute_backoff_ms(entry.retry_count)
        entry.next_retry_at = time.time() + (backoff_ms / 1000.0)
        self._write_entry(entry)

    def move_to_failed(self, delivery_id: str) -> None:
        """移入 failed/ 目录."""
        try:
            os.replace(
                str(self._entry_path(delivery_id)),
                str(self.failed_dir / f"{delivery_id}.json"),
            )
        except FileNotFoundError:
            pass

    def load_pending(self) -> list[QueuedDelivery]:
        """加载所有待投递记录, 按 enqueued_at 排序."""
        return self._scan_dir(self.queue_dir)

    def load_failed(self) -> list[QueuedDelivery]:
        """加载 failed/ 目录下所有记录."""
        return self._scan_dir(self.failed_dir)

    def retry_failed(self) -> int:
        """将 failed/ 下所有记录移回队列, 重置重试计数. 返回移回数量."""
        count = 0
        for fp in list(self.failed_dir.iterdir()):
            if not fp.is_file() or not fp.name.endswith(".json"):
                continue
            try:
                entry = QueuedDelivery.from_dict(json.loads(fp.read_text(encoding="utf-8")))
                entry.retry_count = 0
                entry.next_retry_at = 0.0
                entry.last_error = None
                self._write_entry(entry)
                fp.unlink()
                count += 1
            except (json.JSONDecodeError, KeyError, OSError):
                continue
        return count

    @staticmethod
    def compute_backoff_ms(retry_count: int) -> int:
        """计算退避时间 (ms). 退避表: [5s, 25s, 2m, 10m]."""
        if retry_count <= 0:
            return 0
        return BACKOFF_MS[min(retry_count - 1, len(BACKOFF_MS) - 1)]

    # -- 内部 --

    def _entry_path(self, delivery_id: str) -> Path:
        return self.queue_dir / f"{delivery_id}.json"

    def _read_entry(self, delivery_id: str) -> QueuedDelivery | None:
        try:
            raw = self._entry_path(delivery_id).read_text(encoding="utf-8")
            return QueuedDelivery.from_dict(json.loads(raw))
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return None

    def _write_entry(self, entry: QueuedDelivery) -> None:
        """原子写入: 先写 .tmp, 再 os.replace."""
        file_path = self._entry_path(entry.id)
        tmp_path = file_path.parent / f".tmp.{os.getpid()}.{entry.id}.json"
        tmp_path.write_text(
            json.dumps(entry.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(str(tmp_path), str(file_path))

    def _scan_dir(self, directory: Path) -> list[QueuedDelivery]:
        entries: list[QueuedDelivery] = []
        if not directory.exists():
            return entries
        for fp in directory.iterdir():
            if not fp.is_file() or not fp.name.endswith(".json"):
                continue
            try:
                entries.append(QueuedDelivery.from_dict(json.loads(fp.read_text(encoding="utf-8"))))
            except (json.JSONDecodeError, KeyError):
                continue
        entries.sort(key=lambda e: e.enqueued_at)
        return entries
