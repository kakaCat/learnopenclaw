"""
DeliveryRunner — 后台投递线程.

每秒扫描队列, 对到期条目调用 deliver_fn 投递.
成功则 ack, 失败则 fail (指数退避).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from .queue import DeliveryQueue, MAX_RETRIES

log = logging.getLogger(__name__)


class DeliveryRunner:
    """后台投递线程.

    deliver_fn: (channel, to, text) -> None, 失败则抛异常.
    """

    def __init__(
        self,
        queue: DeliveryQueue,
        deliver_fn: Callable[[str, str, str], None],
    ):
        self.queue = queue
        self.deliver_fn = deliver_fn
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._total_attempted = 0
        self._total_succeeded = 0
        self._total_failed = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._recovery_scan()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._background_loop, daemon=True, name="delivery-runner",
        )
        self._thread.start()
        log.info("delivery runner: started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        log.info("delivery runner: stopped")

    def get_stats(self) -> dict:
        return {
            "pending": len(self.queue.load_pending()),
            "failed": len(self.queue.load_failed()),
            "total_attempted": self._total_attempted,
            "total_succeeded": self._total_succeeded,
            "total_failed": self._total_failed,
        }

    def _recovery_scan(self) -> None:
        pending = self.queue.load_pending()
        failed = self.queue.load_failed()
        if pending:
            log.info("delivery recovery: %d pending entries, resuming", len(pending))
        if failed:
            log.info("delivery recovery: %d entries in failed/", len(failed))

    def _process_pending(self) -> None:
        now = time.time()
        for entry in self.queue.load_pending():
            if self._stop_event.is_set():
                break
            if entry.next_retry_at > now:
                continue
            self._total_attempted += 1
            try:
                self.deliver_fn(entry.channel, entry.to, entry.text)
                self.queue.ack(entry.id)
                self._total_succeeded += 1
                log.info("delivery: ack %s -> %s:%s", entry.id[:8], entry.channel, entry.to)
            except Exception as exc:
                error_msg = str(exc)
                self._total_failed += 1
                self.queue.fail(entry.id, error_msg)
                retry_n = entry.retry_count + 1
                if retry_n > MAX_RETRIES:
                    log.warning("delivery: FAILED %s -> moved to failed/", entry.id[:8])
                else:
                    bk = DeliveryQueue.compute_backoff_ms(retry_n)
                    log.warning(
                        "delivery: failed %s (retry %d/%d, next in %.0fs)",
                        entry.id[:8], retry_n, MAX_RETRIES, bk / 1000,
                    )

    def _background_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    self._process_pending()
            except Exception as exc:
                log.exception("delivery runner error: %s", exc)
            self._stop_event.wait(1.0)
