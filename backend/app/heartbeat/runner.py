"""
HeartbeatRunner — 后台心跳线程

设计要点 (对齐 s08_heartbeat.md):
  1. 后台线程每秒检查 should_run() 6步链
  2. 非阻塞获取锁 (失败即跳过), 用户消息阻塞获取锁 (等心跳完成)
  3. HEARTBEAT_OK 静默信号
  4. SHA-256 内容去重 (24小时窗口)
  5. 心跳使用单轮无工具调用, 降低 token 消耗

文件存在性 = 开关: 删除 HEARTBEAT.md 即关闭心跳, 创建即开启.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

log = logging.getLogger("heartbeat.runner")

HEARTBEAT_OK_TOKEN   = "HEARTBEAT_OK"
DEDUP_WINDOW_SECONDS = 86400   # 24小时
DEFAULT_INTERVAL     = 60      # 秒
DEFAULT_ACTIVE_HOURS = (9, 22) # 09:00-22:00


# ---------------------------------------------------------------------------
# DedupCache
# ---------------------------------------------------------------------------

class DedupCache:
    """SHA-256 内容去重缓存, 24小时窗口."""

    def __init__(self, window_seconds: int = DEDUP_WINDOW_SECONDS):
        self._cache: dict[str, float] = {}
        self._window = window_seconds

    def _hash(self, content: str) -> str:
        normalized = content.strip().lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def is_duplicate(self, content: str) -> bool:
        h = self._hash(content)
        now = time.time()
        expired = [k for k, v in self._cache.items() if now - v > self._window]
        for k in expired:
            del self._cache[k]
        if h in self._cache:
            return True
        self._cache[h] = now
        return False

    def size(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# HeartbeatRunner
# ---------------------------------------------------------------------------

class HeartbeatRunner:
    """后台心跳线程.

    与主线程共享同一把 threading.Lock:
      - 心跳: lock.acquire(blocking=False)  -- 失败即跳过
      - 用户: lock.acquire(blocking=True)   -- 等心跳完成后进入

    用户永远不需要等心跳, 心跳让位于用户消息.
    """

    def __init__(
        self,
        workspace_dir: Path,
        lock: threading.Lock,
        interval: int = DEFAULT_INTERVAL,
        active_hours: tuple[int, int] = DEFAULT_ACTIVE_HOURS,
    ):
        self.heartbeat_path = workspace_dir / "HEARTBEAT.md"
        self._lock = lock
        self.interval = interval
        self.active_hours = active_hours

        self.running = False
        self.last_run: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._dedup = DedupCache()
        self._output_lock = threading.Lock()
        self._output_queue: list[str] = []

    # -- 启动 / 停止 --

    def start(self, agent_fn: Callable[[str], str]) -> None:
        """启动后台心跳线程. agent_fn(prompt) -> response_text."""
        self._thread = threading.Thread(
            target=self._background_loop,
            args=(agent_fn,),
            daemon=True,
            name="heartbeat",
        )
        self._thread.start()
        log.info("heartbeat: started (interval=%ds, active=%s-%s)",
                 self.interval, self.active_hours[0], self.active_hours[1])

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        log.info("heartbeat: stopped")

    # -- 输出队列 --

    def drain_output(self) -> list[str]:
        """取出并清空待推送的心跳消息."""
        with self._output_lock:
            msgs = list(self._output_queue)
            self._output_queue.clear()
        return msgs

    # -- 6步 should_run 检查链 --

    def should_run(self) -> tuple[bool, str]:
        if not self._is_enabled():
            return False, "disabled (no HEARTBEAT.md)"
        if not self._interval_elapsed():
            elapsed = int(time.time() - self.last_run)
            return False, f"interval not elapsed ({elapsed}s / {self.interval}s)"
        if not self._is_active_hours():
            h = datetime.now().hour
            return False, f"outside active hours ({h}h, active={self.active_hours[0]}-{self.active_hours[1]})"
        if not self._heartbeat_has_content():
            return False, "HEARTBEAT.md has no actionable content"
        if self.running:
            return False, "heartbeat already running"
        return True, "ok"

    def _is_enabled(self) -> bool:
        return self.heartbeat_path.exists()

    def _interval_elapsed(self) -> bool:
        return time.time() - self.last_run >= self.interval

    def _is_active_hours(self) -> bool:
        h = datetime.now().hour
        return self.active_hours[0] <= h < self.active_hours[1]

    def _heartbeat_has_content(self) -> bool:
        """跳过纯 heading 和空 checkbox, 确保文件有真正的指令."""
        if not self.heartbeat_path.exists():
            return False
        content = self.heartbeat_path.read_text(encoding="utf-8")
        for line in content.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^#+(\s|$)", stripped):
                continue
            if re.match(r"^[-*+]\s*(\[[\sXx]?\]\s*)?$", stripped):
                continue
            return True
        return False

    # -- 静默信号处理 --

    def _strip_heartbeat_ok(self, text: str) -> tuple[bool, str]:
        """返回 (is_silent, cleaned_text)."""
        stripped = text.strip()
        if not stripped:
            return True, ""
        without_token = stripped.replace(HEARTBEAT_OK_TOKEN, "").strip()
        if not without_token or len(without_token) <= 5:
            return True, ""
        if HEARTBEAT_OK_TOKEN in stripped:
            return False, without_token
        return False, stripped

    # -- 单次心跳执行 --

    def run_heartbeat_turn(self, agent_fn: Callable[[str], str]) -> str | None:
        """执行一次心跳: 加载指令 -> 调用 agent -> 静默检查 -> 去重检查."""
        heartbeat_content = self.heartbeat_path.read_text(encoding="utf-8").strip()
        heartbeat_prompt = (
            "This is a scheduled heartbeat check. "
            "Follow the HEARTBEAT.md instructions below strictly.\n"
            "Do NOT infer or repeat old tasks from prior context.\n"
            f"If nothing needs attention, respond with exactly: {HEARTBEAT_OK_TOKEN}\n\n"
            f"--- HEARTBEAT.md ---\n{heartbeat_content}\n--- end ---"
        )
        response_text = agent_fn(heartbeat_prompt)
        if not response_text:
            return None
        is_ok, cleaned = self._strip_heartbeat_ok(response_text)
        if is_ok:
            log.debug("heartbeat: silent (%s)", HEARTBEAT_OK_TOKEN)
            return None
        if self._dedup.is_duplicate(cleaned):
            log.debug("heartbeat: duplicate, suppressed")
            return None
        return cleaned

    # -- 后台循环 --

    def _background_loop(self, agent_fn: Callable[[str], str]) -> None:
        while not self._stop_event.is_set():
            should, reason = self.should_run()
            if should:
                acquired = self._lock.acquire(blocking=False)
                if not acquired:
                    log.debug("heartbeat: lock busy, skip")
                    self._stop_event.wait(1.0)
                    continue
                try:
                    self.running = True
                    self.last_run = time.time()
                    log.info("heartbeat: running")
                    result = self.run_heartbeat_turn(agent_fn)
                    if result:
                        log.info("heartbeat: output -> %s", result[:80])
                        with self._output_lock:
                            self._output_queue.append(result)
                except Exception as exc:
                    log.exception("heartbeat: error: %s", exc)
                finally:
                    self.running = False
                    self._lock.release()
            else:
                log.debug("heartbeat: skip (%s)", reason)
            self._stop_event.wait(1.0)

    # -- 状态 --

    def status(self) -> dict:
        should, reason = self.should_run()
        elapsed = int(time.time() - self.last_run) if self.last_run else None
        next_in = max(0, self.interval - int(time.time() - self.last_run)) if self.last_run else self.interval
        return {
            "enabled":      self._is_enabled(),
            "active_hours": self._is_active_hours(),
            "interval":     self.interval,
            "last_run_ago": elapsed,
            "next_in":      next_in,
            "should_run":   should,
            "reason":       reason,
            "running":      self.running,
            "dedup_cache":  self._dedup.size(),
        }
