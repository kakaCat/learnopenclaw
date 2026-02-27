"""
CronService -- 后台调度引擎

每秒轮询所有 enabled job, 到期执行.
对应 s09_agent.py 中的 CronService.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from .store import CronStore, CronRunLog, compute_next_run_at, make_cron_job_state

log = logging.getLogger(__name__)

AUTO_DISABLE_THRESHOLD = 5


class CronService:
    """Cron 调度服务.

    agent_fn_factory: () -> callable(message: str) -> str
    每次执行 job 时调用工厂获取 agent 函数, 避免跨线程共享状态.
    """

    def __init__(
        self,
        store: CronStore,
        run_log: CronRunLog,
        agent_fn_factory: Callable[[], Callable[[str], str]],
    ):
        self.store = store
        self.run_log = run_log
        self.agent_fn_factory = agent_fn_factory

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._output_queue: list[str] = []
        self._output_lock = threading.Lock()

    # -- 生命周期 --

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._compute_all_next_runs()
        self._thread = threading.Thread(
            target=self._background_loop,
            daemon=True,
            name="cron-service",
        )
        self._thread.start()
        log.info("cron service: started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        log.info("cron service: stopped")

    # -- 输出队列 --

    def drain_output(self) -> list[str]:
        with self._output_lock:
            msgs = self._output_queue[:]
            self._output_queue.clear()
            return msgs

    # -- 手动触发 --

    def trigger_job(self, job_id: str) -> dict | None:
        jobs = self.store.load()
        for job in jobs:
            if job.get("id") == job_id:
                return self._execute_job(job)
        return None

    # -- 内部逻辑 --

    def _compute_all_next_runs(self) -> None:
        jobs = self.store.load()
        now = time.time()
        changed = False
        for job in jobs:
            if not job.get("enabled", False):
                if job.get("state", {}).get("next_run_at") is not None:
                    job.setdefault("state", make_cron_job_state())["next_run_at"] = None
                    changed = True
                continue
            state = job.setdefault("state", make_cron_job_state())
            current_next = state.get("next_run_at")
            if current_next is None or now >= current_next:
                try:
                    new_next = compute_next_run_at(job.get("schedule", {}), now)
                    if state.get("next_run_at") != new_next:
                        state["next_run_at"] = new_next
                        changed = True
                    if state.get("schedule_error_count", 0) > 0:
                        state["schedule_error_count"] = 0
                        changed = True
                except Exception:
                    err_count = state.get("schedule_error_count", 0) + 1
                    state["schedule_error_count"] = err_count
                    state["next_run_at"] = None
                    if err_count >= 3:
                        job["enabled"] = False
                    changed = True
        if changed:
            self.store.save(jobs)

    def _find_due_jobs(self, now: float) -> list[dict]:
        return [
            job for job in self.store.load()
            if job.get("enabled", False)
            and (state := job.get("state", {})).get("next_run_at") is not None
            and now >= state["next_run_at"]
        ]

    def _execute_job(self, job: dict) -> dict:
        job_id = job.get("id", "?")
        job_name = job.get("name", "unnamed")
        payload = job.get("payload", {})
        message = payload.get("message", payload.get("text", ""))

        start_ts = time.time()
        result: dict = {
            "job_id": job_id,
            "job_name": job_name,
            "status": "ok",
            "error": None,
            "response": "",
            "duration_ms": 0,
        }

        try:
            agent_fn = self.agent_fn_factory()
            result["response"] = agent_fn(message) or ""
        except Exception as exc:
            result["status"] = "error"
            result["error"] = str(exc)

        result["duration_ms"] = round((time.time() - start_ts) * 1000, 1)

        state_patch: dict = {
            "last_run_at": time.time(),
            "last_status": result["status"],
            "last_error": result["error"],
            "last_duration_ms": result["duration_ms"],
        }

        if result["status"] == "ok":
            state_patch["consecutive_errors"] = 0
        else:
            jobs = self.store.load()
            for j in jobs:
                if j.get("id") == job_id:
                    state_patch["consecutive_errors"] = (
                        j.get("state", {}).get("consecutive_errors", 0) + 1
                    )
                    break

        self.store.update_state(job_id, state_patch)

        if job.get("delete_after_run", False) and result["status"] == "ok":
            self.store.update_job(job_id, {"enabled": False})

        if state_patch.get("consecutive_errors", 0) >= AUTO_DISABLE_THRESHOLD:
            self.store.update_job(job_id, {"enabled": False})
            with self._output_lock:
                self._output_queue.append(
                    f"[cron] Job '{job_name}' (id={job_id}) auto-disabled "
                    f"after {AUTO_DISABLE_THRESHOLD} consecutive errors."
                )

        self.run_log.append({
            "ts": time.time(),
            "job_id": job_id,
            "job_name": job_name,
            "action": "finished",
            "status": result["status"],
            "error": result["error"],
            "duration_ms": result["duration_ms"],
            "summary": (result["response"] or "")[:200],
        })

        log.info("cron: job '%s' finished status=%s duration=%.0fms",
                 job_name, result["status"], result["duration_ms"])
        return result

    def _background_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._compute_all_next_runs()
                now = time.time()
                for job in self._find_due_jobs(now):
                    if self._stop_event.is_set():
                        break
                    result = self._execute_job(job)
                    if result["status"] == "ok" and result["response"]:
                        with self._output_lock:
                            self._output_queue.append(
                                f"Job '{result['job_name']}': {result['response']}"
                            )
                    elif result["status"] == "error":
                        with self._output_lock:
                            self._output_queue.append(
                                f"Job '{result['job_name']}' failed: {result['error']}"
                            )
                    self._compute_all_next_runs()
            except Exception as exc:
                with self._output_lock:
                    self._output_queue.append(f"[cron service error: {exc}]")
                log.exception("cron service error: %s", exc)
            self._stop_event.wait(1.0)
