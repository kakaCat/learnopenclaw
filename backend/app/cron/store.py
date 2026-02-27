"""
CronStore + CronRunLog + 调度算法

对应 s09_agent.py 中的同名类, 提取为独立模块.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

try:
    from croniter import croniter
except ImportError:
    croniter = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# 调度算法
# ---------------------------------------------------------------------------

def compute_next_run_at(schedule: dict, now_ts: float) -> float | None:
    """计算下一次触发时间 (Unix timestamp 秒). None 表示已过期或无法计算."""
    kind = schedule.get("kind")

    if kind == "at":
        at_time_str = schedule.get("at_time", "")
        if not at_time_str:
            return None
        try:
            dt = datetime.fromisoformat(at_time_str)
            if dt.tzinfo is None:
                dt = dt.astimezone()
            at_ts = dt.timestamp()
        except (ValueError, OSError):
            return None
        return at_ts if at_ts > now_ts else None

    if kind == "every":
        every_seconds = max(1, int(schedule.get("every_seconds", 60)))
        anchor_str = schedule.get("anchor")
        if anchor_str:
            try:
                anchor_dt = datetime.fromisoformat(anchor_str)
                if anchor_dt.tzinfo is None:
                    anchor_dt = anchor_dt.astimezone()
                anchor_ts = anchor_dt.timestamp()
            except (ValueError, OSError):
                anchor_ts = now_ts
        else:
            anchor_ts = now_ts
        if now_ts < anchor_ts:
            return anchor_ts
        elapsed = now_ts - anchor_ts
        steps = max(1, math.ceil(elapsed / every_seconds))
        return anchor_ts + steps * every_seconds

    if kind == "cron":
        expr = schedule.get("expr", "").strip()
        if not expr or croniter is None:
            return None
        try:
            tz_str = schedule.get("tz")
            if tz_str:
                import zoneinfo
                tz_obj = zoneinfo.ZoneInfo(tz_str)
                base_dt = datetime.fromtimestamp(now_ts, tz=tz_obj)
            else:
                base_dt = datetime.fromtimestamp(now_ts).astimezone()
            cron = croniter(expr, base_dt)
            next_dt = cron.get_next(datetime)
            next_ts = next_dt.timestamp()
            if next_ts > now_ts:
                return next_ts
            retry_ts = math.floor(now_ts) + 1.0
            retry_dt = (datetime.fromtimestamp(retry_ts, tz=tz_obj)
                        if tz_str else datetime.fromtimestamp(retry_ts).astimezone())
            cron2 = croniter(expr, retry_dt)
            retry_next_ts = cron2.get_next(datetime).timestamp()
            return retry_next_ts if retry_next_ts > now_ts else None
        except Exception:
            return None

    return None


# ---------------------------------------------------------------------------
# CronJob 工厂
# ---------------------------------------------------------------------------

def make_cron_job_state() -> dict:
    return {
        "next_run_at": None,
        "last_run_at": None,
        "last_status": None,
        "last_error": None,
        "last_duration_ms": None,
        "consecutive_errors": 0,
        "schedule_error_count": 0,
    }


def make_cron_job(
    name: str,
    schedule: dict,
    payload: dict,
    enabled: bool = True,
    delete_after_run: bool = False,
    job_id: str | None = None,
) -> dict:
    return {
        "id": job_id or str(uuid.uuid4())[:8],
        "name": name,
        "enabled": enabled,
        "delete_after_run": delete_after_run,
        "created_at": time.time(),
        "schedule": schedule,
        "payload": payload,
        "state": make_cron_job_state(),
    }


# ---------------------------------------------------------------------------
# CronStore -- JSON 原子写入
# ---------------------------------------------------------------------------

class CronStore:
    """Cron 任务持久化存储 (workspace/cron/jobs.json)."""

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load(self) -> list[dict]:
        with self._lock:
            return self._load_unlocked()

    def _load_unlocked(self) -> list[dict]:
        if not self.store_path.exists():
            return []
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("jobs"), list):
                return data["jobs"]
        except (json.JSONDecodeError, OSError):
            pass
        return []

    def save(self, jobs: list[dict]) -> None:
        with self._lock:
            self._save_unlocked(jobs)

    def _save_unlocked(self, jobs: list[dict]) -> None:
        content = json.dumps({"version": 1, "jobs": jobs}, indent=2,
                              ensure_ascii=False, default=str)
        tmp = self.store_path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(self.store_path)
        except OSError:
            self.store_path.write_text(content, encoding="utf-8")
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def add_job(self, job: dict) -> None:
        with self._lock:
            jobs = self._load_unlocked()
            jobs.append(job)
            self._save_unlocked(jobs)

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            jobs = self._load_unlocked()
            filtered = [j for j in jobs if j.get("id") != job_id]
            if len(filtered) == len(jobs):
                return False
            self._save_unlocked(filtered)
            return True

    def update_state(self, job_id: str, state_patch: dict) -> None:
        with self._lock:
            jobs = self._load_unlocked()
            for job in jobs:
                if job.get("id") == job_id:
                    job.setdefault("state", make_cron_job_state()).update(state_patch)
                    break
            self._save_unlocked(jobs)

    def update_job(self, job_id: str, patch: dict) -> None:
        with self._lock:
            jobs = self._load_unlocked()
            for job in jobs:
                if job.get("id") == job_id:
                    job.update(patch)
                    break
            self._save_unlocked(jobs)


# ---------------------------------------------------------------------------
# CronRunLog -- JSONL 追加日志
# ---------------------------------------------------------------------------

class CronRunLog:
    """Cron 执行日志 (workspace/cron/run-log.jsonl)."""

    MAX_SIZE_BYTES = 2 * 1024 * 1024
    MAX_LINES = 2000

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, entry: dict) -> None:
        with self._lock:
            line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line)
            except OSError:
                return
            self._prune_if_needed()

    def _prune_if_needed(self) -> None:
        try:
            if self.log_path.stat().st_size <= self.MAX_SIZE_BYTES:
                return
            raw = self.log_path.read_text(encoding="utf-8")
            lines = [l.strip() for l in raw.split("\n") if l.strip()]
            kept = lines[-(self.MAX_LINES // 2):]
            self.log_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        except OSError:
            pass

    def read_recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            if not self.log_path.exists():
                return []
            try:
                raw = self.log_path.read_text(encoding="utf-8")
                lines = [l.strip() for l in raw.split("\n") if l.strip()]
                results = []
                for line in lines[-limit:]:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                return results
            except OSError:
                return []
