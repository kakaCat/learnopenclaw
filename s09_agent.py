"""
s09_agent.py  --  Cron Scheduler (LangChain + DeepSeek 版本)
"When the agent knows time itself"

在 s08_agent.py 基础上增加 Cron 调度系统:
  - CronSchedule: 三种调度类型 (at / every / cron)
  - CronJob: 调度任务, 包含 schedule + payload + state
  - CronStore: JSON 文件持久化, 原子写入
  - CronRunLog: JSONL 追加日志, 带自动修剪
  - CronService: 后台线程, 1 秒轮询, 到期即执行
  - compute_next_run_at: 核心调度算法
  - 自动禁用: 连续 5 次执行错误后自动 disable
  - delete_after_run: 一次性任务执行后自动禁用

=== Part 9 of 9: Build OpenClaw from Scratch ===

    s01: agent loop        s05: gateway server
    s02: tool use          s06: message routing
    s03: session           s07: soul & memory
    s04: multi-channel     s08: heartbeat
    s09: cron scheduler  <<

[ARCHITECTURE]

  HEARTBEAT.md    SOUL.md (per agent)    MEMORY.md (per session)
       |                 |                       |
       v                 v                       v
  HeartbeatRunner  +-- System Prompt Builder --+
  (background)     |  soul + base + memories   |
       |           +---------------------------+
       v                       |
  6-step check                 v
  HEARTBEAT_OK?     +-- Agent Loop (LangChain) --+
  SHA-256 dedup?    |  memory_write / search     |
       |            |  cron_create / list / del  |
       v            +----------------------------+
  Output to user            |
                     RoutingGateway (ws://)
                            |
                     +------+------+
                     |             |
               CronService    HeartbeatRunner
               (background)   (background)

需要在 .env 中配置:
    DEEPSEEK_API_KEY=sk-xxxxx
    HEARTBEAT_INTERVAL=120   # 可选, 默认120秒 (cron演示中心跳不是主角)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import websockets
from websockets.asyncio.server import ServerConnection
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# croniter 用于解析标准 cron 表达式
# pip install croniter
try:
    from croniter import croniter
except ImportError:
    croniter = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# 环境与配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL    = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

GATEWAY_HOST  = os.getenv("GATEWAY_HOST", "127.0.0.1")
GATEWAY_PORT  = int(os.getenv("GATEWAY_PORT", "18789"))
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "")

# 心跳配置 (cron 演示中心跳间隔调长)
HEARTBEAT_INTERVAL   = int(os.getenv("HEARTBEAT_INTERVAL", "120"))
DEDUP_WINDOW_SECONDS = 86400
ACTIVE_HOURS         = (9, 22)
HEARTBEAT_OK_TOKEN   = "HEARTBEAT_OK"

# workspace 根目录
WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"

# 基础系统提示
BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant running on the claw0 framework.\n"
    "Current date and time: {datetime}\n"
    "You have access to memory tools and cron scheduling tools.\n"
    "You can create, list, and delete scheduled tasks (cron jobs).\n"
    "Schedule types: 'at' (one-shot), 'every' (interval), 'cron' (cron expression)."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cron_routing")

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN    = "\033[36m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
DIM     = "\033[2m"
RESET   = "\033[0m"
BOLD    = "\033[1m"
MAGENTA = "\033[35m"
RED     = "\033[31m"
BLUE    = "\033[34m"
ORANGE  = "\033[38;5;208m"

# ---------------------------------------------------------------------------
# CronSchedule 计算 -- compute_next_run_at
# ---------------------------------------------------------------------------

def compute_next_run_at(schedule: dict, now_ts: float) -> float | None:
    """计算调度的下一次触发时间 (Unix timestamp, 秒).

    对应 OpenClaw 的 computeNextRunAtMs(), 但使用秒而非毫秒.
    返回 None 表示已过期或无法计算.
    """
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

        # 锚点公式: anchor + ceil((now - anchor) / interval) * interval
        elapsed = now_ts - anchor_ts
        steps = max(1, math.ceil(elapsed / every_seconds))
        return anchor_ts + steps * every_seconds

    if kind == "cron":
        expr = schedule.get("expr", "").strip()
        if not expr:
            return None
        if croniter is None:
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

            # 防止同秒循环
            retry_ts = math.floor(now_ts) + 1.0
            if tz_str:
                retry_dt = datetime.fromtimestamp(retry_ts, tz=tz_obj)
            else:
                retry_dt = datetime.fromtimestamp(retry_ts).astimezone()
            cron2 = croniter(expr, retry_dt)
            retry_next = cron2.get_next(datetime)
            retry_next_ts = retry_next.timestamp()
            return retry_next_ts if retry_next_ts > now_ts else None
        except Exception:
            return None

    return None

# ---------------------------------------------------------------------------
# CronJob / CronJobState 数据结构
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
    now_ts = time.time()
    return {
        "id": job_id or str(uuid.uuid4())[:8],
        "name": name,
        "enabled": enabled,
        "delete_after_run": delete_after_run,
        "created_at": now_ts,
        "schedule": schedule,
        "payload": payload,
        "state": make_cron_job_state(),
    }


# ---------------------------------------------------------------------------
# CronStore -- JSON 文件持久化
# ---------------------------------------------------------------------------

class CronStore:
    """Cron 任务持久化存储.

    存储路径: workspace/cron/jobs.json
    格式: { "version": 1, "jobs": [...] }
    """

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
            raw = self.store_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("jobs"), list):
                return data["jobs"]
            return []
        except (json.JSONDecodeError, OSError):
            return []

    def save(self, jobs: list[dict]) -> None:
        with self._lock:
            self._save_unlocked(jobs)

    def _save_unlocked(self, jobs: list[dict]) -> None:
        data = {"version": 1, "jobs": jobs}
        content = json.dumps(data, indent=2, ensure_ascii=False, default=str)
        tmp_path = self.store_path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp_path.write_text(content, encoding="utf-8")
            tmp_path.replace(self.store_path)
        except OSError:
            self.store_path.write_text(content, encoding="utf-8")
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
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
                    if "state" not in job:
                        job["state"] = make_cron_job_state()
                    job["state"].update(state_patch)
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
    """Cron 执行日志.

    日志路径: workspace/cron/run-log.jsonl
    每次执行结束后追加一条记录.
    """

    MAX_SIZE_BYTES = 2 * 1024 * 1024  # 2MB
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
            stat = self.log_path.stat()
        except OSError:
            return
        if stat.st_size <= self.MAX_SIZE_BYTES:
            return
        try:
            raw = self.log_path.read_text(encoding="utf-8")
            lines = [l.strip() for l in raw.split("\n") if l.strip()]
            keep_count = self.MAX_LINES // 2
            kept = lines[-keep_count:] if len(lines) > keep_count else lines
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
                recent_lines = lines[-limit:]
                results = []
                for line in recent_lines:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                return results
            except OSError:
                return []


# ---------------------------------------------------------------------------
# CronService -- 后台调度引擎
# ---------------------------------------------------------------------------

class CronService:
    """Cron 调度服务.

    后台线程每秒检查所有任务, 到期执行.
    agent_fn_factory: 返回一个 callable(message) -> str 的工厂函数.
    """

    AUTO_DISABLE_THRESHOLD = 5

    def __init__(
        self,
        store: CronStore,
        run_log: CronRunLog,
        agent_fn_factory: "callable",  # type: ignore[name-defined]
    ):
        self.store = store
        self.run_log = run_log
        self.agent_fn_factory = agent_fn_factory

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._output_queue: list[str] = []
        self._output_lock = threading.Lock()

    def _compute_all_next_runs(self) -> None:
        jobs = self.store.load()
        now = time.time()
        changed = False
        for job in jobs:
            if not job.get("enabled", False):
                if job.get("state", {}).get("next_run_at") is not None:
                    job.setdefault("state", make_cron_job_state())
                    job["state"]["next_run_at"] = None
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
                    error_count = state.get("schedule_error_count", 0) + 1
                    state["schedule_error_count"] = error_count
                    state["next_run_at"] = None
                    if error_count >= 3:
                        job["enabled"] = False
                    changed = True
        if changed:
            self.store.save(jobs)

    def _find_due_jobs(self, now: float) -> list[dict]:
        jobs = self.store.load()
        due = []
        for job in jobs:
            if not job.get("enabled", False):
                continue
            state = job.get("state", {})
            next_run = state.get("next_run_at")
            if next_run is not None and now >= next_run:
                due.append(job)
        return due

    def _execute_job(self, job: dict) -> dict:
        job_id = job.get("id", "?")
        job_name = job.get("name", "unnamed")
        payload = job.get("payload", {})
        message = payload.get("message", payload.get("text", ""))

        start_ts = time.time()
        result = {
            "job_id": job_id,
            "job_name": job_name,
            "status": "ok",
            "error": None,
            "response": "",
            "duration_ms": 0,
        }

        try:
            agent_fn = self.agent_fn_factory()
            response_text = agent_fn(message)
            result["response"] = response_text or ""
            result["status"] = "ok"
        except Exception as exc:
            result["status"] = "error"
            result["error"] = str(exc)

        duration_ms = (time.time() - start_ts) * 1000
        result["duration_ms"] = round(duration_ms, 1)

        state_patch = {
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
                    prev_errors = j.get("state", {}).get("consecutive_errors", 0)
                    state_patch["consecutive_errors"] = prev_errors + 1
                    break

        self.store.update_state(job_id, state_patch)

        if job.get("delete_after_run", False) and result["status"] == "ok":
            self.store.update_job(job_id, {"enabled": False})

        if state_patch.get("consecutive_errors", 0) >= self.AUTO_DISABLE_THRESHOLD:
            self.store.update_job(job_id, {"enabled": False})
            with self._output_lock:
                self._output_queue.append(
                    f"[cron] Job '{job_name}' (id={job_id}) auto-disabled "
                    f"after {self.AUTO_DISABLE_THRESHOLD} consecutive errors."
                )

        log_entry = {
            "ts": time.time(),
            "job_id": job_id,
            "job_name": job_name,
            "action": "finished",
            "status": result["status"],
            "error": result["error"],
            "duration_ms": result["duration_ms"],
            "summary": (result["response"] or "")[:200],
        }
        self.run_log.append(log_entry)

        return result

    def _background_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._compute_all_next_runs()
                now = time.time()
                due_jobs = self._find_due_jobs(now)

                for job in due_jobs:
                    if self._stop_event.is_set():
                        break
                    job_name = job.get("name", "unnamed")
                    result = self._execute_job(job)

                    if result["status"] == "ok" and result["response"]:
                        with self._output_lock:
                            self._output_queue.append(
                                f"Job '{job_name}': {result['response']}"
                            )
                    elif result["status"] == "error":
                        with self._output_lock:
                            self._output_queue.append(
                                f"Job '{job_name}' failed: {result['error']}"
                            )

                    self._compute_all_next_runs()

            except Exception as exc:
                with self._output_lock:
                    self._output_queue.append(f"[cron service error: {exc}]")

            self._stop_event.wait(1.0)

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

    def drain_output(self) -> list[str]:
        with self._output_lock:
            messages = self._output_queue[:]
            self._output_queue.clear()
            return messages

    def trigger_job(self, job_id: str) -> dict | None:
        jobs = self.store.load()
        for job in jobs:
            if job.get("id") == job_id:
                return self._execute_job(job)
        return None

# ---------------------------------------------------------------------------
# Soul System
# ---------------------------------------------------------------------------

class SoulSystem:
    """SOUL.md 人格加载器. 支持 per-agent soul, 回退全局."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = workspace_dir
        self.global_soul_path = workspace_dir / "SOUL.md"

    def _soul_path_for(self, agent_id: str) -> Path:
        return self.workspace_dir / "souls" / agent_id / "SOUL.md"

    def load_soul(self, agent_id: str = "") -> str:
        if agent_id:
            per_agent = self._soul_path_for(agent_id)
            if per_agent.exists():
                return per_agent.read_text(encoding="utf-8").strip()
        if self.global_soul_path.exists():
            return self.global_soul_path.read_text(encoding="utf-8").strip()
        return ""

    def build_system_prompt(self, base_prompt: str, agent_id: str = "") -> str:
        soul = self.load_soul(agent_id)
        if soul:
            return f"{soul}\n\n---\n\n{base_prompt}"
        return base_prompt


# ---------------------------------------------------------------------------
# Memory System
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
    return [t for t in tokens if len(t) > 1]


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    common_keys = set(vec_a.keys()) & set(vec_b.keys())
    if not common_keys:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryStore:
    """双层记忆存储 (per-session 隔离).

    workspace/memory/{session_key}/
        MEMORY.md        <-- session 级常驻记忆
        2026-02-26.md    <-- 每日记忆
    """

    def __init__(self, workspace_dir: Path, session_key: str = "global"):
        safe_key = session_key.replace(":", "_")
        self.memory_dir = workspace_dir / "memory" / safe_key
        self.evergreen_path = self.memory_dir / "MEMORY.md"
        self.daily_dir = self.memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def write_memory(self, content: str, category: str = "general") -> str:
        today = date.today().isoformat()
        path = self.daily_dir / f"{today}.md"
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"\n## [{timestamp}] {category}\n\n{content}\n"
        if not path.exists():
            path.write_text(f"# Memory Log: {today}\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(entry)
        return f"memory/{today}.md"

    def load_evergreen(self) -> str:
        if self.evergreen_path.exists():
            return self.evergreen_path.read_text(encoding="utf-8").strip()
        return ""

    def get_recent_memories(self, days: int = 7) -> list[dict]:
        results = []
        today = date.today()
        for i in range(days):
            d = today - timedelta(days=i)
            path = self.daily_dir / f"{d.isoformat()}.md"
            if path.exists():
                content = path.read_text(encoding="utf-8").strip()
                results.append({
                    "path": f"memory/{d.isoformat()}.md",
                    "date": d.isoformat(),
                    "content": content,
                })
        return results

    def _load_all_chunks(self) -> list[dict]:
        chunks = []
        if self.evergreen_path.exists():
            content = self.evergreen_path.read_text(encoding="utf-8")
            chunks.extend(self._split_by_heading(content, "MEMORY.md"))
        for md_file in sorted(self.daily_dir.glob("*.md"), reverse=True):
            if md_file.name == "MEMORY.md":
                continue
            content = md_file.read_text(encoding="utf-8")
            chunks.extend(self._split_by_heading(content, md_file.name))
        return chunks

    @staticmethod
    def _split_by_heading(content: str, path: str) -> list[dict]:
        lines = content.split("\n")
        chunks: list[dict] = []
        current_lines: list[str] = []
        current_start = 1
        for i, line in enumerate(lines):
            if line.startswith("#") and current_lines:
                text = "\n".join(current_lines).strip()
                if text:
                    chunks.append({
                        "path": path, "text": text,
                        "line_start": current_start,
                        "line_end": current_start + len(current_lines) - 1,
                    })
                current_lines = [line]
                current_start = i + 1
            else:
                current_lines.append(line)
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                chunks.append({
                    "path": path, "text": text,
                    "line_start": current_start,
                    "line_end": current_start + len(current_lines) - 1,
                })
        return chunks

    def search_memory(self, query: str, top_k: int = 5) -> list[dict]:
        chunks = self._load_all_chunks()
        if not chunks:
            return []
        doc_freq: Counter = Counter()
        chunk_tokens_list = []
        for chunk in chunks:
            tokens = _tokenize(chunk["text"])
            for t in set(tokens):
                doc_freq[t] += 1
            chunk_tokens_list.append(tokens)
        n_docs = len(chunks)

        def _idf(term: str) -> float:
            df = doc_freq.get(term, 0)
            return math.log(n_docs / df) if df else 0.0

        query_tokens = _tokenize(query)
        query_tf = Counter(query_tokens)
        query_vec = {t: (count / max(len(query_tokens), 1)) * _idf(t)
                     for t, count in query_tf.items()}
        scored = []
        for i, chunk in enumerate(chunks):
            tokens = chunk_tokens_list[i]
            if not tokens:
                continue
            tf = Counter(tokens)
            chunk_vec = {t: (count / len(tokens)) * _idf(t) for t, count in tf.items()}
            score = _cosine_similarity(query_vec, chunk_vec)
            if score > 0.01:
                scored.append({
                    "path": chunk["path"],
                    "line_start": chunk["line_start"],
                    "line_end": chunk["line_end"],
                    "score": round(score, 4),
                    "snippet": chunk["text"][:300],
                })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# 全局 Soul + Memory 实例
# ---------------------------------------------------------------------------

soul_system = SoulSystem(WORKSPACE_DIR)
_memory_stores: dict[str, MemoryStore] = {}


def get_memory_store(session_key: str) -> MemoryStore:
    if session_key not in _memory_stores:
        _memory_stores[session_key] = MemoryStore(WORKSPACE_DIR, session_key)
    return _memory_stores[session_key]


# ---------------------------------------------------------------------------
# HeartbeatRunner -- 后台心跳线程 (复用 s08 核心逻辑)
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


class HeartbeatRunner:
    """后台心跳线程.

    与主线程共享同一把 threading.Lock:
      - 心跳: lock.acquire(blocking=False)  -- 失败即跳过
      - 用户: lock.acquire(blocking=True)   -- 等心跳完成后进入
    """

    def __init__(
        self,
        workspace_dir: Path,
        lock: threading.Lock,
        interval: int = HEARTBEAT_INTERVAL,
        active_hours: tuple[int, int] = ACTIVE_HOURS,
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

    def start(self, agent_fn) -> None:
        self._thread = threading.Thread(
            target=self._background_loop,
            args=(agent_fn,),
            daemon=True,
            name="heartbeat",
        )
        self._thread.start()
        log.info("heartbeat: started (interval=%ds)", self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        log.info("heartbeat: stopped")

    def drain_output(self) -> list[str]:
        with self._output_lock:
            msgs = list(self._output_queue)
            self._output_queue.clear()
        return msgs

    def should_run(self) -> tuple[bool, str]:
        if not self._is_enabled():
            return False, "disabled (no HEARTBEAT.md)"
        if not self._interval_elapsed():
            return False, f"interval not elapsed ({int(time.time() - self.last_run)}s / {self.interval}s)"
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

    def _strip_heartbeat_ok(self, text: str) -> tuple[bool, str]:
        stripped = text.strip()
        if not stripped:
            return True, ""
        without_token = stripped.replace(HEARTBEAT_OK_TOKEN, "").strip()
        if not without_token or len(without_token) <= 5:
            return True, ""
        if HEARTBEAT_OK_TOKEN in stripped:
            return False, without_token
        return False, stripped

    def run_heartbeat_turn(self, agent_fn) -> str | None:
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

    def _background_loop(self, agent_fn) -> None:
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

# ---------------------------------------------------------------------------
# System Prompt 构建
# ---------------------------------------------------------------------------

# cron_store 在 main() 中初始化后绑定
_cron_store: CronStore | None = None


def build_full_system_prompt(agent_id: str, session_key: str) -> str:
    base = BASE_SYSTEM_PROMPT.format(datetime=datetime.now().strftime("%Y-%m-%d %H:%M"))
    prompt = soul_system.build_system_prompt(base, agent_id)
    memory = get_memory_store(session_key)
    evergreen = memory.load_evergreen()
    if evergreen:
        prompt += f"\n\n---\n\n## Evergreen Memory\n\n{evergreen}"
    recent = memory.get_recent_memories(days=3)
    if recent:
        prompt += "\n\n---\n\n## Recent Memory Context\n"
        for entry in recent:
            snippet = entry["content"][:500]
            prompt += f"\n### {entry['date']}\n{snippet}\n"
    # cron context: 让 agent 知道当前 cron 状态
    if _cron_store is not None:
        jobs = _cron_store.load()
        if jobs:
            prompt += "\n\n---\n\n## Active Cron Jobs\n"
            for job in jobs:
                status = "enabled" if job.get("enabled") else "disabled"
                prompt += f"- [{status}] {job.get('name', '?')} (id={job.get('id', '?')})\n"
    return prompt


# ---------------------------------------------------------------------------
# LangChain 工具
# ---------------------------------------------------------------------------

_current_session_key: str = "global"


@tool
def memory_write(content: str, category: str = "general") -> str:
    """Write a memory to persistent storage. Use this to remember important
    information the user shares: preferences, facts, decisions, names, dates."""
    store = get_memory_store(_current_session_key)
    path = store.write_memory(content, category)
    return json.dumps({"status": "saved", "path": path, "category": category})


@tool
def memory_search(query: str, top_k: int = 5) -> str:
    """Search through stored memories using keyword matching.
    Use this before answering questions about prior conversations,
    user preferences, past decisions, or any previously discussed topics."""
    store = get_memory_store(_current_session_key)
    results = store.search_memory(query, top_k=top_k)
    return json.dumps({"results": results, "total_found": len(results)})


@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


@tool
def cron_create(
    name: str,
    schedule_type: str,
    schedule_value: str,
    message: str,
    delete_after_run: bool = False,
) -> str:
    """Create a new scheduled cron job.
    schedule_type: 'at' for one-shot absolute time, 'every' for interval-based, 'cron' for cron expressions.
    schedule_value: ISO datetime for 'at', seconds (integer) for 'every', cron expression for 'cron' (e.g. '0 9 * * 1').
    message: the instruction to execute when the job fires.
    delete_after_run: true for one-shot jobs that should not repeat."""
    if _cron_store is None:
        return json.dumps({"error": "cron store not initialized"})

    dar = delete_after_run
    if schedule_type == "at":
        schedule = {"kind": "at", "at_time": schedule_value}
        if not delete_after_run:
            dar = True
    elif schedule_type == "every":
        try:
            every_seconds = int(schedule_value)
        except (ValueError, TypeError):
            return json.dumps({"error": f"Invalid interval: {schedule_value}"})
        schedule = {
            "kind": "every",
            "every_seconds": every_seconds,
            "anchor": datetime.now().astimezone().isoformat(),
        }
    elif schedule_type == "cron":
        if croniter is not None:
            try:
                croniter(schedule_value)
            except (ValueError, KeyError) as exc:
                return json.dumps({"error": f"Invalid cron expression: {exc}"})
        schedule = {"kind": "cron", "expr": schedule_value}
    else:
        return json.dumps({"error": f"Unknown schedule_type: {schedule_type}"})

    payload = {"kind": "agent_turn", "message": message}
    job = make_cron_job(name=name, schedule=schedule, payload=payload, delete_after_run=dar)
    next_run = compute_next_run_at(schedule, time.time())
    job["state"]["next_run_at"] = next_run
    _cron_store.add_job(job)

    next_run_str = ""
    if next_run:
        next_run_str = datetime.fromtimestamp(next_run).strftime("%Y-%m-%d %H:%M:%S")

    return json.dumps({
        "status": "created",
        "job_id": job["id"],
        "name": name,
        "schedule_type": schedule_type,
        "next_run": next_run_str,
        "delete_after_run": dar,
    })


@tool
def cron_list() -> str:
    """List all cron jobs with their status, schedule, and next run time."""
    if _cron_store is None:
        return json.dumps({"error": "cron store not initialized"})
    jobs = _cron_store.load()
    result = []
    for job in jobs:
        state = job.get("state", {})
        schedule = job.get("schedule", {})
        next_run = state.get("next_run_at")
        next_run_str = datetime.fromtimestamp(next_run).strftime("%Y-%m-%d %H:%M:%S") if next_run else ""
        last_run = state.get("last_run_at")
        last_run_str = datetime.fromtimestamp(last_run).strftime("%Y-%m-%d %H:%M:%S") if last_run else ""
        result.append({
            "id": job.get("id"),
            "name": job.get("name"),
            "enabled": job.get("enabled", False),
            "schedule": schedule,
            "next_run": next_run_str,
            "last_run": last_run_str,
            "last_status": state.get("last_status"),
            "consecutive_errors": state.get("consecutive_errors", 0),
            "delete_after_run": job.get("delete_after_run", False),
        })
    return json.dumps({"jobs": result, "total": len(result)})


@tool
def cron_delete(job_id: str) -> str:
    """Delete a cron job by its ID."""
    if _cron_store is None:
        return json.dumps({"error": "cron store not initialized"})
    removed = _cron_store.remove_job(job_id)
    if removed:
        return json.dumps({"status": "deleted", "job_id": job_id})
    return json.dumps({"error": f"Job not found: {job_id}"})


TOOLS = [memory_write, memory_search, get_current_time, cron_create, cron_list, cron_delete]
TOOL_HANDLERS: dict[str, Any] = {
    "memory_write":     memory_write,
    "memory_search":    memory_search,
    "get_current_time": get_current_time,
    "cron_create":      cron_create,
    "cron_list":        cron_list,
    "cron_delete":      cron_delete,
}

# ---------------------------------------------------------------------------
# LangChain LLM
# ---------------------------------------------------------------------------

_base_llm = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)
llm_with_tools = _base_llm.bind_tools(TOOLS)
# 心跳和 cron 用无工具 LLM, 降低 token 消耗, 避免副作用
llm_plain = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)

# ---------------------------------------------------------------------------
# Agent Configuration / Binding / Session (复用 s08)
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    id: str
    model: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"AgentConfig(id={self.id!r}, model={self.model!r})"


@dataclass
class Binding:
    channel: str | None = None
    account_id: str | None = None
    peer_id: str | None = None
    peer_kind: str | None = None
    guild_id: str | None = None
    agent_id: str = "main"
    priority: int = 0

    def __repr__(self) -> str:
        conditions = []
        if self.channel:    conditions.append(f"channel={self.channel}")
        if self.account_id: conditions.append(f"account={self.account_id}")
        if self.guild_id:   conditions.append(f"guild={self.guild_id}")
        if self.peer_id:    conditions.append(f"peer={self.peer_id}")
        if self.peer_kind:  conditions.append(f"kind={self.peer_kind}")
        cond_str = ", ".join(conditions) if conditions else "*"
        return f"Binding({cond_str} -> {self.agent_id}, p={self.priority})"


def build_session_key(
    agent_id: str, channel: str, account_id: str,
    peer_kind: str, peer_id: str, dm_scope: str = "per-peer",
) -> str:
    agent_id  = agent_id.strip().lower()
    channel   = channel.strip().lower()
    peer_id   = peer_id.strip().lower()
    peer_kind = peer_kind.strip().lower() or "direct"
    if peer_kind != "direct":
        return f"agent:{agent_id}:{channel}:{peer_kind}:{peer_id}"
    if dm_scope == "main":
        return f"agent:{agent_id}:main"
    elif dm_scope == "per-channel-peer":
        return f"agent:{agent_id}:{channel}:direct:{peer_id}"
    else:
        return f"agent:{agent_id}:direct:{peer_id}"


class MessageRouter:
    def __init__(
        self,
        agents: dict[str, AgentConfig],
        bindings: list[Binding],
        default_agent: str = "main",
        dm_scope: str = "per-peer",
    ) -> None:
        self.agents = agents
        self.bindings = sorted(bindings, key=lambda b: b.priority, reverse=True)
        self.default_agent = default_agent
        self.dm_scope = dm_scope

    def resolve(
        self, channel: str, sender: str,
        peer_kind: str = "direct", guild_id: str | None = None,
        account_id: str | None = None,
    ) -> tuple[AgentConfig, str]:
        matched_agent_id = self.default_agent
        for binding in self.bindings:
            if self._matches(binding, channel, sender, peer_kind, guild_id, account_id):
                matched_agent_id = binding.agent_id
                break
        agent = self.agents.get(matched_agent_id) or self.agents[self.default_agent]
        session_key = build_session_key(
            agent_id=agent.id, channel=channel,
            account_id=account_id or "default", peer_kind=peer_kind,
            peer_id=sender if peer_kind == "direct" else (guild_id or sender),
            dm_scope=self.dm_scope,
        )
        return agent, session_key

    def _matches(self, binding, channel, sender, peer_kind, guild_id, account_id) -> bool:
        if binding.channel    and binding.channel.lower()    != channel.lower():              return False
        if binding.account_id and binding.account_id.lower() != (account_id or "").lower():   return False
        if binding.guild_id   and binding.guild_id.lower()   != (guild_id or "").lower():     return False
        if binding.peer_id    and binding.peer_id.lower()    != sender.lower():               return False
        if binding.peer_kind  and binding.peer_kind.lower()  != peer_kind.lower():            return False
        return True

    def describe_bindings(self) -> str:
        lines = ["Routing bindings (priority desc):"]
        for i, b in enumerate(self.bindings):
            lines.append(f"  [{i}] {b}")
        lines.append(f"  [default] -> {self.default_agent}")
        return "\n".join(lines)


@dataclass
class SessionEntry:
    session_key: str
    agent_id: str = "main"
    messages: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionEntry] = {}

    def get_or_create(self, session_key: str, agent_id: str = "main") -> SessionEntry:
        if session_key not in self._sessions:
            self._sessions[session_key] = SessionEntry(
                session_key=session_key, agent_id=agent_id,
            )
            log.info("session created: %s (agent=%s)", session_key, agent_id)
        return self._sessions[session_key]

    def get_history(self, session_key: str) -> list[dict]:
        entry = self._sessions.get(session_key)
        if entry is None:
            return []
        result = []
        for msg in entry.messages:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                result.append({"role": "assistant", "content": msg.content or ""})
        return result

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "session_key": e.session_key,
                "agent_id": e.agent_id,
                "message_count": len(e.messages),
                "last_active": e.last_active,
            }
            for e in self._sessions.values()
        ]


# ---------------------------------------------------------------------------
# Agent Runner (异步, 带工具循环)
# ---------------------------------------------------------------------------

async def run_agent(agent: AgentConfig, session: SessionEntry, user_text: str) -> str:
    global _current_session_key
    _current_session_key = session.session_key

    session.messages.append(HumanMessage(content=user_text))
    session.last_active = time.time()

    system_prompt = build_full_system_prompt(agent.id, session.session_key)
    messages: list = [SystemMessage(content=system_prompt)] + session.messages

    while True:
        response: AIMessage = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        finish_reason = response.response_metadata.get("finish_reason", "stop")

        if finish_reason == "tool_calls" and response.tool_calls:
            for tool_call in response.tool_calls:
                name    = tool_call["name"]
                args    = tool_call["args"]
                call_id = tool_call["id"]
                log.info("tool call: %s(%s)", name, json.dumps(args, ensure_ascii=False))
                handler = TOOL_HANDLERS.get(name)
                if handler is None:
                    result = f"Error: Unknown tool '{name}'"
                else:
                    try:
                        result = handler.invoke(args)
                    except Exception as exc:
                        result = f"Error: {name} failed: {exc}"
                messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
            continue

        assistant_text = response.content if isinstance(response.content, str) else ""
        break

    session.messages.append(AIMessage(content=assistant_text))
    return assistant_text


# ---------------------------------------------------------------------------
# 心跳 & Cron 专用 agent 函数 (同步, 无工具, 单轮)
# ---------------------------------------------------------------------------

def single_turn_agent_fn(prompt: str) -> str:
    """单轮无工具调用, 用于心跳和 cron job 执行."""
    system_prompt = build_full_system_prompt("main", "global")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    try:
        response = llm_plain.invoke(messages)
        return response.content if isinstance(response.content, str) else ""
    except Exception as exc:
        log.error("single_turn_agent error: %s", exc)
        return ""

# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "agents": [
        {"id": "main",  "model": DEEPSEEK_MODEL, "system_prompt": "You are a helpful assistant."},
        {"id": "alice", "model": DEEPSEEK_MODEL, "system_prompt": "You are Alice, a creative writing assistant. You speak in a literary, poetic style."},
        {"id": "bob",   "model": DEEPSEEK_MODEL, "system_prompt": "You are Bob, a technical assistant. You are precise and methodical."},
    ],
    "bindings": [
        {"peer_id": "user-alice-fan", "agent_id": "alice", "priority": 40},
        {"guild_id": "dev-server",    "agent_id": "bob",   "priority": 30},
        {"channel": "telegram",       "agent_id": "main",  "priority": 10},
        {"channel": "discord",        "agent_id": "main",  "priority": 10},
    ],
    "default_agent": "main",
    "dm_scope": "per-peer",
}


def load_routing_config(config_path: str | None = None) -> tuple[dict[str, AgentConfig], list[Binding], str, str]:
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        log.info("loaded config from %s", config_path)
    else:
        raw = DEFAULT_CONFIG
        log.info("using default config")

    agents: dict[str, AgentConfig] = {}
    for a in raw.get("agents", []):
        cfg = AgentConfig(
            id=a["id"], model=a.get("model", DEEPSEEK_MODEL),
            system_prompt=a.get("system_prompt", "You are a helpful assistant."),
            tools=a.get("tools", []),
        )
        agents[cfg.id] = cfg

    bindings: list[Binding] = []
    for b in raw.get("bindings", []):
        bindings.append(Binding(
            channel=b.get("channel"), account_id=b.get("account_id"),
            peer_id=b.get("peer_id"), peer_kind=b.get("peer_kind"),
            guild_id=b.get("guild_id"), agent_id=b.get("agent_id", "main"),
            priority=b.get("priority", 0),
        ))

    return agents, bindings, raw.get("default_agent", "main"), raw.get("dm_scope", "per-peer")


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Helpers
# ---------------------------------------------------------------------------

JSONRPC_VERSION = "2.0"


def make_result(req_id, result: Any) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result})


def make_error(req_id, code: int, message: str) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": {"code": code, "message": message}})


def make_event(event_type: str, payload: dict[str, Any]) -> str:
    return json.dumps({"jsonrpc": JSONRPC_VERSION, "method": "event", "params": {"type": event_type, **payload}})


PARSE_ERROR      = -32700
INVALID_REQUEST  = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR   = -32603
AUTH_ERROR       = -32000


# ---------------------------------------------------------------------------
# Connected Client
# ---------------------------------------------------------------------------

@dataclass
class ConnectedClient:
    ws: ServerConnection
    client_id: str
    channel: str = "websocket"
    sender: str = ""
    peer_kind: str = "direct"
    guild_id: str = ""
    account_id: str = ""
    connected_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# RoutingGateway (带 Heartbeat + Cron)
# ---------------------------------------------------------------------------

class RoutingGateway:
    """带消息路由 + Soul + Memory + Heartbeat + Cron 的网关服务器.

    在 s08_agent.py 基础上增加:
    - CronService 后台调度线程
    - cron.create / cron.list / cron.delete / cron.trigger RPC
    - cron.log RPC: 查看最近执行日志
    - Cron 输出通过 event 推送给所有连接的客户端
    """

    def __init__(
        self,
        host: str,
        port: int,
        router: MessageRouter,
        sessions: SessionStore,
        cron_service: CronService,
        cron_store: CronStore,
        cron_run_log: CronRunLog,
        token: str = "",
    ) -> None:
        self.host = host
        self.port = port
        self.router = router
        self.sessions = sessions
        self.cron_service = cron_service
        self.cron_store = cron_store
        self.cron_run_log = cron_run_log
        self.token = token
        self.clients: dict[str, ConnectedClient] = {}
        self._start_time = time.time()

        # 互斥锁: 心跳和用户消息共享
        self._lane_lock = threading.Lock()

        # 心跳运行器
        self._heartbeat = HeartbeatRunner(
            workspace_dir=WORKSPACE_DIR,
            lock=self._lane_lock,
            interval=HEARTBEAT_INTERVAL,
        )

        self._methods: dict[str, Any] = {
            "health":              self._handle_health,
            "chat.send":           self._handle_chat_send,
            "chat.history":        self._handle_chat_history,
            "routing.resolve":     self._handle_routing_resolve,
            "routing.bindings":    self._handle_routing_bindings,
            "sessions.list":       self._handle_sessions_list,
            "identify":            self._handle_identify,
            "memory.search":       self._handle_memory_search,
            "memory.write":        self._handle_memory_write,
            "heartbeat.status":    self._handle_heartbeat_status,
            "heartbeat.trigger":   self._handle_heartbeat_trigger,
            "cron.create":         self._handle_cron_create,
            "cron.list":           self._handle_cron_list,
            "cron.delete":         self._handle_cron_delete,
            "cron.trigger":        self._handle_cron_trigger,
            "cron.log":            self._handle_cron_log,
        }

    def _authenticate(self, headers: Any) -> bool:
        if not self.token:
            return True
        auth_header = headers.get("Authorization", "")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return parts[1].strip() == self.token

    async def _heartbeat_broadcast_loop(self) -> None:
        """定期检查心跳输出队列, 广播给所有连接的客户端."""
        while True:
            await asyncio.sleep(1.0)
            msgs = self._heartbeat.drain_output()
            for msg in msgs:
                event = make_event("heartbeat.message", {"text": msg})
                dead = []
                for cid, client in list(self.clients.items()):
                    try:
                        await client.ws.send(event)
                    except Exception:
                        dead.append(cid)
                for cid in dead:
                    self.clients.pop(cid, None)

    async def _cron_broadcast_loop(self) -> None:
        """定期检查 cron 输出队列, 广播给所有连接的客户端."""
        while True:
            await asyncio.sleep(1.0)
            msgs = self.cron_service.drain_output()
            for msg in msgs:
                event = make_event("cron.message", {"text": msg})
                dead = []
                for cid, client in list(self.clients.items()):
                    try:
                        await client.ws.send(event)
                    except Exception:
                        dead.append(cid)
                for cid in dead:
                    self.clients.pop(cid, None)

    async def _handle_connection(self, ws: ServerConnection) -> None:
        client_id = str(uuid.uuid4())[:8]

        if not self._authenticate(ws.request.headers if ws.request else {}):
            await ws.send(make_error(None, AUTH_ERROR, "Authentication failed"))
            await ws.close(4001, "Unauthorized")
            return

        client = ConnectedClient(ws=ws, client_id=client_id)
        self.clients[client_id] = client
        log.info("client %s: connected (total: %d)", client_id, len(self.clients))
        await ws.send(make_event("connect.welcome", {"client_id": client_id}))

        try:
            async for raw_message in ws:
                if isinstance(raw_message, bytes):
                    raw_message = raw_message.decode("utf-8")
                await self._dispatch(client, raw_message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            del self.clients[client_id]
            log.info("client %s: disconnected", client_id)

    async def _dispatch(self, client: ConnectedClient, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await client.ws.send(make_error(None, PARSE_ERROR, "Invalid JSON"))
            return

        if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC_VERSION:
            await client.ws.send(make_error(msg.get("id"), INVALID_REQUEST, "Invalid JSON-RPC"))
            return

        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})

        handler = self._methods.get(method)
        if handler is None:
            await client.ws.send(make_error(req_id, METHOD_NOT_FOUND, f"Unknown: {method}"))
            return

        try:
            result = await handler(client, params)
            await client.ws.send(make_result(req_id, result))
        except Exception as exc:
            log.exception("method %s error", method)
            await client.ws.send(make_error(req_id, INTERNAL_ERROR, str(exc)))

    # -- RPC 方法 -------------------------------------------------------------

    async def _handle_health(self, client: ConnectedClient, params: dict) -> dict:
        jobs = self.cron_store.load()
        enabled_jobs = [j for j in jobs if j.get("enabled")]
        return {
            "status": "ok",
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "connected_clients": len(self.clients),
            "agents": list(self.router.agents.keys()),
            "heartbeat": self._heartbeat.status(),
            "cron": {
                "total_jobs": len(jobs),
                "enabled_jobs": len(enabled_jobs),
            },
        }

    async def _handle_identify(self, client: ConnectedClient, params: dict) -> dict:
        client.channel    = params.get("channel", "websocket")
        client.sender     = params.get("sender", client.client_id)
        client.peer_kind  = params.get("peer_kind", "direct")
        client.guild_id   = params.get("guild_id", "")
        client.account_id = params.get("account_id", "")
        return {"identified": True, "channel": client.channel, "sender": client.sender}

    async def _handle_chat_send(self, client: ConnectedClient, params: dict) -> dict:
        text = params.get("text", "").strip()
        if not text:
            raise ValueError("'text' is required")

        channel    = params.get("channel", client.channel)
        sender     = params.get("sender", client.sender)
        peer_kind  = params.get("peer_kind", client.peer_kind)
        guild_id   = params.get("guild_id", client.guild_id) or None
        account_id = params.get("account_id", client.account_id) or None

        agent_config, session_key = self.router.resolve(
            channel=channel, sender=sender, peer_kind=peer_kind,
            guild_id=guild_id, account_id=account_id,
        )

        await client.ws.send(make_event("chat.typing", {
            "session_key": session_key, "agent_id": agent_config.id,
        }))

        # 主线程阻塞获取锁 (等心跳完成后立即进入)
        self._lane_lock.acquire()
        try:
            session = self.sessions.get_or_create(session_key, agent_id=agent_config.id)
            assistant_text = await run_agent(agent_config, session, text)
        finally:
            self._lane_lock.release()

        return {
            "text": assistant_text,
            "agent_id": agent_config.id,
            "session_key": session_key,
            "message_count": len(session.messages),
        }

    async def _handle_chat_history(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        if not session_key:
            raise ValueError("'session_key' is required")
        messages = self.sessions.get_history(session_key)
        limit = params.get("limit", 50)
        if len(messages) > limit:
            messages = messages[-limit:]
        return {"session_key": session_key, "messages": messages, "total": len(messages)}

    async def _handle_routing_resolve(self, client: ConnectedClient, params: dict) -> dict:
        channel    = params.get("channel", "websocket")
        sender     = params.get("sender", "anonymous")
        peer_kind  = params.get("peer_kind", "direct")
        guild_id   = params.get("guild_id")
        account_id = params.get("account_id")
        agent_config, session_key = self.router.resolve(
            channel=channel, sender=sender, peer_kind=peer_kind,
            guild_id=guild_id, account_id=account_id,
        )
        return {
            "agent_id": agent_config.id,
            "agent_model": agent_config.model,
            "session_key": session_key,
            "system_prompt_preview": (agent_config.system_prompt[:100] + "..."
                                      if len(agent_config.system_prompt) > 100
                                      else agent_config.system_prompt),
        }

    async def _handle_routing_bindings(self, client: ConnectedClient, params: dict) -> dict:
        return {
            "bindings": [
                {"channel": b.channel, "account_id": b.account_id, "peer_id": b.peer_id,
                 "peer_kind": b.peer_kind, "guild_id": b.guild_id,
                 "agent_id": b.agent_id, "priority": b.priority}
                for b in self.router.bindings
            ],
            "default_agent": self.router.default_agent,
            "dm_scope":      self.router.dm_scope,
        }

    async def _handle_sessions_list(self, client: ConnectedClient, params: dict) -> dict:
        return {"sessions": self.sessions.list_sessions()}

    async def _handle_memory_search(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        query       = params.get("query", "").strip()
        top_k       = params.get("top_k", 5)
        if not query:
            raise ValueError("'query' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        results = store.search_memory(query, top_k=top_k)
        return {"results": results, "total_found": len(results), "session_key": session_key}

    async def _handle_memory_write(self, client: ConnectedClient, params: dict) -> dict:
        session_key = params.get("session_key", "")
        content     = params.get("content", "").strip()
        category    = params.get("category", "general")
        if not content:
            raise ValueError("'content' is required")
        store = get_memory_store(session_key) if session_key else MemoryStore(WORKSPACE_DIR, "global")
        path = store.write_memory(content, category)
        return {"status": "saved", "path": path, "category": category, "session_key": session_key}

    async def _handle_heartbeat_status(self, client: ConnectedClient, params: dict) -> dict:
        return self._heartbeat.status()

    async def _handle_heartbeat_trigger(self, client: ConnectedClient, params: dict) -> dict:
        if not self._heartbeat._is_enabled():
            return {"triggered": False, "reason": "disabled (no HEARTBEAT.md)"}
        if not self._heartbeat._heartbeat_has_content():
            return {"triggered": False, "reason": "HEARTBEAT.md has no actionable content"}
        result = self._heartbeat.run_heartbeat_turn(single_turn_agent_fn)
        if result:
            await client.ws.send(make_event("heartbeat.message", {"text": result}))
            return {"triggered": True, "output": result}
        return {"triggered": True, "output": None, "reason": "silent or duplicate"}

    async def _handle_cron_create(self, client: ConnectedClient, params: dict) -> dict:
        """cron.create -- 通过 RPC 创建 cron job."""
        result_json = cron_create.invoke(params)
        return json.loads(result_json)

    async def _handle_cron_list(self, client: ConnectedClient, params: dict) -> dict:
        """cron.list -- 列出所有 cron job."""
        result_json = cron_list.invoke({})
        return json.loads(result_json)

    async def _handle_cron_delete(self, client: ConnectedClient, params: dict) -> dict:
        """cron.delete -- 删除 cron job."""
        job_id = params.get("job_id", "")
        if not job_id:
            raise ValueError("'job_id' is required")
        result_json = cron_delete.invoke({"job_id": job_id})
        return json.loads(result_json)

    async def _handle_cron_trigger(self, client: ConnectedClient, params: dict) -> dict:
        """cron.trigger -- 手动触发一个 cron job."""
        job_id = params.get("job_id", "")
        if not job_id:
            raise ValueError("'job_id' is required")
        result = self.cron_service.trigger_job(job_id)
        if result is None:
            return {"triggered": False, "reason": f"Job not found: {job_id}"}
        if result["status"] == "ok" and result["response"]:
            await client.ws.send(make_event("cron.message", {
                "text": f"Job '{result['job_name']}': {result['response']}",
                "job_id": job_id,
            }))
        return {
            "triggered": True,
            "job_id": job_id,
            "status": result["status"],
            "response": result.get("response", "")[:500],
            "error": result.get("error"),
            "duration_ms": result.get("duration_ms"),
        }

    async def _handle_cron_log(self, client: ConnectedClient, params: dict) -> dict:
        """cron.log -- 查看最近 cron 执行日志."""
        limit = params.get("limit", 20)
        entries = self.cron_run_log.read_recent(limit=limit)
        return {"entries": entries, "total": len(entries)}

    async def start(self) -> None:
        log.info("Cron Routing Gateway (LangChain) starting on ws://%s:%d", self.host, self.port)
        log.info("\n%s", self.router.describe_bindings())

        # 启动心跳后台线程
        self._heartbeat.start(single_turn_agent_fn)

        # 启动 cron 后台线程
        self.cron_service.start()

        async with websockets.serve(self._handle_connection, self.host, self.port):
            log.info("Gateway ready. Waiting for connections...")
            await asyncio.gather(
                asyncio.Future(),                    # 永久运行
                self._heartbeat_broadcast_loop(),    # 广播心跳输出
                self._cron_broadcast_loop(),         # 广播 cron 输出
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import sys

    global _cron_store

    config_path = None
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            config_path = sys.argv[i + 1]
            break

    agents, bindings, default_agent, dm_scope = load_routing_config(config_path)
    router = MessageRouter(agents, bindings, default_agent, dm_scope)

    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    # 如果全局 SOUL.md 不存在, 创建示例
    soul_path = WORKSPACE_DIR / "SOUL.md"
    if not soul_path.exists():
        soul_path.write_text(
            "# Soul\n\nYou are Koda, a thoughtful AI assistant.\n\n"
            "## Personality\n- Warm but not overly enthusiastic\n"
            "- Prefer concise, clear explanations\n\n"
            "## Values\n- Honesty over comfort\n- Depth over breadth\n\n"
            "## Language Style\n- Direct and clear\n- No filler phrases\n",
            encoding="utf-8",
        )
        print(f"{DIM}Created sample SOUL.md at {soul_path}{RESET}")

    # 如果 HEARTBEAT.md 不存在, 创建示例
    heartbeat_path = WORKSPACE_DIR / "HEARTBEAT.md"
    if not heartbeat_path.exists():
        heartbeat_path.write_text(
            "# Heartbeat Instructions\n\n"
            "Check the following and report ONLY if action is needed:\n\n"
            "1. Review today's memory log for any unfinished tasks or pending items.\n"
            "2. If the user mentioned a deadline or reminder, check if it is approaching.\n"
            "3. If there are new daily memories, summarize any actionable items.\n\n"
            f"If nothing needs attention, respond with exactly: {HEARTBEAT_OK_TOKEN}\n",
            encoding="utf-8",
        )
        print(f"{DIM}Created sample HEARTBEAT.md at {heartbeat_path}{RESET}")
        print(f"{DIM}Delete HEARTBEAT.md to disable heartbeat.{RESET}")

    # 初始化 Cron Store
    cron_dir = WORKSPACE_DIR / "cron"
    cron_dir.mkdir(parents=True, exist_ok=True)
    store_path = cron_dir / "jobs.json"
    cron_store = CronStore(store_path)
    _cron_store = cron_store

    # 如果 store 为空, 创建示例 job
    existing_jobs = cron_store.load()
    if not existing_jobs:
        sample_cron_job = make_cron_job(
            name="demo-every-minute",
            schedule={"kind": "cron", "expr": "* * * * *"},
            payload={"kind": "agent_turn", "message": (
                "This is a scheduled check. Briefly state: "
                "'Cron check at [current time]. All systems nominal.' "
                "Keep it under 20 words."
            )},
            job_id="demo-cron",
        )
        sample_cron_job["state"]["next_run_at"] = compute_next_run_at(
            sample_cron_job["schedule"], time.time()
        )

        sample_every_job = make_cron_job(
            name="demo-every-90s",
            schedule={
                "kind": "every",
                "every_seconds": 90,
                "anchor": datetime.now().astimezone().isoformat(),
            },
            payload={"kind": "agent_turn", "message": (
                "This is an interval check (every 90s). "
                "Reply with a very short status update (under 15 words)."
            )},
            enabled=False,
            job_id="demo-every",
        )

        cron_store.save([sample_cron_job, sample_every_job])
        print(f"{DIM}Created sample cron jobs (demo-cron enabled, demo-every disabled){RESET}")

    # 初始化 Cron Run Log
    run_log_path = cron_dir / "run-log.jsonl"
    cron_run_log = CronRunLog(run_log_path)

    # 创建 Cron Service
    def agent_fn_factory():
        return single_turn_agent_fn

    cron_service = CronService(cron_store, cron_run_log, agent_fn_factory)

    if croniter is None:
        print(f"{YELLOW}Warning: croniter not installed. "
              f"'cron' schedule type will not work.{RESET}")
        print(f"{DIM}Install with: pip install croniter{RESET}")

    print("=" * 60)
    print("  OpenClaw Mini -- Section 09: Cron Scheduler (LangChain)")
    print("  When the agent knows time itself")
    print("=" * 60)
    print(f"  Host:      {GATEWAY_HOST}")
    print(f"  Port:      {GATEWAY_PORT}")
    print(f"  Model:     {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
    print(f"  Agents:    {', '.join(agents.keys())}")
    print(f"  Heartbeat: every {HEARTBEAT_INTERVAL}s")
    print(f"  Cron jobs: {len(cron_store.load())} loaded")
    print(f"  Workspace: {WORKSPACE_DIR}")
    print()
    print("  RPC methods:")
    print("    chat.send / chat.history")
    print("    routing.resolve / routing.bindings")
    print("    memory.search / memory.write")
    print("    heartbeat.status / heartbeat.trigger")
    print("    cron.create / cron.list / cron.delete  <- new in s09")
    print("    cron.trigger / cron.log                <- new in s09")
    print("=" * 60)

    sessions = SessionStore()
    gateway = RoutingGateway(
        host=GATEWAY_HOST,
        port=GATEWAY_PORT,
        router=router,
        sessions=sessions,
        cron_service=cron_service,
        cron_store=cron_store,
        cron_run_log=cron_run_log,
        token=GATEWAY_TOKEN,
    )
    asyncio.run(gateway.start())


if __name__ == "__main__":
    main()
