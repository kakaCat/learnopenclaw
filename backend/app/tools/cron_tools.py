"""
app/tools/cron_tools.py — Cron 调度工具 (cron_create + cron_list + cron_delete)

对应 s09_agent.py 中的 cron_create / cron_list / cron_delete LangChain tools.

工具通过模块级变量 _cron_store 访问 CronStore.
在 main.py lifespan 中初始化后调用 set_cron_store() 绑定.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

from langchain_core.tools import tool

from app.cron.store import CronStore, compute_next_run_at, make_cron_job

try:
    from croniter import croniter
except ImportError:
    croniter = None  # type: ignore[assignment,misc]

# 由 main.py 在 lifespan 中绑定
_cron_store: CronStore | None = None


def set_cron_store(store: CronStore) -> None:
    global _cron_store
    _cron_store = store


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
    message: the instruction the agent will execute when the job fires.
    delete_after_run: true for one-shot jobs that should not repeat."""
    if _cron_store is None:
        return json.dumps({"error": "cron store not initialized"})

    dar = delete_after_run
    if schedule_type == "at":
        schedule: dict = {"kind": "at", "at_time": schedule_value}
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

    next_run_str = (datetime.fromtimestamp(next_run).strftime("%Y-%m-%d %H:%M:%S")
                    if next_run else "")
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
        next_run = state.get("next_run_at")
        last_run = state.get("last_run_at")
        result.append({
            "id": job.get("id"),
            "name": job.get("name"),
            "enabled": job.get("enabled", False),
            "schedule": job.get("schedule", {}),
            "next_run": datetime.fromtimestamp(next_run).strftime("%Y-%m-%d %H:%M:%S") if next_run else "",
            "last_run": datetime.fromtimestamp(last_run).strftime("%Y-%m-%d %H:%M:%S") if last_run else "",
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


CRON_TOOLS = [cron_create, cron_list, cron_delete]
