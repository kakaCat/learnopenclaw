"""
GET /health — 健康检查
"""

import time

from fastapi import APIRouter

router = APIRouter()

_start_time = time.time()


@router.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - _start_time, 1),
    }
