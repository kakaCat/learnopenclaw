"""
app/routing/config.py — 路由配置加载

对应 s06_routing.py 中的 DEFAULT_CONFIG + load_routing_config().
"""

from __future__ import annotations

import json
import logging
import os

from app.routing.bindings import AgentConfig, Binding

log = logging.getLogger("routing")

_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

DEFAULT_CONFIG: dict = {
    "agents": [
        {
            "id": "main",
            "model": _MODEL,
            "system_prompt": "You are a helpful assistant.",
        },
        {
            "id": "alice",
            "model": _MODEL,
            "system_prompt": (
                "You are Alice, a creative writing assistant. "
                "You speak in a literary, poetic style and help with creative writing tasks."
            ),
        },
        {
            "id": "bob",
            "model": _MODEL,
            "system_prompt": (
                "You are Bob, a technical assistant. "
                "You are precise and methodical, focusing on code and engineering topics."
            ),
        },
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


def load_routing_config(
    config_path: str | None = None,
) -> tuple[dict[str, AgentConfig], list[Binding], str, str]:
    """加载路由配置.

    如果指定了 config_path 则从 JSON 文件读取, 否则使用 DEFAULT_CONFIG.
    返回: (agents_dict, bindings_list, default_agent_id, dm_scope)
    """
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        log.info("loaded routing config from %s", config_path)
    else:
        raw = DEFAULT_CONFIG
        log.info("using default routing config")

    model_fallback = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    agents: dict[str, AgentConfig] = {}
    for a in raw.get("agents", []):
        cfg = AgentConfig(
            id=a["id"],
            model=a.get("model", model_fallback),
            system_prompt=a.get("system_prompt", "You are a helpful assistant."),
            tools=a.get("tools", []),
        )
        agents[cfg.id] = cfg

    bindings: list[Binding] = []
    for b in raw.get("bindings", []):
        bindings.append(Binding(
            channel=b.get("channel"),
            account_id=b.get("account_id"),
            peer_id=b.get("peer_id"),
            peer_kind=b.get("peer_kind"),
            guild_id=b.get("guild_id"),
            agent_id=b.get("agent_id", "main"),
            priority=b.get("priority", 0),
        ))

    default_agent = raw.get("default_agent", "main")
    dm_scope      = raw.get("dm_scope", "per-peer")

    return agents, bindings, default_agent, dm_scope
