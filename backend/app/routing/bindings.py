"""
app/routing/bindings.py — 路由绑定规则 + 消息路由器

对应 s06_routing.py 中的:
  - AgentConfig
  - Binding
  - build_session_key()
  - MessageRouter
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger("routing")


# ---------------------------------------------------------------------------
# Agent Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """一个 Agent 的配置."""
    id: str
    model: str
    system_prompt: str
    tools: list[dict] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"AgentConfig(id={self.id!r}, model={self.model!r})"


# ---------------------------------------------------------------------------
# Binding — 路由绑定规则
# ---------------------------------------------------------------------------

@dataclass
class Binding:
    """
    路由绑定规则.
    匹配条件字段为 None 时表示通配.
    priority 越高越优先匹配.
    """
    channel: str | None = None
    account_id: str | None = None
    peer_id: str | None = None
    peer_kind: str | None = None  # "direct" 或 "group"
    guild_id: str | None = None
    agent_id: str = "main"
    priority: int = 0

    def __repr__(self) -> str:
        conditions = []
        if self.channel:
            conditions.append(f"channel={self.channel}")
        if self.account_id:
            conditions.append(f"account={self.account_id}")
        if self.guild_id:
            conditions.append(f"guild={self.guild_id}")
        if self.peer_id:
            conditions.append(f"peer={self.peer_id}")
        if self.peer_kind:
            conditions.append(f"kind={self.peer_kind}")
        cond_str = ", ".join(conditions) if conditions else "*"
        return f"Binding({cond_str} -> {self.agent_id}, p={self.priority})"


# ---------------------------------------------------------------------------
# Session Key Builder
# ---------------------------------------------------------------------------

def build_session_key(
    agent_id: str,
    channel: str,
    account_id: str,
    peer_kind: str,
    peer_id: str,
    dm_scope: str = "per-peer",
) -> str:
    """
    根据 DM scope 构建 session key.

    - "main":             所有 DM 共用一个会话
    - "per-peer":         每个发送者独立会话
    - "per-channel-peer": 同一用户在不同通道有独立会话
    """
    agent_id  = agent_id.strip().lower()
    channel   = channel.strip().lower()
    peer_id   = peer_id.strip().lower().replace(":", "_").replace("/", "_")
    peer_kind = peer_kind.strip().lower() or "direct"

    if peer_kind != "direct":
        return f"agent:{agent_id}:{channel}:{peer_kind}:{peer_id}"

    if dm_scope == "main":
        return f"agent:{agent_id}:main"
    elif dm_scope == "per-channel-peer":
        return f"agent:{agent_id}:{channel}:direct:{peer_id}"
    else:  # per-peer (default)
        return f"agent:{agent_id}:direct:{peer_id}"


# ---------------------------------------------------------------------------
# Message Router
# ---------------------------------------------------------------------------

class MessageRouter:
    """消息路由器. 根据入站消息的来源信息, 解析出负责处理的 Agent 和 session key."""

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
        self,
        channel: str,
        sender: str,
        peer_kind: str = "direct",
        guild_id: str | None = None,
        account_id: str | None = None,
    ) -> tuple[AgentConfig, str]:
        """解析入站消息应由哪个 Agent 处理, 以及使用哪个 session key."""
        matched_agent_id = self.default_agent

        for binding in self.bindings:
            if self._matches(binding, channel, sender, peer_kind, guild_id, account_id):
                matched_agent_id = binding.agent_id
                log.info(
                    "route: matched %s for channel=%s sender=%s kind=%s",
                    binding, channel, sender, peer_kind,
                )
                break

        agent = self.agents.get(matched_agent_id)
        if agent is None:
            log.warning("route: agent %r not found, falling back to %r", matched_agent_id, self.default_agent)
            agent = self.agents[self.default_agent]

        session_key = build_session_key(
            agent_id=agent.id,
            channel=channel,
            account_id=account_id or "default",
            peer_kind=peer_kind,
            peer_id=sender if peer_kind == "direct" else (guild_id or sender),
            dm_scope=self.dm_scope,
        )

        return agent, session_key

    def _matches(
        self,
        binding: Binding,
        channel: str,
        sender: str,
        peer_kind: str,
        guild_id: str | None,
        account_id: str | None,
    ) -> bool:
        if binding.channel and binding.channel.lower() != channel.lower():
            return False
        if binding.account_id and binding.account_id.lower() != (account_id or "").lower():
            return False
        if binding.guild_id and binding.guild_id.lower() != (guild_id or "").lower():
            return False
        if binding.peer_id and binding.peer_id.lower() != sender.lower():
            return False
        if binding.peer_kind and binding.peer_kind.lower() != peer_kind.lower():
            return False
        return True

    def describe_bindings(self) -> str:
        lines = ["Routing bindings (priority desc):"]
        for i, b in enumerate(self.bindings):
            lines.append(f"  [{i}] {b}")
        lines.append(f"  [default] -> {self.default_agent}")
        return "\n".join(lines)
