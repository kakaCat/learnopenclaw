"""
Gateway Core — 多通道消息分发

对应 s04_multi_channel.py 的 build_session_key + gateway_poll_once.
s06 升级: build_session_key 委托给 app.routing.bindings, 支持 dm_scope.

Gateway 做三件事:
  1. 轮询所有通道, 收集新消息
  2. 为每条消息确定 session key, 调用 ChatAgent
  3. 将回复发回对应通道
"""

from app.channels.registry import ChannelRegistry
from app.routing.bindings import build_session_key as _routing_build_session_key


def build_session_key(channel_id: str, sender: str, agent_id: str = "main") -> str:
    """根据通道和发送者构建 session key (per-peer 模式).

    格式: agent:<agent_id>:direct:<sender>
    保持与旧版兼容, 内部委托给 routing.build_session_key.
    """
    return _routing_build_session_key(
        agent_id=agent_id,
        channel=channel_id,
        account_id="default",
        peer_kind="direct",
        peer_id=sender,
        dm_scope="per-peer",
    )


def gateway_poll_once(
    registry: ChannelRegistry,
    agent,          # ChatAgent, 避免循环导入用 Any
) -> int:
    """执行一次全通道轮询, 返回处理的消息数."""
    messages = registry.poll_all()
    processed = 0

    for msg in messages:
        channel = registry.get(msg.channel)
        if not channel:
            print(f"  [gateway] Unknown channel: {msg.channel}, skipping")
            continue

        session_key = build_session_key(msg.channel, msg.sender)
        print(f"  [gateway] {msg.channel}:{msg.sender} -> session {session_key}")
        print(f"  [gateway] message: {msg.text[:80]}{'...' if len(msg.text) > 80 else ''}")

        try:
            response = agent.send(msg.text, session_key)
            channel.send(response)
            processed += 1
            print(f"  [gateway] replied via {msg.channel}")
        except Exception as exc:
            error_msg = f"Error processing message: {exc}"
            print(f"  [gateway] {error_msg}")
            channel.send(f"[Error] {error_msg}")

    return processed
