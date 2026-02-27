"""ChannelRegistry — 通道注册表."""

from app.channels.base import Channel, InboundMessage


class ChannelRegistry:
    """管理所有通道插件的注册和查找."""

    def __init__(self) -> None:
        self._channels: dict[str, Channel] = {}

    def register(self, channel: Channel) -> None:
        if channel.id in self._channels:
            raise ValueError(f"Channel already registered: {channel.id}")
        self._channels[channel.id] = channel

    def get(self, channel_id: str) -> Channel | None:
        return self._channels.get(channel_id)

    def list_channels(self) -> list[Channel]:
        return list(self._channels.values())

    def poll_all(self) -> list[InboundMessage]:
        """轮询所有通道, 收集新消息."""
        messages = []
        for channel in self._channels.values():
            msg = channel.receive()
            if msg is not None:
                messages.append(msg)
        return messages
