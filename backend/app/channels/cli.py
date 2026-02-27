"""CLIChannel — 命令行交互通道."""

from app.channels.base import Channel, InboundMessage


class CLIChannel(Channel):
    """从 stdin 读取, 向 stdout 输出."""

    def __init__(self) -> None:
        self._pending: InboundMessage | None = None

    @property
    def id(self) -> str:
        return "cli"

    @property
    def label(self) -> str:
        return "CLI (stdin/stdout)"

    @property
    def max_text_length(self) -> int:
        return 8000

    def enqueue(self, text: str, sender: str = "user") -> None:
        """由 REPL 主循环将用户输入放入通道."""
        self._pending = InboundMessage(channel=self.id, sender=sender, text=text)

    def receive(self) -> InboundMessage | None:
        msg = self._pending
        self._pending = None
        return msg

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        for i, chunk in enumerate(chunks):
            if i > 0:
                print("---")
            print(chunk)
