"""FileChannel — 文件监视通道, 模拟 webhook 行为."""

from datetime import datetime, timezone
from pathlib import Path

from app.channels.base import Channel, InboundMessage

_BASE = Path(__file__).resolve().parents[3]
WORKSPACE_DIR = _BASE / "workspace"

FILE_CHANNEL_INBOX  = WORKSPACE_DIR / ".channels" / "file_inbox.txt"
FILE_CHANNEL_OUTBOX = WORKSPACE_DIR / ".channels" / "file_outbox.txt"


class FileChannel(Channel):
    """监视 inbox 文件新增内容, 回复写入 outbox 文件."""

    def __init__(
        self,
        inbox_path: Path | None = None,
        outbox_path: Path | None = None,
    ) -> None:
        self._inbox  = inbox_path  or FILE_CHANNEL_INBOX
        self._outbox = outbox_path or FILE_CHANNEL_OUTBOX

        self._inbox.parent.mkdir(parents=True, exist_ok=True)
        if not self._inbox.exists():
            self._inbox.write_text("", encoding="utf-8")
        if not self._outbox.exists():
            self._outbox.write_text("", encoding="utf-8")

        self._read_offset: int = self._inbox.stat().st_size

    @property
    def id(self) -> str:
        return "file"

    @property
    def label(self) -> str:
        return f"File ({self._inbox.name})"

    @property
    def max_text_length(self) -> int:
        return 4000

    def receive(self) -> InboundMessage | None:
        current_size = self._inbox.stat().st_size
        if current_size <= self._read_offset:
            return None

        with open(self._inbox, "r", encoding="utf-8") as f:
            f.seek(self._read_offset)
            new_content = f.read()
        self._read_offset = current_size

        lines = [l.strip() for l in new_content.strip().splitlines() if l.strip()]
        if not lines:
            return None

        return InboundMessage(channel=self.id, sender="file_user", text=lines[-1])

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(self._outbox, "a", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(f"[{now}] {chunk}\n")
                f.write("---\n")
