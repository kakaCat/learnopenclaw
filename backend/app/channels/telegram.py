"""MockTelegramChannel — 模拟 Telegram Bot 行为的通道."""

import json
from datetime import datetime, timezone
from pathlib import Path

from app.channels.base import Channel, InboundMessage

_BASE = Path(__file__).resolve().parents[3]
WORKSPACE_DIR = _BASE / "workspace"

MOCK_TELEGRAM_INBOX  = WORKSPACE_DIR / ".channels" / "telegram_inbox.txt"
MOCK_TELEGRAM_OUTBOX = WORKSPACE_DIR / ".channels" / "telegram_outbox.txt"


class MockTelegramChannel(Channel):
    """用文件模拟 Telegram getUpdates / sendMessage."""

    def __init__(
        self,
        inbox_path: Path | None = None,
        outbox_path: Path | None = None,
    ) -> None:
        self._inbox  = inbox_path  or MOCK_TELEGRAM_INBOX
        self._outbox = outbox_path or MOCK_TELEGRAM_OUTBOX

        self._inbox.parent.mkdir(parents=True, exist_ok=True)
        if not self._inbox.exists():
            self._inbox.write_text("", encoding="utf-8")
        if not self._outbox.exists():
            self._outbox.write_text("", encoding="utf-8")

        self._read_offset: int = self._inbox.stat().st_size
        self._update_id: int = 0

    @property
    def id(self) -> str:
        return "telegram"

    @property
    def label(self) -> str:
        return "Telegram (Mock)"

    @property
    def max_text_length(self) -> int:
        return 4096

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

        self._update_id += 1
        return InboundMessage(
            channel=self.id,
            sender=f"tg_user_{self._update_id}",
            text=lines[-1],
        )

    def send(self, text: str, media: list | None = None) -> None:
        chunks = self.chunk_text(text)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(self._outbox, "a", encoding="utf-8") as f:
            for chunk in chunks:
                envelope = {
                    "ok": True,
                    "result": {
                        "message_id": self._update_id,
                        "date": now,
                        "text": chunk,
                    },
                }
                f.write(json.dumps(envelope, ensure_ascii=False) + "\n")
