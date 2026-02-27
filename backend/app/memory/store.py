"""
app/memory/store.py — Memory System (双层记忆)

对应 s07_soul_memory.py 中的 MemoryStore.

双层结构:
  workspace/memory/{session_key}/
    MEMORY.md          <-- 常驻记忆 (evergreen)
    2026-02-26.md      <-- 每日记忆日志

搜索: TF-IDF + 余弦相似度 (教学替代 embedding)
隔离: 每个 session_key 有独立目录, ':' 替换为 '_' 避免路径问题
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

# workspace 根目录
_BASE_DIR = Path(__file__).resolve().parents[4]
WORKSPACE_DIR = _BASE_DIR / "workspace"


# ---------------------------------------------------------------------------
# TF-IDF 辅助
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
    return [t for t in tokens if len(t) > 1]


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------

class MemoryStore:
    """双层记忆存储 (per-session 隔离)."""

    def __init__(self, workspace_dir: Path | None = None, session_key: str = "global"):
        ws = workspace_dir or WORKSPACE_DIR
        safe_key = session_key.replace(":", "_")
        self.memory_dir = ws / "memory" / safe_key
        self.evergreen_path = self.memory_dir / "MEMORY.md"
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    # -- 写入 --

    def write_memory(self, content: str, category: str = "general") -> str:
        """写入当天的记忆文件, 返回相对路径."""
        today = date.today().isoformat()
        path = self.memory_dir / f"{today}.md"
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"\n## [{timestamp}] {category}\n\n{content}\n"
        if not path.exists():
            path.write_text(f"# Memory Log: {today}\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(entry)
        return f"memory/{today}.md"

    # -- 读取 --

    def load_evergreen(self) -> str:
        if self.evergreen_path.exists():
            return self.evergreen_path.read_text(encoding="utf-8").strip()
        return ""

    def get_recent_memories(self, days: int = 7) -> list[dict]:
        results = []
        today = date.today()
        for i in range(days):
            d = today - timedelta(days=i)
            path = self.memory_dir / f"{d.isoformat()}.md"
            if path.exists():
                results.append({
                    "path": f"memory/{d.isoformat()}.md",
                    "date": d.isoformat(),
                    "content": path.read_text(encoding="utf-8").strip(),
                })
        return results

    # -- 搜索 --

    def _load_all_chunks(self) -> list[dict]:
        chunks: list[dict] = []
        if self.evergreen_path.exists():
            chunks.extend(self._split_by_heading(
                self.evergreen_path.read_text(encoding="utf-8"), "MEMORY.md"
            ))
        for md_file in sorted(self.memory_dir.glob("*.md"), reverse=True):
            if md_file.name == "MEMORY.md":
                continue
            chunks.extend(self._split_by_heading(
                md_file.read_text(encoding="utf-8"), md_file.name
            ))
        return chunks

    @staticmethod
    def _split_by_heading(content: str, path: str) -> list[dict]:
        lines = content.split("\n")
        chunks: list[dict] = []
        current: list[str] = []
        start = 1
        for i, line in enumerate(lines):
            if line.startswith("#") and current:
                text = "\n".join(current).strip()
                if text:
                    chunks.append({"path": path, "text": text,
                                   "line_start": start, "line_end": start + len(current) - 1})
                current = [line]
                start = i + 1
            else:
                current.append(line)
        if current:
            text = "\n".join(current).strip()
            if text:
                chunks.append({"path": path, "text": text,
                               "line_start": start, "line_end": start + len(current) - 1})
        return chunks

    def search_memory(self, query: str, top_k: int = 5) -> list[dict]:
        """TF-IDF + 余弦相似度搜索."""
        chunks = self._load_all_chunks()
        if not chunks:
            return []

        doc_freq: Counter = Counter()
        tokens_list = []
        for chunk in chunks:
            tokens = _tokenize(chunk["text"])
            for t in set(tokens):
                doc_freq[t] += 1
            tokens_list.append(tokens)

        n = len(chunks)

        def idf(term: str) -> float:
            df = doc_freq.get(term, 0)
            return math.log(n / df) if df else 0.0

        q_tokens = _tokenize(query)
        q_tf = Counter(q_tokens)
        q_vec = {t: (c / max(len(q_tokens), 1)) * idf(t) for t, c in q_tf.items()}

        scored = []
        for i, chunk in enumerate(chunks):
            tokens = tokens_list[i]
            if not tokens:
                continue
            tf = Counter(tokens)
            vec = {t: (c / len(tokens)) * idf(t) for t, c in tf.items()}
            score = _cosine_similarity(q_vec, vec)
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
# 全局缓存 (避免重复创建)
# ---------------------------------------------------------------------------

_stores: dict[str, MemoryStore] = {}


def get_memory_store(session_key: str, workspace_dir: Path | None = None) -> MemoryStore:
    if session_key not in _stores:
        _stores[session_key] = MemoryStore(workspace_dir, session_key)
    return _stores[session_key]
