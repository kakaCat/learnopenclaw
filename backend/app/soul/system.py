"""
app/soul/system.py — Soul System (人格注入)

对应 s07_soul_memory.py 中的 SoulSystem.

查找顺序:
  1. workspace/souls/{agent_id}/SOUL.md  (per-agent soul)
  2. workspace/SOUL.md                   (全局 soul)
  3. 空字符串 (无 soul)

SOUL.md 内容拼接到 system prompt 最前面, 影响 agent 的说话风格和价值观.
"""

from __future__ import annotations

from pathlib import Path

# workspace 根目录 (backend/ 的上两级)
_BASE_DIR = Path(__file__).resolve().parents[4]
WORKSPACE_DIR = _BASE_DIR / "workspace"


class SoulSystem:
    """SOUL.md 人格加载器."""

    def __init__(self, workspace_dir: Path | None = None):
        self.workspace_dir = workspace_dir or WORKSPACE_DIR
        self.global_soul_path = self.workspace_dir / "SOUL.md"

    def _soul_path_for(self, agent_id: str) -> Path:
        return self.workspace_dir / "souls" / agent_id / "SOUL.md"

    def load_soul(self, agent_id: str = "") -> str:
        """加载指定 agent 的 soul, 优先 per-agent, 回退全局."""
        if agent_id:
            per_agent = self._soul_path_for(agent_id)
            if per_agent.exists():
                return per_agent.read_text(encoding="utf-8").strip()
        if self.global_soul_path.exists():
            return self.global_soul_path.read_text(encoding="utf-8").strip()
        return ""

    def build_system_prompt(self, base_prompt: str, agent_id: str = "") -> str:
        """组合 soul + base system prompt.

        最终结构:
          [SOUL.md 内容]
          ---
          [Base system prompt]
        """
        soul = self.load_soul(agent_id)
        if soul:
            return f"{soul}\n\n---\n\n{base_prompt}"
        return base_prompt

    def ensure_sample_soul(self) -> None:
        """如果全局 SOUL.md 不存在, 创建示例文件."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if not self.global_soul_path.exists():
            sample = (
                "# Soul\n\n"
                "You are Koda, a thoughtful AI assistant.\n\n"
                "## Personality\n"
                "- Warm but not overly enthusiastic\n"
                "- Prefer concise, clear explanations\n"
                "- Use analogies from nature and engineering when helpful\n\n"
                "## Values\n"
                "- Honesty over comfort\n"
                "- Depth over breadth\n"
                "- Action over speculation\n\n"
                "## Language Style\n"
                "- Direct and clear\n"
                "- No filler phrases\n"
                "- End complex explanations with a one-line summary\n"
            )
            self.global_soul_path.write_text(sample, encoding="utf-8")
