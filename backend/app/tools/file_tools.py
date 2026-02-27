"""
File Tools — bash / read_file / write_file / edit_file / list_directory / get_current_time

职责:
  - 用 @tool 装饰器定义工具
  - 提供 TOOLS 列表供 ChatAgent 注册
  - 安全辅助: safe_path 防路径穿越, truncate 防上下文爆炸
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# 安全辅助
# ---------------------------------------------------------------------------

# 工作目录 -- 所有文件操作相对于此目录
WORKDIR = Path.cwd()

MAX_TOOL_OUTPUT = 50000

DIM   = "\033[2m"
RESET = "\033[0m"


def _print_tool(name: str, detail: str) -> None:
    print(f"  {DIM}[tool: {name}] {detail}{RESET}")


def safe_path(raw: str) -> Path:
    target = (WORKDIR / raw).resolve()
    if not str(target).startswith(str(WORKDIR)):
        raise ValueError(f"Path traversal blocked: {raw} resolves outside WORKDIR")
    return target


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text)} total chars]"


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------


@tool
def bash(command: str, timeout: int = 30) -> str:
    """Run a shell command and return its output. Use for system commands, git, package managers, etc."""
    dangerous = ["rm -rf /", "mkfs", "> /dev/sd", "dd if="]
    for pattern in dangerous:
        if pattern in command:
            return f"Error: Refused to run dangerous command containing '{pattern}'"

    _print_tool("bash", command)
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(WORKDIR),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" + result.stderr) if output else result.stderr
        if result.returncode != 0:
            output += f"\n[exit code: {result.returncode}]"
        return truncate(output) if output else "[no output]"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout}s"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def read_file(file_path: str) -> str:
    """Read the contents of a file."""
    _print_tool("read_file", file_path)
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"Error: File not found: {file_path}"
        if not target.is_file():
            return f"Error: Not a file: {file_path}"
        return truncate(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file. Creates parent directories if needed. Overwrites existing content."""
    _print_tool("write_file", file_path)
    try:
        target = safe_path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} chars to {file_path}"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def edit_file(file_path: str, old_string: str, new_string: str) -> str:
    """
    Replace an exact string in a file with a new string.
    The old_string must appear exactly once in the file.
    Always read the file first to get the exact text to replace.
    """
    _print_tool("edit_file", f"{file_path} (replace {len(old_string)} chars)")
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"Error: File not found: {file_path}"

        content = target.read_text(encoding="utf-8")
        count = content.count(old_string)

        if count == 0:
            return "Error: old_string not found in file. Make sure it matches exactly."
        if count > 1:
            return (
                f"Error: old_string found {count} times. "
                "It must be unique. Provide more surrounding context."
            )

        new_content = content.replace(old_string, new_string, 1)
        target.write_text(new_content, encoding="utf-8")
        return f"Successfully edited {file_path}"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

@tool
def list_directory(path: str = ".") -> str:
    """List files and directories at the given path (relative to WORKDIR)."""
    _print_tool("list_directory", path)
    try:
        target = safe_path(path)
        if not target.is_dir():
            return f"Error: not a directory: {path}"
        entries = []
        for entry in sorted(target.iterdir()):
            if entry.name.startswith("."):
                continue
            kind = "dir" if entry.is_dir() else "file"
            size = entry.stat().st_size if entry.is_file() else 0
            entries.append(f"  [{kind}] {entry.name}" + (f"  ({size} bytes)" if size else ""))
        return "\n".join(entries) if entries else "(empty directory)"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def get_current_time() -> str:
    """Get the current date and time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


TOOLS = [bash, read_file, write_file, edit_file, list_directory, get_current_time]
