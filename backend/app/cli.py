"""
CLI 入口 — Typer

用法:
    python -m app.cli chat
    python -m app.cli chat --model deepseek-reasoner
    python -m app.cli chat --session main:cli:alice

    python -m app.cli gateway
    python -m app.cli gateway --model deepseek-reasoner
    python -m app.cli gateway --session main:cli:alice

    python -m app.cli route telegram user123
    python -m app.cli route discord dev-person --kind group --guild dev-server
"""

import asyncio
import os
from pathlib import Path

import typer
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=True)

from app.agents.chat_agent import ChatAgent  # noqa: E402
from app.loops import agent_loop             # noqa: E402
from app.loops import gateway_loop           # noqa: E402
from app.routing import MessageRouter, load_routing_config  # noqa: E402

YELLOW = "\033[33m"
DIM    = "\033[2m"
RESET  = "\033[0m"

app = typer.Typer(help="Mini-Claw CLI — LangChain + DeepSeek")


def _check_api_key() -> None:
    if not os.getenv("DEEPSEEK_API_KEY"):
        typer.echo(f"{YELLOW}Error: DEEPSEEK_API_KEY not set.{RESET}")
        typer.echo(f"{DIM}Add DEEPSEEK_API_KEY=sk-... to your .env file.{RESET}")
        raise typer.Exit(1)


@app.command()
def chat(
    model: str = typer.Option(None, "--model", "-m", help="覆盖 DEEPSEEK_MODEL"),
    session: str = typer.Option(None, "--session", "-s", help="指定 session key (默认: main:cli:user)"),
) -> None:
    """启动单通道对话式 REPL (s03)."""
    _check_api_key()
    if model:
        os.environ["DEEPSEEK_MODEL"] = model
    agent_loop.run(ChatAgent(), initial_session_key=session)


@app.command()
def gateway(
    model: str = typer.Option(None, "--model", "-m", help="覆盖 DEEPSEEK_MODEL"),
    session: str = typer.Option(None, "--session", "-s", help="指定初始 CLI session key"),
) -> None:
    """启动多通道 Gateway REPL (s04): CLI + File + MockTelegram."""
    _check_api_key()
    if model:
        os.environ["DEEPSEEK_MODEL"] = model
    gateway_loop.run(ChatAgent(), initial_session_key=session)


@app.command()
def serve(
    host:  str  = typer.Option("0.0.0.0", "--host", help="绑定地址"),
    port:  int  = typer.Option(8000,      "--port", "-p", help="监听端口"),
    reload: bool = typer.Option(False,    "--reload", help="开发模式热重载"),
    model: str  = typer.Option(None,      "--model", "-m", help="覆盖 DEEPSEEK_MODEL"),
) -> None:
    """启动 FastAPI 服务 (HTTP + WebSocket, s05)."""
    _check_api_key()
    if model:
        os.environ["DEEPSEEK_MODEL"] = model

    import uvicorn

    typer.echo("=" * 60)
    typer.echo("  Mini-Claw  |  Section 06: Routing Gateway")
    typer.echo(f"  http://localhost:{port}/health")
    typer.echo(f"  http://localhost:{port}/docs")
    typer.echo(f"  ws://localhost:{port}/ws")
    typer.echo(f"  Model: {os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')}")
    typer.echo("=" * 60)

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=reload,
    )


@app.command()
def route(
    channel: str = typer.Argument(..., help="通道名称, 如 telegram / discord / websocket"),
    sender:  str = typer.Argument(..., help="发送者 ID"),
    kind:    str = typer.Option("direct", "--kind", "-k", help="消息类型: direct 或 group"),
    guild:   str = typer.Option(None,    "--guild", "-g", help="群组 ID (group 消息时使用)"),
    config:  str = typer.Option(None,    "--config", "-c", help="路由配置 JSON 文件路径"),
) -> None:
    """诊断路由: 查看消息会被路由到哪个 Agent (不调用 LLM)."""
    agents, bindings, default_agent, dm_scope = load_routing_config(config)
    router = MessageRouter(agents, bindings, default_agent, dm_scope)

    typer.echo(router.describe_bindings())
    typer.echo("")

    agent_cfg, session_key = router.resolve(
        channel=channel,
        sender=sender,
        peer_kind=kind,
        guild_id=guild,
    )

    typer.echo(f"  Input:       channel={channel} sender={sender} kind={kind}" + (f" guild={guild}" if guild else ""))
    typer.echo(f"  Agent:       {agent_cfg.id} ({agent_cfg.model})")
    typer.echo(f"  Session Key: {session_key}")
    typer.echo(f"  Prompt:      {agent_cfg.system_prompt[:80]}...")


@app.command(name="test-client")
def test_client(
    host:  str = typer.Option("127.0.0.1", "--host"),
    port:  int = typer.Option(8000,        "--port", "-p"),
    token: str = typer.Option("",          "--token"),
) -> None:
    """连接到 Gateway 服务器并运行测试序列."""
    import json
    import websockets as _ws

    async def _run() -> None:
        uri = f"ws://{host}:{port}"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        typer.echo(f"[test-client] connecting to {uri} ...")

        async with _ws.connect(uri, additional_headers=headers) as ws:
            welcome = json.loads(await ws.recv())
            typer.echo(f"[test-client] welcome: {json.dumps(welcome, indent=2)}")

            # health
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": "h-1", "method": "health", "params": {}}))
            typer.echo(f"[test-client] health: {json.dumps(json.loads(await ws.recv()), indent=2)}")

            # chat.send
            await ws.send(json.dumps({
                "jsonrpc": "2.0", "id": "c-1", "method": "chat.send",
                "params": {"text": "What is a gateway in software architecture?", "session_key": "test"},
            }))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == "c-1":
                    text = msg.get("result", {}).get("text", "")
                    typer.echo(f"[test-client] chat.send result: {text[:200]}...")
                    break
                typer.echo(f"[test-client] event: {msg.get('params', {}).get('type', '?')}")

            # chat.history
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": "h-2", "method": "chat.history", "params": {"session_key": "test"}}))
            hist = json.loads(await ws.recv())
            typer.echo(f"[test-client] chat.history: {hist.get('result', {}).get('total', 0)} messages")

            # channels.status
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": "s-1", "method": "channels.status", "params": {}}))
            typer.echo(f"[test-client] channels.status: {json.dumps(json.loads(await ws.recv()).get('result', {}), indent=2)}")

            # unknown method
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": "e-1", "method": "no.such.method", "params": {}}))
            err = json.loads(await ws.recv())
            typer.echo(f"[test-client] error test: {json.dumps(err.get('error', {}))}")

        typer.echo("[test-client] done")

    asyncio.run(_run())


if __name__ == "__main__":
    app()
