"""MCP server exposing a local Qwen4 coding subagent via the Google Antigravity SDK.

Supports both asynchronous start/poll execution (`qwen_start` + `qwen_poll` +
`qwen_cancel`, avoiding client-side MCP tool timeouts) and a synchronous
convenience wrapper (`qwen_coder`). Streams tool calls and responses live to
`<workspace>/qwen_live.log`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sys
import time
import uuid
from typing import Any

from google.antigravity import (
    Agent,
    AgentBehavior,
    BuiltinTools,
    CapabilitiesConfig,
    CompactionConfig,
    LocalOpenAIAgentConfig,
    types,
)
from google.antigravity.hooks import policy
from mcp.server.mcpserver import MCPServer

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [qwen-mcp] %(levelname)s: %(message)s",
)
logger = logging.getLogger("qwen-mcp")

DEFAULT_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://192.168.178.68:9931/v1")
DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "qwen4-35b")
DEFAULT_COMPACTION_THRESHOLD = int(os.environ.get("QWEN_COMPACTION_THRESHOLD", "48000"))
DEFAULT_CLANGD_BIN = os.environ.get("CLANGD_MCP_BIN", "/home/flo/.local/bin/clangd-mcp")
DEFAULT_ENABLE_SANDBOX = os.environ.get("QWEN_ENABLE_SANDBOX", "1") != "0"

SYSTEM_INSTRUCTIONS = (
    "You are qwen-coder, a local coding subagent for implementing well-scoped "
    "tasks, edits, investigations, and refactors.\n"
    "- Stay strictly within the requested scope and workspace.\n"
    "- For C/C++ symbol lookup, definitions, references, call graphs, and "
    "compiler diagnostics, prefer the attached clangd tools when available.\n"
    "- Verify non-trivial edits by building or running targeted checks when possible.\n"
    "- Return a concise summary of what you inspected or changed (including exact "
    "file paths) and any remaining issues."
)

READ_ONLY_TOOLS = [
    BuiltinTools.LIST_DIR,
    BuiltinTools.SEARCH_DIR,
    BuiltinTools.FIND_FILE,
    BuiltinTools.VIEW_FILE,
]

FULL_CODING_TOOLS = [
    *READ_ONLY_TOOLS,
    BuiltinTools.CREATE_FILE,
    BuiltinTools.EDIT_FILE,
    BuiltinTools.RUN_COMMAND,
]


@dataclass
class _Session:
    session_id: str
    workspace: str
    read_only: bool
    clangd_enabled: bool
    agent: Agent
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _TaskRun:
    task_id: str
    session: _Session
    live_log: Path
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    status: str = "running"  # running | done | error | cancelled
    tools_called: list[str] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    error: str | None = None
    chat_response: types.ChatResponse | None = None
    asyncio_task: asyncio.Task[None] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def append_event(self, line: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
        entry = f"[{ts}] {line}"
        self.recent_events.append(entry)
        if len(self.recent_events) > 40:
            self.recent_events = self.recent_events[-40:]
        try:
            with self.live_log.open("a", encoding="utf-8") as fh:
                fh.write(entry + "\n")
        except Exception:
            pass

    def snapshot(self) -> dict[str, Any]:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return {
            "task_id": self.task_id,
            "session_id": self.session.session_id,
            "workspace": self.session.workspace,
            "read_only": self.session.read_only,
            "clangd_enabled": self.session.clangd_enabled,
            "live_log": str(self.live_log),
            "status": self.status,
            "elapsed_seconds": round(end - self.started_at, 1),
            "tools_called": list(self.tools_called),
            "recent_events": self.recent_events[-12:],
            "response": "".join(self.text_parts) if self.status == "done" else "",
            "error": self.error,
        }


_SESSIONS: dict[str, _Session] = {}
_TASKS: dict[str, _TaskRun] = {}


def _resolve_compile_commands_dir(
    workspace: Path, explicit_dir: str | None
) -> Path | None:
    """Finds a directory containing compile_commands.json, if present."""
    candidates: list[Path] = []
    if explicit_dir:
        p = Path(explicit_dir)
        candidates.append(p if p.is_absolute() else workspace / p)
    else:
        candidates.extend(
            [workspace / "build", workspace / "Gothic2Engine" / "build", workspace]
        )

    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / "compile_commands.json").is_file():
            return resolved
    return None


def _resolve_workspaces_and_deny_write(
    workspace: Path,
) -> tuple[list[str], list[str]]:
    """Returns (workspaces_to_mount, read_only_prefixes_to_deny_writes)."""
    resolved = workspace.resolve()
    workspaces = [str(resolved)]
    deny_write_prefixes: list[str] = []

    # Support Gothic2Engine round working pairs under <root>/.claude/rNN/<agent>
    # without ever mounting the real Gothic2Engine working tree.
    if (
        len(resolved.parents) >= 3
        and resolved.parents[1].name == ".claude"
        and (resolved / "Gothic2Engine").is_dir()
        and (resolved / "Gothic2EnginePseudo").is_dir()
    ):
        g2_root = resolved.parents[2]
        claude_dir = resolved.parents[1]
        if claude_dir.is_dir():
            workspaces.append(str(claude_dir))
        orig_dir = g2_root / "Gothic2Source_Orig"
        if orig_dir.is_dir():
            workspaces.append(str(orig_dir))
            deny_write_prefixes.append(str(orig_dir))
        pseudo_git = g2_root / "Gothic2EnginePseudo" / ".git"
        if pseudo_git.is_dir():
            workspaces.append(str(pseudo_git))

    return workspaces, deny_write_prefixes


def _is_under_prefix(path_str: str | None, prefixes: list[str]) -> bool:
    if not path_str:
        return False
    try:
        target = str(Path(path_str).expanduser().resolve())
    except Exception:
        target = path_str
    return any(target == p or target.startswith(p + "/") for p in prefixes)


def _build_agent_config(
    workspace: Path,
    *,
    read_only: bool,
    use_clangd: bool,
    compile_commands_dir: str | None,
) -> tuple[LocalOpenAIAgentConfig, bool]:
    abs_workspace = str(workspace.resolve())
    workspaces, deny_write_prefixes = _resolve_workspaces_and_deny_write(workspace)

    mcp_servers: list[types.McpStdioServer | types.McpStreamableHttpServer] = []
    clangd_enabled = False
    if use_clangd and Path(DEFAULT_CLANGD_BIN).is_file():
        cdb_dir = _resolve_compile_commands_dir(workspace, compile_commands_dir)
        if cdb_dir is not None:
            clangd_ws = cdb_dir.parent if cdb_dir.name == "build" else cdb_dir
            mcp_servers.append(
                types.McpStdioServer(
                    name="clangd",
                    command=DEFAULT_CLANGD_BIN,
                    args=[
                        "-compile-commands-dir",
                        str(cdb_dir),
                        "-workspace",
                        str(clangd_ws),
                        "-use-daemon",
                    ],
                    force_all_tools_eager=True,
                )
            )
            clangd_enabled = True
        else:
            logger.info(
                "No compile_commands.json found for %s; starting without clangd",
                abs_workspace,
            )

    enabled_tools = READ_ONLY_TOOLS if read_only else FULL_CODING_TOOLS
    capabilities = CapabilitiesConfig(
        enabled_tools=enabled_tools,
        agent_behavior=AgentBehavior.MINIMAL,
        enable_subagents=False,
        run_command_config=types.RunCommandConfig(
            enable_sandbox=DEFAULT_ENABLE_SANDBOX,
            timeout_seconds=300.0,
        ),
    )

    policies: list[Any] = [
        *policy.workspace_only(workspaces),
        policy.deny(
            "run_command",
            when=lambda args: bool(args.get("BypassSandbox")),
            name="deny_bypass_sandbox",
            reason="Unsandboxed command execution is disabled.",
        ),
    ]
    if deny_write_prefixes:
        for write_tool in ("write_file", "edit_file", "create_file"):
            policies.append(
                policy.deny(
                    write_tool,
                    when=lambda args, _p=deny_write_prefixes: _is_under_prefix(
                        args.get("Path") or args.get("path"), _p
                    ),
                    name=f"deny_readonly_{write_tool}",
                    reason="Target directory is read-only.",
                )
            )
    policies.append(policy.allow_all())

    config = LocalOpenAIAgentConfig(
        base_url=DEFAULT_BASE_URL,
        model=DEFAULT_MODEL,
        system_instructions=SYSTEM_INSTRUCTIONS,
        workspaces=workspaces,
        capabilities=capabilities,
        compaction_config=CompactionConfig(
            token_threshold=DEFAULT_COMPACTION_THRESHOLD
        ),
        mcp_servers=mcp_servers,
        policies=policies,
    )
    return config, clangd_enabled


async def _get_or_create_session(
    *,
    workspace: str,
    session_id: str | None,
    read_only: bool,
    use_clangd: bool,
    compile_commands_dir: str | None,
) -> _Session:
    ws_path = Path(workspace).expanduser().resolve()
    if not ws_path.is_dir():
        raise ValueError(f"Workspace directory does not exist: {ws_path}")

    if session_id is not None:
        session = _SESSIONS.get(session_id)
        if session is None:
            raise ValueError(
                f"Unknown session_id '{session_id}'. Omit session_id to start a new session."
            )
        return session

    config, clangd_enabled = _build_agent_config(
        ws_path,
        read_only=read_only,
        use_clangd=use_clangd,
        compile_commands_dir=compile_commands_dir,
    )
    agent = Agent(config)
    await agent.__aenter__()
    new_id = uuid.uuid4().hex[:12]
    session = _Session(
        session_id=new_id,
        workspace=str(ws_path),
        read_only=read_only,
        clangd_enabled=clangd_enabled,
        agent=agent,
    )
    _SESSIONS[new_id] = session
    logger.info(
        "Started Qwen4 session %s on %s (read_only=%s, clangd=%s)",
        new_id,
        ws_path,
        read_only,
        clangd_enabled,
    )
    return session


async def _run_task(run: _TaskRun, prompt: str) -> None:
    try:
        async with run.session.lock:
            run.append_event(f"START task={run.task_id} session={run.session.session_id}")
            chat_response = await run.session.agent.chat(prompt)
            run.chat_response = chat_response

            async for chunk in chat_response.chunks:
                cls_name = chunk.__class__.__name__
                if cls_name == "ToolCall":
                    name = getattr(chunk, "name", "?")
                    args = getattr(chunk, "args", None)
                    arg_preview = ""
                    if isinstance(args, dict):
                        for k in ("Path", "path", "CommandLine", "command", "query", "symbol"):
                            if k in args:
                                val = str(args[k])
                                arg_preview = f" {k}={val[:100]!r}"
                                break
                    run.tools_called.append(name)
                    run.append_event(f"TOOL_CALL {name}{arg_preview}")
                elif cls_name == "ToolResult":
                    name = getattr(chunk, "name", "?")
                    is_err = getattr(chunk, "is_error", False)
                    run.append_event(f"TOOL_RESULT {name} error={is_err}")
                elif cls_name == "Text":
                    t = getattr(chunk, "text", "")
                    if t:
                        run.text_parts.append(t)

            run.status = "done"
            run.append_event(
                f"DONE task={run.task_id} tools={len(run.tools_called)} chars={sum(len(p) for p in run.text_parts)}"
            )
    except asyncio.CancelledError:
        run.status = "cancelled"
        run.error = "Task cancelled."
        run.append_event(f"CANCELLED task={run.task_id}")
        raise
    except Exception as exc:
        run.status = "error"
        run.error = f"{type(exc).__name__}: {exc}"
        run.append_event(f"ERROR task={run.task_id} {run.error}")
        logger.exception("Task %s failed", run.task_id)
    finally:
        run.finished_at = time.monotonic()
        run.done_event.set()


async def _cancel_task_run(run: _TaskRun) -> None:
    if run.status != "running":
        return
    if run.chat_response is not None:
        try:
            await run.chat_response.cancel()
        except Exception:
            logger.exception("Error cancelling chat_response for %s", run.task_id)
    if run.asyncio_task is not None and not run.asyncio_task.done():
        run.asyncio_task.cancel()
        try:
            await asyncio.wait_for(run.done_event.wait(), timeout=5.0)
        except Exception:
            pass


async def _close_all_sessions() -> None:
    for run in list(_TASKS.values()):
        if run.status == "running":
            await _cancel_task_run(run)
    _TASKS.clear()

    sessions = list(_SESSIONS.values())
    _SESSIONS.clear()
    for session in sessions:
        try:
            await session.agent.__aexit__(None, None, None)
        except Exception:
            logger.exception("Error closing session %s", session.session_id)


@asynccontextmanager
async def _lifespan(_server: MCPServer):
    try:
        yield
    finally:
        await _close_all_sessions()


mcp = MCPServer(
    name="qwen-coder",
    instructions=(
        "Local Qwen4 coding subagent backed by the Antigravity SDK with full "
        "workspace tools (read/search/edit/run_command) and clangd C/C++ support. "
        "For tasks that may take longer than ~2 minutes, prefer qwen_start + "
        "qwen_poll (never hits MCP client timeouts) and tail qwen_live.log. "
        "Pass session_id for follow-up turns and close sessions with qwen_close_session."
    ),
    lifespan=_lifespan,
)


@mcp.tool()
async def qwen_start(
    task: str,
    workspace: str,
    session_id: str | None = None,
    read_only: bool = False,
    use_clangd: bool = True,
    compile_commands_dir: str | None = None,
) -> dict[str, Any]:
    """Start a Qwen4 coding task asynchronously and return immediately with task_id.

    Poll progress and collect the final result with `qwen_poll(task_id)`.
    Live tool calls are streamed to `<workspace>/qwen_live.log`.
    """
    session = await _get_or_create_session(
        workspace=workspace,
        session_id=session_id,
        read_only=read_only,
        use_clangd=use_clangd,
        compile_commands_dir=compile_commands_dir,
    )
    task_id = uuid.uuid4().hex[:12]
    live_log = Path(session.workspace) / "qwen_live.log"
    run = _TaskRun(task_id=task_id, session=session, live_log=live_log)
    _TASKS[task_id] = run
    run.asyncio_task = asyncio.create_task(_run_task(run, task))
    return run.snapshot()


@mcp.tool()
async def qwen_poll(task_id: str, wait_seconds: int = 25) -> dict[str, Any]:
    """Wait up to `wait_seconds` (max 60s) for a Qwen4 task and return its status/result."""
    run = _TASKS.get(task_id)
    if run is None:
        raise ValueError(f"Unknown task_id '{task_id}'.")
    timeout = max(0, min(int(wait_seconds), 60))
    if not run.done_event.is_set() and timeout > 0:
        try:
            await asyncio.wait_for(run.done_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
    return run.snapshot()


@mcp.tool()
async def qwen_cancel(task_id: str) -> dict[str, Any]:
    """Cancel a running Qwen4 task cleanly."""
    run = _TASKS.get(task_id)
    if run is None:
        raise ValueError(f"Unknown task_id '{task_id}'.")
    await _cancel_task_run(run)
    return run.snapshot()


@mcp.tool()
async def qwen_coder(
    task: str,
    workspace: str,
    session_id: str | None = None,
    read_only: bool = False,
    use_clangd: bool = True,
    compile_commands_dir: str | None = None,
) -> dict[str, Any]:
    """Run or continue a short (<2.5 min) coding task on local Qwen4 (qwen4-35b).

    If the task is still running after 140s, returns gracefully with `status='running'`
    and `task_id` so you can continue waiting via `qwen_poll(task_id)` instead of
    hitting the MCP client timeout.
    """
    started = await qwen_start(
        task=task,
        workspace=workspace,
        session_id=session_id,
        read_only=read_only,
        use_clangd=use_clangd,
        compile_commands_dir=compile_commands_dir,
    )
    run = _TASKS[started["task_id"]]
    try:
        await asyncio.wait_for(run.done_event.wait(), timeout=140.0)
    except asyncio.TimeoutError:
        pass
    return run.snapshot()


@mcp.tool()
async def qwen_close_session(session_id: str) -> str:
    """Close a Qwen4 subagent session and free its resources."""
    session = _SESSIONS.pop(session_id, None)
    if session is None:
        return f"Session '{session_id}' was not active."
    for run in list(_TASKS.values()):
        if run.session.session_id == session_id and run.status == "running":
            await _cancel_task_run(run)
    await session.agent.__aexit__(None, None, None)
    return f"Closed session '{session_id}'."


@mcp.tool()
async def qwen_list_sessions() -> list[dict[str, Any]]:
    """List currently active Qwen4 subagent sessions and any running tasks."""
    running_by_session = {
        r.session.session_id: r.task_id
        for r in _TASKS.values()
        if r.status == "running"
    }
    return [
        {
            "session_id": s.session_id,
            "workspace": s.workspace,
            "read_only": s.read_only,
            "clangd_enabled": s.clangd_enabled,
            "running_task_id": running_by_session.get(s.session_id),
        }
        for s in _SESSIONS.values()
    ]


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
