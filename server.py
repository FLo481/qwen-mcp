"""Generic MCP server exposing a local OpenAI-compatible coding subagent via the
Google Antigravity SDK.

Supports both asynchronous start/poll execution (`qwen_start` + `qwen_poll` +
`qwen_cancel`, avoiding client-side MCP tool timeouts) and a synchronous
convenience wrapper (`qwen_coder`). Streams progress live to `<workspace>/<log_file>`.

Configuration precedence (lowest -> highest):
  1. Built-in generic defaults
  2. Global user config (`~/.config/qwen-mcp/config.json`, if present)
  3. Startup config (`--config <path>` / `QWEN_MCP_CONFIG`, or `./.qwen-mcp.json` /
     `./qwen-mcp.json` in the server's current working directory)
  4. Project config discovered per session workspace (`<ws>/.qwen-mcp.json`,
     `<ws>/*/.qwen-mcp.json`, or nearest ancestor `.qwen-mcp.json`)
  5. Environment variables (`QWEN_BASE_URL`, `QWEN_MODEL`, `QWEN_COMPACTION_THRESHOLD`,
     `CLANGD_MCP_BIN`, `QWEN_ENABLE_SANDBOX`, `QWEN_LOG_MODE`)
  6. Command-line flags (`-out=compact|full` / `--out=compact|full`, `--base-url`,
     `--model`, `--clangd-bin`, `--compaction-threshold`, `--no-sandbox`)
  7. Per-call tool arguments (`out`, `read_only`, `use_clangd`, `compile_commands_dir`, ...)
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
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

CONFIG_FILENAMES = (
    ".agents/plugins/qwen/mcp_config.json",
    ".qwen-mcp.json",
    "qwen-mcp.json",
)
USER_CONFIG_PATH = Path.home() / ".config" / "qwen-mcp" / "config.json"

DEFAULT_SYSTEM_INSTRUCTIONS = (
    "You are a local coding subagent for implementing well-scoped tasks, edits, "
    "investigations, and refactors.\n"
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

_ARG_PREVIEW_KEYS = (
    "file_path",
    "Path",
    "path",
    "directory_path",
    "command_line",
    "CommandLine",
    "command",
    "query",
    "pattern",
    "symbol",
    "uri",
)


def _default_clangd_bin() -> str:
    found = shutil.which("clangd-mcp")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "clangd-mcp"
    return str(local_bin)


def _normalize_out_mode(value: str | None) -> str:
    if not value:
        return "compact"
    v = value.strip().lower()
    if v not in ("compact", "full"):
        raise ValueError(f"Invalid output mode '{value}'. Expected 'compact' or 'full'.")
    return v


@dataclass
class ServerConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen"
    compaction_threshold: int = 48000
    use_clangd: bool = False
    clangd_bin: str = field(default_factory=_default_clangd_bin)
    enable_sandbox: bool = True
    out: str = "compact"  # "compact" | "full"
    log_file: str = "qwen_live.log"
    tool_result_max_chars: int = 1200  # 0 = unlimited in full mode
    command_timeout_seconds: float = 300.0
    auto_mount_git_worktrees: bool = True
    auto_mount_symlinks_ro: bool = True
    worktree_roots: list[str] = field(default_factory=lambda: [".worktrees", ".claude"])
    extra_rw: list[str] = field(default_factory=list)
    extra_ro: list[str] = field(default_factory=list)
    compile_commands_dirs: list[str] = field(default_factory=list)
    system_instructions: str = DEFAULT_SYSTEM_INSTRUCTIONS
    config_sources: list[str] = field(default_factory=list)


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            logger.warning("Ignoring non-object config file %s", path)
            return None
        return data
    except Exception as exc:
        logger.warning("Failed to read config %s: %s", path, exc)
        return None


def _resolve_config_paths(raw_paths: list[str], base_dir: Path) -> list[str]:
    out: list[str] = []
    for item in raw_paths:
        if not item:
            continue
        p = Path(item).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        else:
            p = p.resolve()
        out.append(str(p))
    return out


def _config_base_dir(source_path: Path) -> Path:
    parts = source_path.parts
    if len(parts) >= 4 and parts[-4:] == (".agents", "plugins", "qwen", "mcp_config.json"):
        return source_path.parents[3]
    return source_path.parent


def _apply_config_dict(
    cfg: ServerConfig, data: dict[str, Any], source_path: Path
) -> ServerConfig:
    base_dir = _config_base_dir(source_path)
    updated = replace(
        cfg,
        worktree_roots=list(cfg.worktree_roots),
        extra_rw=list(cfg.extra_rw),
        extra_ro=list(cfg.extra_ro),
        compile_commands_dirs=list(cfg.compile_commands_dirs),
        config_sources=[*cfg.config_sources, str(source_path)],
    )
    if "base_url" in data and data["base_url"]:
        updated.base_url = str(data["base_url"])
    if "model" in data and data["model"]:
        updated.model = str(data["model"])
    if "compaction_threshold" in data and data["compaction_threshold"] is not None:
        updated.compaction_threshold = int(data["compaction_threshold"])
    if "use_clangd" in data and data["use_clangd"] is not None:
        updated.use_clangd = bool(data["use_clangd"])
    if "clangd_bin" in data and data["clangd_bin"]:
        updated.clangd_bin = str(Path(str(data["clangd_bin"])).expanduser())
    if "enable_sandbox" in data and data["enable_sandbox"] is not None:
        updated.enable_sandbox = bool(data["enable_sandbox"])
    if "out" in data and data["out"]:
        updated.out = _normalize_out_mode(str(data["out"]))
    if "log_mode" in data and data["log_mode"]:
        updated.out = _normalize_out_mode(str(data["log_mode"]))
    if "log_file" in data and data["log_file"]:
        updated.log_file = str(data["log_file"])
    if "tool_result_max_chars" in data and data["tool_result_max_chars"] is not None:
        updated.tool_result_max_chars = int(data["tool_result_max_chars"])
    if "command_timeout_seconds" in data and data["command_timeout_seconds"] is not None:
        updated.command_timeout_seconds = float(data["command_timeout_seconds"])
    if "auto_mount_git_worktrees" in data and data["auto_mount_git_worktrees"] is not None:
        updated.auto_mount_git_worktrees = bool(data["auto_mount_git_worktrees"])
    if "auto_mount_symlinks_ro" in data and data["auto_mount_symlinks_ro"] is not None:
        updated.auto_mount_symlinks_ro = bool(data["auto_mount_symlinks_ro"])
    if "worktree_roots" in data and isinstance(data["worktree_roots"], list):
        updated.worktree_roots = [str(x) for x in data["worktree_roots"] if x]
    if "extra_rw" in data and isinstance(data["extra_rw"], list):
        for p in _resolve_config_paths([str(x) for x in data["extra_rw"]], base_dir):
            if p not in updated.extra_rw:
                updated.extra_rw.append(p)
    if "extra_ro" in data and isinstance(data["extra_ro"], list):
        for p in _resolve_config_paths([str(x) for x in data["extra_ro"]], base_dir):
            if p not in updated.extra_ro:
                updated.extra_ro.append(p)
    if "compile_commands_dirs" in data and isinstance(data["compile_commands_dirs"], list):
        for p in _resolve_config_paths(
            [str(x) for x in data["compile_commands_dirs"]], base_dir
        ):
            if p not in updated.compile_commands_dirs:
                updated.compile_commands_dirs.append(p)
    if "system_instructions" in data and data["system_instructions"]:
        updated.system_instructions = str(data["system_instructions"])
    return updated


def _apply_env_overrides(cfg: ServerConfig) -> ServerConfig:
    updated = replace(
        cfg,
        worktree_roots=list(cfg.worktree_roots),
        extra_rw=list(cfg.extra_rw),
        extra_ro=list(cfg.extra_ro),
        compile_commands_dirs=list(cfg.compile_commands_dirs),
        config_sources=list(cfg.config_sources),
    )
    if os.environ.get("QWEN_BASE_URL"):
        updated.base_url = os.environ["QWEN_BASE_URL"]
    if os.environ.get("QWEN_MODEL"):
        updated.model = os.environ["QWEN_MODEL"]
    if os.environ.get("QWEN_COMPACTION_THRESHOLD"):
        updated.compaction_threshold = int(os.environ["QWEN_COMPACTION_THRESHOLD"])
    if os.environ.get("QWEN_USE_CLANGD") is not None:
        updated.use_clangd = os.environ["QWEN_USE_CLANGD"].strip().lower() not in (
            "",
            "0",
            "false",
            "no",
        )
    if os.environ.get("CLANGD_MCP_BIN"):
        updated.clangd_bin = str(Path(os.environ["CLANGD_MCP_BIN"]).expanduser())
    if os.environ.get("QWEN_ENABLE_SANDBOX") is not None:
        updated.enable_sandbox = os.environ["QWEN_ENABLE_SANDBOX"] != "0"
    if os.environ.get("QWEN_LOG_MODE"):
        updated.out = _normalize_out_mode(os.environ["QWEN_LOG_MODE"])
    return updated


def _apply_cli_overrides(cfg: ServerConfig, ns: argparse.Namespace) -> ServerConfig:
    updated = replace(
        cfg,
        worktree_roots=list(cfg.worktree_roots),
        extra_rw=list(cfg.extra_rw),
        extra_ro=list(cfg.extra_ro),
        compile_commands_dirs=list(cfg.compile_commands_dirs),
        config_sources=list(cfg.config_sources),
    )
    if ns.base_url:
        updated.base_url = ns.base_url
    if ns.model:
        updated.model = ns.model
    if ns.compaction_threshold is not None:
        updated.compaction_threshold = ns.compaction_threshold
    if ns.clangd is not None:
        updated.use_clangd = ns.clangd
    if ns.clangd_bin:
        updated.clangd_bin = str(Path(ns.clangd_bin).expanduser())
    if ns.no_sandbox:
        updated.enable_sandbox = False
    if ns.out:
        updated.out = _normalize_out_mode(ns.out)
    return updated


def _discover_workspace_configs(workspace: Path) -> list[Path]:
    """Finds project config files for a workspace, ordered outermost -> innermost."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            found.append(rp)

    # Ancestors (outermost -> innermost, excluding workspace itself)
    for parent in reversed(workspace.parents):
        for fname in CONFIG_FILENAMES:
            _add(parent / fname)

    # Workspace itself
    for fname in CONFIG_FILENAMES:
        _add(workspace / fname)

    # Direct child subdirectories (supports multi-repo worktree pairs where the
    # tracked repo sits one level below the agent's workspace directory)
    try:
        children = sorted(p for p in workspace.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError:
        children = []
    for child in children:
        for fname in CONFIG_FILENAMES:
            _add(child / fname)

    return found


def _build_session_config(workspace: Path) -> ServerConfig:
    """Computes effective config for a workspace session (project files + env + CLI)."""
    cfg = ServerConfig()
    if USER_CONFIG_PATH.is_file():
        data = _read_json_file(USER_CONFIG_PATH)
        if data:
            cfg = _apply_config_dict(cfg, data, USER_CONFIG_PATH)

    # Explicit startup config (CLI --config or env QWEN_MCP_CONFIG)
    startup_cfg_path: Path | None = None
    if _CLI_ARGS.config:
        startup_cfg_path = Path(_CLI_ARGS.config).expanduser().resolve()
    elif os.environ.get("QWEN_MCP_CONFIG"):
        startup_cfg_path = Path(os.environ["QWEN_MCP_CONFIG"]).expanduser().resolve()

    if startup_cfg_path is not None:
        data = _read_json_file(startup_cfg_path)
        if data:
            cfg = _apply_config_dict(cfg, data, startup_cfg_path)
    else:
        cwd = Path.cwd().resolve()
        for fname in CONFIG_FILENAMES:
            candidate = cwd / fname
            data = _read_json_file(candidate)
            if data:
                cfg = _apply_config_dict(cfg, data, candidate)
                break

    # Per-workspace project config discovery
    for cfg_path in _discover_workspace_configs(workspace):
        if str(cfg_path) in cfg.config_sources:
            continue
        data = _read_json_file(cfg_path)
        if data:
            cfg = _apply_config_dict(cfg, data, cfg_path)

    cfg = _apply_env_overrides(cfg)
    cfg = _apply_cli_overrides(cfg, _CLI_ARGS)
    return cfg


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    # Support single-dash convenience forms like `-out=full` and `-config=...`
    normalized: list[str] = []
    for arg in argv:
        if arg.startswith("-out=") or arg == "-out":
            normalized.append("-" + arg)
        elif arg.startswith("-config=") or arg == "-config":
            normalized.append("-" + arg)
        else:
            normalized.append(arg)

    parser = argparse.ArgumentParser(
        prog="qwen-mcp",
        description="Generic MCP server exposing a local coding subagent via Antigravity SDK.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a JSON config file (also auto-discovers .qwen-mcp.json).",
    )
    parser.add_argument(
        "--out",
        choices=("compact", "full"),
        default=None,
        help="Live log verbosity: 'compact' (tool calls/results) or 'full' (live thinking, text, full args & results).",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL.")
    parser.add_argument("--model", default=None, help="Model name.")
    parser.add_argument(
        "--clangd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable clangd-mcp integration (disabled by default).",
    )
    parser.add_argument("--clangd-bin", default=None, help="Path to clangd-mcp binary.")
    parser.add_argument(
        "--compaction-threshold",
        type=int,
        default=None,
        help="Token threshold for automatic context compaction.",
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Disable OS command sandbox for run_command.",
    )
    return parser.parse_args(normalized)


_CLI_ARGS: argparse.Namespace = _parse_cli_args([])
_STARTUP_CONFIG: ServerConfig = ServerConfig()


@dataclass
class _Session:
    session_id: str
    workspace: str
    read_only: bool
    clangd_enabled: bool
    config: ServerConfig
    agent: Agent
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _TaskRun:
    task_id: str
    session: _Session
    live_log: Path
    out_mode: str
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    status: str = "running"  # running | done | error | cancelled
    tools_called: list[str] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    thought_chars: int = 0
    error: str | None = None
    chat_response: types.ChatResponse | None = None
    asyncio_task: asyncio.Task[None] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    _stream_section: str | None = None  # None | "thinking" | "response"
    _needs_newline: bool = False

    def _write_raw(self, text: str) -> None:
        try:
            with self.live_log.open("a", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
        except Exception:
            pass

    def _close_stream_section(self) -> None:
        if self._stream_section is not None:
            if self._needs_newline:
                self._write_raw("\n")
                self._needs_newline = False
            self._stream_section = None

    def append_event(self, line: str) -> None:
        self._close_stream_section()
        ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
        entry = f"[{ts}] {line}"
        self.recent_events.append(entry)
        if len(self.recent_events) > 40:
            self.recent_events = self.recent_events[-40:]
        self._write_raw(entry + "\n")

    def append_stream(self, section: str, delta: str) -> None:
        if not delta:
            return
        if self._stream_section != section:
            self._close_stream_section()
            ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
            header = f"[{ts}] --- {section.upper()} ---\n"
            self._write_raw(header)
            self._stream_section = section
        self._write_raw(delta)
        self._needs_newline = not delta.endswith("\n")

    def snapshot(self) -> dict[str, Any]:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return {
            "task_id": self.task_id,
            "session_id": self.session.session_id,
            "workspace": self.session.workspace,
            "model": self.session.config.model,
            "read_only": self.session.read_only,
            "clangd_enabled": self.session.clangd_enabled,
            "out_mode": self.out_mode,
            "live_log": str(self.live_log),
            "status": self.status,
            "elapsed_seconds": round(end - self.started_at, 1),
            "tools_called": list(self.tools_called),
            "thought_chars": self.thought_chars,
            "recent_events": self.recent_events[-12:],
            "response": "".join(self.text_parts) if self.status == "done" else "",
            "error": self.error,
        }


_SESSIONS: dict[str, _Session] = {}
_TASKS: dict[str, _TaskRun] = {}


def _resolve_compile_commands_dir(
    workspace: Path, explicit_dir: str | None, cfg: ServerConfig
) -> Path | None:
    """Finds a directory containing compile_commands.json, if present."""
    candidates: list[Path] = []
    if explicit_dir:
        p = Path(explicit_dir).expanduser()
        candidates.append(p if p.is_absolute() else workspace / p)
    else:
        for d in cfg.compile_commands_dirs:
            candidates.append(Path(d))
        candidates.extend([workspace / "build", workspace])
        # Auto-scan direct child subdirectories (e.g. multi-repo working pairs)
        try:
            children = sorted(
                p for p in workspace.iterdir() if p.is_dir() and not p.is_symlink()
            )
        except OSError:
            children = []
        for child in children:
            candidates.append(child / "build")
            candidates.append(child)

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if (resolved / "compile_commands.json").is_file():
            return resolved
    return None


def _detect_git_worktree_commondir(repo_dir: Path) -> Path | None:
    """If repo_dir is a git worktree (its .git is a file), return its shared .git dir."""
    dot_git = repo_dir / ".git"
    if not dot_git.is_file():
        return None
    try:
        first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except Exception:
        return None
    if not first_line.startswith("gitdir:"):
        return None
    raw_gitdir = first_line[len("gitdir:") :].strip()
    gitdir = Path(raw_gitdir)
    if not gitdir.is_absolute():
        gitdir = (repo_dir / gitdir).resolve()
    else:
        gitdir = gitdir.resolve()
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        return (gitdir / rel).resolve()
    return gitdir if gitdir.is_dir() else None


def _resolve_workspaces_and_deny_write(
    workspace: Path,
    cfg: ServerConfig,
    *,
    extra_workspaces: list[str] | None = None,
    read_only_workspaces: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Returns (workspaces_to_mount, read_only_prefixes_to_deny_writes)."""
    resolved = workspace.resolve()
    workspaces: list[str] = [str(resolved)]
    deny_write_prefixes: list[str] = []

    def _add_ws(path: Path, *, read_only: bool = False) -> None:
        try:
            rp = str(path.resolve())
        except OSError:
            return
        if not Path(rp).is_dir():
            return
        if rp not in workspaces:
            workspaces.append(rp)
        if read_only and rp not in deny_write_prefixes:
            deny_write_prefixes.append(rp)

    # 1. If workspace lives under a recognized worktree container dir (e.g. .worktrees or .claude),
    # mount that container so shared round artifacts/templates are accessible without mounting sibling repos.
    if cfg.worktree_roots:
        root_names = set(cfg.worktree_roots)
        for parent in resolved.parents:
            if parent.name in root_names:
                _add_ws(parent, read_only=False)
                break

    # 2. Generic git worktree support: mount the shared .git dir for workspace or direct child worktrees.
    if cfg.auto_mount_git_worktrees:
        dirs_to_check = [resolved]
        try:
            dirs_to_check.extend(
                p for p in resolved.iterdir() if p.is_dir() and not p.is_symlink()
            )
        except OSError:
            pass
        for d in dirs_to_check:
            common_git = _detect_git_worktree_commondir(d)
            if common_git is not None:
                _add_ws(common_git, read_only=False)

    # 3. Generic symlink read-only mount: any direct child symlink to an external directory
    # (e.g. reference/original assets linked into a working pair) is mounted read-only.
    if cfg.auto_mount_symlinks_ro:
        try:
            for entry in sorted(resolved.iterdir()):
                if entry.is_symlink():
                    target = entry.resolve()
                    if target.is_dir() and not _is_under_prefix(str(target), [str(resolved)]):
                        _add_ws(target, read_only=True)
        except OSError:
            pass

    # 4. Configured extra RW / RO paths
    for p in cfg.extra_rw:
        _add_ws(Path(p), read_only=False)
    for p in cfg.extra_ro:
        _add_ws(Path(p), read_only=True)

    # 5. Per-call extra mounts
    for raw in extra_workspaces or []:
        p = Path(raw).expanduser()
        _add_ws(p if p.is_absolute() else resolved / p, read_only=False)
    for raw in read_only_workspaces or []:
        p = Path(raw).expanduser()
        _add_ws(p if p.is_absolute() else resolved / p, read_only=True)

    return workspaces, deny_write_prefixes


def _is_under_prefix(path_str: str | None, prefixes: list[str]) -> bool:
    if not path_str:
        return False
    try:
        target = str(Path(path_str).expanduser().resolve())
    except Exception:
        target = path_str
    return any(target == p or target.startswith(p + "/") for p in prefixes)


def _format_tool_args(chunk: Any, *, full: bool) -> str:
    args = getattr(chunk, "args", None)
    canonical_path = getattr(chunk, "canonical_path", None)
    if not isinstance(args, dict) or not args:
        return f" path={canonical_path!r}" if canonical_path else ""

    if full:
        try:
            rendered = json.dumps(args, ensure_ascii=False)
        except Exception:
            rendered = repr(args)
        limit = 1600
        if len(rendered) > limit:
            rendered = rendered[:limit] + "...<truncated>"
        return f" {rendered}"

    parts: list[str] = []
    for k in _ARG_PREVIEW_KEYS:
        if k in args and args[k] not in (None, ""):
            val = str(args[k])
            if len(val) > 120:
                val = val[:120] + "..."
            parts.append(f"{k}={val!r}")
            if len(parts) >= 2:
                break
    if not parts and canonical_path:
        parts.append(f"path={canonical_path!r}")
    if not parts:
        try:
            rendered = json.dumps(args, ensure_ascii=False)
        except Exception:
            rendered = repr(args)
        if len(rendered) > 140:
            rendered = rendered[:140] + "..."
        parts.append(rendered)
    return " " + " ".join(parts)


def _format_tool_result(chunk: Any, *, max_chars: int) -> str:
    res = getattr(chunk, "result", None)
    if res is None:
        return ""
    if isinstance(res, str):
        rendered = res
    else:
        try:
            rendered = json.dumps(res, ensure_ascii=False)
        except Exception:
            rendered = repr(res)
    rendered = rendered.strip()
    if not rendered:
        return ""
    if max_chars > 0 and len(rendered) > max_chars:
        return rendered[:max_chars] + f"\n...<truncated {len(rendered) - max_chars} chars>"
    return rendered


def _build_agent_config(
    workspace: Path,
    cfg: ServerConfig,
    *,
    read_only: bool,
    use_clangd: bool,
    compile_commands_dir: str | None,
    extra_workspaces: list[str] | None,
    read_only_workspaces: list[str] | None,
) -> tuple[LocalOpenAIAgentConfig, bool]:
    abs_workspace = str(workspace.resolve())
    workspaces, deny_write_prefixes = _resolve_workspaces_and_deny_write(
        workspace,
        cfg,
        extra_workspaces=extra_workspaces,
        read_only_workspaces=read_only_workspaces,
    )

    mcp_servers: list[types.McpStdioServer | types.McpStreamableHttpServer] = []
    clangd_enabled = False
    if use_clangd and cfg.clangd_bin and Path(cfg.clangd_bin).is_file():
        cdb_dir = _resolve_compile_commands_dir(workspace, compile_commands_dir, cfg)
        if cdb_dir is not None:
            clangd_ws = cdb_dir.parent if cdb_dir.name == "build" else cdb_dir
            mcp_servers.append(
                types.McpStdioServer(
                    name="clangd",
                    command=cfg.clangd_bin,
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
            enable_sandbox=cfg.enable_sandbox,
            timeout_seconds=cfg.command_timeout_seconds,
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
                        args.get("Path") or args.get("path") or args.get("file_path"),
                        _p,
                    ),
                    name=f"deny_readonly_{write_tool}",
                    reason="Target directory is read-only.",
                )
            )
    policies.append(policy.allow_all())

    config = LocalOpenAIAgentConfig(
        base_url=cfg.base_url,
        model=cfg.model,
        system_instructions=cfg.system_instructions,
        workspaces=workspaces,
        capabilities=capabilities,
        compaction_config=CompactionConfig(token_threshold=cfg.compaction_threshold),
        mcp_servers=mcp_servers,
        policies=policies,
    )
    return config, clangd_enabled


async def _get_or_create_session(
    *,
    workspace: str,
    session_id: str | None,
    read_only: bool,
    use_clangd: bool | None,
    compile_commands_dir: str | None,
    extra_workspaces: list[str] | None,
    read_only_workspaces: list[str] | None,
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

    cfg = _build_session_config(ws_path)
    effective_use_clangd = cfg.use_clangd if use_clangd is None else use_clangd
    agent_config, clangd_enabled = _build_agent_config(
        ws_path,
        cfg,
        read_only=read_only,
        use_clangd=effective_use_clangd,
        compile_commands_dir=compile_commands_dir,
        extra_workspaces=extra_workspaces,
        read_only_workspaces=read_only_workspaces,
    )
    agent = Agent(agent_config)
    await agent.__aenter__()
    new_id = uuid.uuid4().hex[:12]
    session = _Session(
        session_id=new_id,
        workspace=str(ws_path),
        read_only=read_only,
        clangd_enabled=clangd_enabled,
        config=cfg,
        agent=agent,
    )
    _SESSIONS[new_id] = session
    logger.info(
        "Started session %s on %s (model=%s, base_url=%s, out=%s, read_only=%s, clangd=%s, configs=%s)",
        new_id,
        ws_path,
        cfg.model,
        cfg.base_url,
        cfg.out,
        read_only,
        clangd_enabled,
        cfg.config_sources,
    )
    return session


async def _run_task(run: _TaskRun, prompt: str) -> None:
    full = run.out_mode == "full"
    max_res_chars = run.session.config.tool_result_max_chars
    try:
        async with run.session.lock:
            run.append_event(
                f"START task={run.task_id} session={run.session.session_id} "
                f"model={run.session.config.model} out={run.out_mode}"
            )
            chat_response = await run.session.agent.chat(prompt)
            run.chat_response = chat_response

            async for chunk in chat_response.chunks:
                if isinstance(chunk, types.Thought):
                    t = chunk.text or ""
                    if t:
                        run.thought_chars += len(t)
                        if full:
                            run.append_stream("thinking", t)
                elif isinstance(chunk, types.Text):
                    t = chunk.text or ""
                    if t:
                        run.text_parts.append(t)
                        if full:
                            run.append_stream("response", t)
                elif isinstance(chunk, types.ToolCall):
                    name = str(chunk.name)
                    arg_str = _format_tool_args(chunk, full=full)
                    run.tools_called.append(name)
                    run.append_event(f"TOOL_CALL {name}{arg_str}")
                elif isinstance(chunk, types.ToolResult):
                    name = str(chunk.name)
                    err = chunk.error
                    if err:
                        run.append_event(f"TOOL_RESULT {name} ERROR: {err}")
                    else:
                        run.append_event(f"TOOL_RESULT {name} ok")
                    if full:
                        body = _format_tool_result(chunk, max_chars=max_res_chars)
                        if body:
                            run._write_raw(body + "\n")
                else:
                    if full:
                        run.append_event(f"EVENT {type(chunk).__name__}: {chunk!r}")

            run.status = "done"
            usage = chat_response.usage_metadata
            usage_str = ""
            if usage is not None:
                usage_str = (
                    f" tokens(in={usage.prompt_token_count},"
                    f"think={usage.thoughts_token_count},"
                    f"out={usage.candidates_token_count},"
                    f"total={usage.total_token_count})"
                )
            run.append_event(
                f"DONE task={run.task_id} tools={len(run.tools_called)} "
                f"thought_chars={run.thought_chars} "
                f"response_chars={sum(len(p) for p in run.text_parts)}{usage_str}"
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
        run._close_stream_section()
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
            await run.asyncio_task
        except (asyncio.CancelledError, Exception):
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
        "Local OpenAI-compatible coding subagent backed by the Antigravity SDK with "
        "full workspace tools (read/search/edit/run_command) and optional clangd C/C++ support. "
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
    use_clangd: bool | None = None,
    compile_commands_dir: str | None = None,
    out: str | None = None,
    extra_workspaces: list[str] | None = None,
    read_only_workspaces: list[str] | None = None,
) -> dict[str, Any]:
    """Start a coding task asynchronously and return immediately with task_id.

    Poll progress and collect the final result with `qwen_poll(task_id)`.
    Live progress is streamed to `<workspace>/<log_file>` (default `qwen_live.log`).
    Pass `out='full'` to stream live thinking, response text, tool args, and outputs.
    """
    session = await _get_or_create_session(
        workspace=workspace,
        session_id=session_id,
        read_only=read_only,
        use_clangd=use_clangd,
        compile_commands_dir=compile_commands_dir,
        extra_workspaces=extra_workspaces,
        read_only_workspaces=read_only_workspaces,
    )
    out_mode = _normalize_out_mode(out) if out is not None else session.config.out
    task_id = uuid.uuid4().hex[:12]
    live_log = Path(session.workspace) / session.config.log_file
    run = _TaskRun(
        task_id=task_id,
        session=session,
        live_log=live_log,
        out_mode=out_mode,
    )
    _TASKS[task_id] = run
    run.asyncio_task = asyncio.create_task(_run_task(run, task))
    return run.snapshot()


@mcp.tool()
async def qwen_poll(task_id: str, wait_seconds: int = 25) -> dict[str, Any]:
    """Wait up to `wait_seconds` (max 60s) for a task and return its status/result."""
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
    """Cancel a running task cleanly."""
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
    use_clangd: bool | None = None,
    compile_commands_dir: str | None = None,
    out: str | None = None,
    extra_workspaces: list[str] | None = None,
    read_only_workspaces: list[str] | None = None,
) -> dict[str, Any]:
    """Run or continue a short (<2.5 min) coding task on the local coding subagent.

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
        out=out,
        extra_workspaces=extra_workspaces,
        read_only_workspaces=read_only_workspaces,
    )
    run = _TASKS[started["task_id"]]
    try:
        await asyncio.wait_for(run.done_event.wait(), timeout=140.0)
    except asyncio.TimeoutError:
        pass
    return run.snapshot()


@mcp.tool()
async def qwen_close_session(session_id: str) -> str:
    """Close a subagent session and free its resources."""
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
    """List currently active subagent sessions and any running tasks."""
    running_by_session = {
        r.session.session_id: r.task_id
        for r in _TASKS.values()
        if r.status == "running"
    }
    return [
        {
            "session_id": s.session_id,
            "workspace": s.workspace,
            "model": s.config.model,
            "out_mode": s.config.out,
            "read_only": s.read_only,
            "clangd_enabled": s.clangd_enabled,
            "running_task_id": running_by_session.get(s.session_id),
        }
        for s in _SESSIONS.values()
    ]


def main(argv: list[str] | None = None) -> None:
    global _CLI_ARGS, _STARTUP_CONFIG
    _CLI_ARGS = _parse_cli_args(sys.argv[1:] if argv is None else argv)
    _STARTUP_CONFIG = _build_session_config(Path.cwd().resolve())
    logger.info(
        "qwen-mcp starting (model=%s, base_url=%s, out=%s, configs=%s)",
        _STARTUP_CONFIG.model,
        _STARTUP_CONFIG.base_url,
        _STARTUP_CONFIG.out,
        _STARTUP_CONFIG.config_sources,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
