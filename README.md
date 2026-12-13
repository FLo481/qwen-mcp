# qwen-mcp

An MCP (Model Context Protocol) server that exposes a local OpenAI-compatible LLM (such as Qwen served via `llama-server`, `vLLM`, or `Ollama`) as an autonomous coding subagent powered by the Google Antigravity SDK.

## What It Does

`qwen-mcp` lets an MCP client (such as Antigravity, Claude Code, or other agentic hosts) delegate scoped coding tasks, codebase investigations, edits, and refactors to a local model running on your machine.

Key capabilities:

- **Full local coding agent**: Equips the local model with workspace tools (`list_dir`, `search_dir`, `find_file`, `view_file`, `create_file`, `edit_file`, and sandboxed `run_command`), or restricts it to read-only inspection via `read_only=true`.
- **Timeout-safe async execution**: Provides `qwen_start`, `qwen_poll`, and `qwen_cancel` for long-running tasks so MCP clients never hit tool timeouts, plus a synchronous convenience wrapper (`qwen_coder`) that waits up to 140 seconds before gracefully handing back a `task_id` for polling.
- **Persistent multi-turn sessions**: Reuse a `session_id` across follow-up prompts with automatic context compaction (`compaction_threshold`).
- **Live progress streaming**: Streams events (and optionally live thinking, text, and tool outputs in `full` mode) to `<workspace>/qwen_live.log`.
- **Workspace isolation & git worktree awareness**: Enforces workspace-only file policies, blocks unsandboxed command bypasses, automatically mounts shared `.git` directories for git worktrees, and mounts external child symlinks as read-only.
- **Optional C/C++ `clangd-mcp` integration**: Can attach a `clangd-mcp` server to the subagent when enabled and a `compile_commands.json` is available.

---

## Prerequisites

- **Python** `>= 3.10`
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- A local **OpenAI-compatible LLM server** (by default `qwen-mcp` connects to `http://127.0.0.1:8080/v1` with model name `qwen`)
- *(Optional)* `clangd-mcp` binary and `compile_commands.json` if you plan to enable `clangd` support

---

## Setup

### 1. Clone and install dependencies

```bash
git clone git@github.com:FLo481/qwen-mcp.git
cd qwen-mcp
uv sync
```

### 2. Start your local OpenAI-compatible server

Make sure your local model endpoint is running and reachable (e.g., `http://127.0.0.1:8080/v1`).

You can test it via

```bash
curl http://127.0.0.1:8080/v1/models
```

### 3. Register the MCP server in your client

`qwen-mcp` communicates over `stdio`. Add an entry to your MCP client's server configuration (adjust `/path/to/qwen-mcp` and flags/env vars as needed):

```json
{
  "mcpServers": {
    "qwen-coder": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/qwen-mcp",
        "run",
        "python",
        "server.py"
      ],
      "env": {
        "QWEN_BASE_URL": "http://127.0.0.1:8080/v1",
        "QWEN_MODEL": "<name>"
      }
    }
  }
}
```

You can also run it directly from the command line to verify startup:

```bash
uv --directory /path/to/qwen-mcp run python server.py --help
```

---

## Configuration

`qwen-mcp` merges configuration from multiple layers, in order from **lowest to highest precedence**:

1. **Built-in defaults**
2. **Global user config**: `~/.config/qwen-mcp/config.json` (if present)
3. **Startup config**: Path passed via `--config` / `QWEN_MCP_CONFIG`, or the first matching config file in the server's working directory
4. **Per-workspace project config**: Automatically discovered for each session's `workspace` (ancestors outermost → innermost, the workspace itself, and direct child subdirectories)
5. **Environment variables**
6. **Command-line flags**
7. **Per-call tool arguments** (`out`, `read_only`, `use_clangd`, `compile_commands_dir`, `extra_workspaces`, `read_only_workspaces`)

### Auto-discovered config filenames

When discovering startup or project configs, `qwen-mcp` checks for:

- `.agents/plugins/qwen/mcp_config.json`
- `.qwen-mcp.json`
- `qwen-mcp.json`

### Example JSON config

```json
{
  "base_url": "http://127.0.0.1:8080/v1",
  "model": "qwen",
  "compaction_threshold": 48000,
  "use_clangd": false,
  "clangd_bin": "~/.local/bin/clangd-mcp",
  "enable_sandbox": true,
  "out": "compact",
  "log_file": "qwen_live.log",
  "tool_result_max_chars": 1200,
  "command_timeout_seconds": 300.0,
  "auto_mount_git_worktrees": true,
  "auto_mount_symlinks_ro": true,
  "worktree_roots": [".worktrees", ".claude"],
  "extra_rw": [],
  "extra_ro": [],
  "compile_commands_dirs": [],
  "system_instructions": "Optional custom system instructions for the subagent."
}
```

Relative paths in `extra_rw`, `extra_ro`, and `compile_commands_dirs` are resolved relative to the project root of the config file that defines them.

### Environment Variables

| Variable | Description |
| --- | --- |
| `QWEN_MCP_CONFIG` | Path to a JSON startup config file |
| `QWEN_BASE_URL` | OpenAI-compatible API base URL |
| `QWEN_MODEL` | Model name sent to the API |
| `QWEN_COMPACTION_THRESHOLD` | Token threshold for automatic context compaction |
| `QWEN_USE_CLANGD` | Enable/disable `clangd-mcp` (`0`, `false`, `no`, or empty disables) |
| `CLANGD_MCP_BIN` | Path to the `clangd-mcp` binary |
| `QWEN_ENABLE_SANDBOX` | Set to `0` to disable OS sandboxing for `run_command` |
| `QWEN_LOG_MODE` | Live log verbosity: `compact` or `full` |

### Command-Line Flags

| Flag | Description |
| --- | --- |
| `--config <path>` (or `-config=...`) | Path to a JSON config file |
| `--out compact\|full` (or `-out=...`) | Live log verbosity (`compact` or `full`) |
| `--base-url <url>` | OpenAI-compatible API base URL |
| `--model <name>` | Model name |
| `--clangd` / `--no-clangd` | Enable or disable `clangd-mcp` integration (disabled by default) |
| `--clangd-bin <path>` | Path to `clangd-mcp` binary |
| `--compaction-threshold <int>` | Token threshold for context compaction |
| `--no-sandbox` | Disable OS command sandbox for `run_command` |

---

## Available MCP Tools

| Tool | Description |
| --- | --- |
| `qwen_start` | Starts a coding task asynchronously and returns immediately with `task_id`, `session_id`, and `live_log` path. Preferred for tasks taking longer than ~2 minutes. |
| `qwen_poll` | Waits up to `wait_seconds` (default `25`, max `60`) for a task and returns its current status, recent events, and final `response` once finished. |
| `qwen_cancel` | Cleanly cancels a running task. |
| `qwen_coder` | Synchronous convenience wrapper for shorter tasks (<2.5 min). Waits up to 140s; if still running, returns `status="running"` with `task_id` so you can continue via `qwen_poll`. |
| `qwen_list_sessions` | Lists currently active subagent sessions and any running task IDs. |
| `qwen_close_session` | Cancels any running task on the session, closes it, and frees resources. |

---

## Live Logging

Every task appends timestamped progress to `<workspace>/<log_file>` (default: `qwen_live.log`), which you can watch with:

```bash
tail -f /path/to/workspace/qwen_live.log
```

- **`compact`** *(default)*: Logs task start/completion, token usage, tool calls with brief argument previews, and tool result status (`ok` / `ERROR`).
- **`full`**: Streams live model thinking, response text, full tool arguments, and tool result bodies (truncated to `tool_result_max_chars`, or unlimited when `0`).
