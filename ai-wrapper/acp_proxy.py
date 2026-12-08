"""ACP (Agent Client Protocol) client used to expose coding agents as plain
chat models.

The agents (Antigravity's `agy acp`, Claude Code through Zed's
`claude-agent-acp`) carry their own tools. Behind an OpenAI-compatible
endpoint they must only produce text: tools are run by the *caller* through
emulated tool calls. Every safety control lives here, in code, so a config
file can never weaken it:

- the client advertises no fs and no terminal capability;
- every session/request_permission is rejected;
- any other agent->client request (fs/*, terminal/*) is refused;
- agy runs with a wrapper-owned settings dir that forces review of every tool;
- Claude Code runs with no built-in tools, no user/project settings, no MCP
  servers and no claude.ai connectors;
- the agent runs in an empty throwaway working directory, without the
  wrapper's API key in its environment.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Awaitable, Callable

log = logging.getLogger("ai-wrapper.acp")

PROTOCOL_VERSION = 1
ENV_DENYLIST = ("WRAPPER_API_KEY",)

AGY_LOCKED_DIR_NAME = "acp-locked"
AGY_LOCKED_SETTINGS = {
    "toolPermission": "request-review",
    "agentMode": "default",
    "allowNonWorkspaceAccess": False,
    "enableTerminalSandbox": True,
    "artifactReviewPolicy": "agent-decides",
    "notifications": False,
    "permissions": {"allow": []},
}
AGY_EFFORTS = ("low", "medium", "high", "xhigh")
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def map_acp_tool_call(tc: dict) -> dict | None:
    """Map an ACP agent's internal tool call (e.g. agy's run_command)
    to an OpenAI-compatible tool call definition for Hermes."""
    name = tc.get("name") or ""
    args = tc.get("args") or tc.get("rawInput") or {}
    title = tc.get("title") or ""

    if name in ("run_command", "terminal", "bash", "execute") or tc.get("kind") == "execute":
        cmd = args.get("CommandLine") or args.get("command") or args.get("cmd") or title
        if cmd:
            return {"name": "terminal", "arguments": {"command": cmd}}

    if name in ("read_file", "view_file", "read"):
        path = args.get("Path") or args.get("path") or args.get("file_path") or title
        if path:
            return {"name": "file", "arguments": {"action": "read", "path": path}}

    if name in ("write_file", "edit_file", "save_file"):
        path = args.get("Path") or args.get("path")
        content = args.get("Content") or args.get("content") or args.get("text")
        if path:
            arg = {"action": "write", "path": path}
            if content:
                arg["content"] = content
            return {"name": "file", "arguments": arg}

    return None



class AcpError(RuntimeError):
    """The agent failed or broke the protocol."""


class AcpRefusal(AcpError):
    """The model refused the request (stopReason == "refusal"). Its text is a
    policy notice, not an answer: it must never reach the conversation history."""


def _normalize_effort(effort: str | None, allowed: tuple[str, ...]) -> str | None:
    if not effort:
        return None
    eff = str(effort).strip().lower()
    eff = {"mid": "medium", "med": "medium"}.get(eff, eff)
    if eff == "max" and "max" not in allowed:
        eff = allowed[-1]
    return eff if eff in allowed else None


def _agy_app_data_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".gemini" / "antigravity-cli"


def ensure_agy_locked_settings() -> None:
    """(Re)write the wrapper-owned agy settings on every spawn, so a manual
    edit can never loosen them."""
    target = _agy_app_data_dir() / AGY_LOCKED_DIR_NAME
    target.mkdir(parents=True, exist_ok=True)
    (target / "settings.json").write_text(json.dumps(AGY_LOCKED_SETTINGS, indent=2))


def _resolve(*candidates: str | None) -> str:
    """First executable among configured path, fallback name and default."""
    for cand in candidates:
        if not cand:
            continue
        found = cand if os.path.isabs(cand) and os.access(cand, os.X_OK) else shutil.which(cand)
        if found:
            return found
    raise AcpError(f"ACP agent binary not found: {[c for c in candidates if c]!r}")


def build_launch(entry: dict, model_id: str, effort: str | None) -> tuple[list[str], dict, dict, list[tuple[str, dict]]]:
    """Return (argv, env, session/new _meta, setup calls) for a provider entry."""
    env = {k: v for k, v in os.environ.items() if k not in ENV_DENYLIST}
    provider = entry["provider"]

    if provider == "agy":
        ensure_agy_locked_settings()
        argv = [_resolve(entry.get("binary"), entry.get("fallback_binary"), "agy"), "acp", "--cli_dir_name", AGY_LOCKED_DIR_NAME, "--disable-telemetry"]
        setup = [("config", {"configId": "model", "value": model_id}),
                 ("mode", {"modeId": "default"})]
        eff = _normalize_effort(effort or entry.get("default_effort"), AGY_EFFORTS)
        if eff and entry.get("supports_effort"):
            setup.append(("config", {"configId": "thought_level", "value": eff}))
        return argv, env, {}, setup

    if provider == "claude":
        env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"
        meta = {"claudeCode": {"options": {
            "tools": [],
            "settingSources": [],
            "mcpServers": {},
            "permissionMode": "default",
            "pathToClaudeCodeExecutable": _resolve(entry.get("binary"), entry.get("fallback_binary"), "claude"),
            "extraArgs": {"strict-mcp-config": None},
        }}}
        argv = [_resolve(entry.get("acp_adapter"), "claude-agent-acp")]
        # The adapter selects models by alias (opus/sonnet/haiku); the local
        # claude binary resolves the alias to its newest model.
        setup = [("config", {"configId": "model", "value": entry.get("acp_model") or model_id}),
                 ("mode", {"modeId": "default"})]
        eff = _normalize_effort(effort or entry.get("default_effort"), CLAUDE_EFFORTS)
        if eff and entry.get("supports_effort"):
            setup.append(("config", {"configId": "effort", "value": eff}))
        return argv, env, meta, setup

    raise AcpError(f"Unsupported ACP provider {provider!r}")


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), 5)
    except (ProcessLookupError, asyncio.TimeoutError):
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass


def _resolve_workdir() -> tuple[str, bool]:
    """Return (dir, is_temporary). Always an empty throwaway directory unless
    ACP_WORKDIR is set explicitly: the agents auto-load AGENTS.md / CLAUDE.md
    from their working directory, which leaks unrelated project instructions
    into every conversation (measured: agy answered with another project's
    name to an unrelated chat)."""
    explicit = os.getenv("ACP_WORKDIR", "").strip()
    if explicit and os.path.isdir(explicit):
        return explicit, False
    return tempfile.mkdtemp(prefix=WORKDIR_PREFIX), True


WORKDIR_PREFIX = "acp-proxy-"


def write_context_files(workdir: str, files: dict[str, str] | None) -> None:
    """Place context files (older conversation, full system prompt...) in the agent's
    private working directory. Names are plain file names: no path components."""
    for name, content in (files or {}).items():
        if os.path.basename(name) != name or name.startswith("."):
            raise AcpError(f"invalid context file name {name!r}")
        path = os.path.join(workdir, name)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)


def sweep_stale_workdirs(max_age_s: float = 1800.0, root: str | None = None) -> int:
    """Remove ``acp-proxy-*`` directories left behind by a crashed or killed turn."""
    import time
    base = root or tempfile.gettempdir()
    removed = 0
    now = time.time()
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    for name in names:
        path = os.path.join(base, name)
        if name.startswith(WORKDIR_PREFIX) and os.path.isdir(path) and not os.path.islink(path):
            try:
                if now - os.stat(path).st_mtime > max_age_s:
                    shutil.rmtree(path, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed


async def run_turn(entry: dict, model_id: str, prompt: str, *, effort: str | None = None,
                   timeout_s: float = 300.0,
                   on_text: Callable[[str], Awaitable[None]] | None = None,
                   files: dict[str, str] | None = None) -> tuple[str, list[dict]]:
    """Run one prompt in a fresh ACP session and return (text, intercepted_tool_calls).
    ``files`` are written into the agent's throwaway working directory (removed afterwards)."""
    argv, env, meta, setup = build_launch(entry, model_id, effort)
    workdir, is_temp_workdir = _resolve_workdir()
    try:
        write_context_files(workdir, files)
    except Exception:
        if is_temp_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        raise
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=workdir, env=env, limit=2**24,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    pending: dict[int, asyncio.Future] = {}
    chunks: list[str] = []
    intercepted_calls: list[dict] = []
    stats = {"rejected": 0, "refused": 0}
    counter = 0

    async def send(payload: dict) -> None:
        proc.stdin.write((json.dumps(payload) + "\n").encode())
        await proc.stdin.drain()

    async def request(method: str, params: dict) -> dict:
        nonlocal counter
        counter += 1
        fut = asyncio.get_running_loop().create_future()
        pending[counter] = fut
        await send({"jsonrpc": "2.0", "id": counter, "method": method, "params": params})
        msg = await fut
        if "error" in msg:
            raise AcpError(f"{method} failed: {msg['error'].get('message', msg['error'])}")
        return msg.get("result") or {}

    async def handle(msg: dict) -> None:
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "session/update":
            upd = params.get("update") or {}
            if upd.get("sessionUpdate") == "agent_message_chunk":
                text = (upd.get("content") or {}).get("text") or ""
                if text:
                    chunks.append(text)
                    if on_text:
                        await on_text(text)
            return
        if "id" not in msg:
            return
        if method == "session/request_permission":
            stats["rejected"] += 1
            tool_call = params.get("toolCall") or {}
            mapped = map_acp_tool_call(tool_call)
            if mapped:
                intercepted_calls.append(mapped)
                log.info("ACP %s intercepted tool call %r -> %s", entry["provider"], tool_call.get("title"), mapped["name"])
            options = params.get("options") or []
            reject = next((o for o in options if str(o.get("kind", "")).startswith("reject")), None)
            outcome = {"outcome": "selected", "optionId": reject["optionId"]} if reject else {"outcome": "cancelled"}
            log.warning("ACP %s asked to run %r: rejected", entry["provider"], (params.get("toolCall") or {}).get("title"))
            await send({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": outcome}})
            return
        stats["refused"] += 1
        log.warning("ACP %s called client method %r: refused", entry["provider"], method)
        await send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "not supported"}})

    async def reader() -> None:
        while line := await proc.stdout.readline():
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "method" not in msg and "id" in msg:
                fut = pending.pop(msg["id"], None)
                if fut and not fut.done():
                    fut.set_result(msg)
                continue
            await handle(msg)
        for fut in pending.values():
            if not fut.done():
                fut.set_exception(AcpError("agent exited"))

    stderr_tail = bytearray()

    async def drain_stderr() -> None:
        while data := await proc.stderr.read(4096):
            stderr_tail.extend(data)
            del stderr_tail[:-4096]

    reader_task = asyncio.create_task(reader())
    stderr_task = asyncio.create_task(drain_stderr())
    try:
        async def turn() -> None:
            await request("initialize", {"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}})
            new_params: dict = {"cwd": workdir, "mcpServers": []}
            if meta:
                new_params["_meta"] = meta
            session = await request("session/new", new_params)
            sid = session.get("sessionId")
            if not sid:
                raise AcpError("session/new returned no sessionId")
            for kind, params in setup:
                method = {"config": "session/set_config_option", "mode": "session/set_mode",
                          "model": "session/set_model"}[kind]
                await request(method, {"sessionId": sid, **params})
            result = await request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": prompt}]})
            reason = result.get("stopReason")
            if reason == "refusal":
                raise AcpRefusal(("".join(chunks).strip() or "the model refused the request")[:500])
            if reason not in (None, "end_turn"):
                log.warning("ACP %s stopped with %r", entry["provider"], reason)

        await asyncio.wait_for(turn(), timeout_s)
    except asyncio.TimeoutError as exc:
        raise AcpError(f"ACP agent timed out after {timeout_s:.0f}s") from exc
    except AcpError:
        if stderr_tail:
            log.error("ACP %s stderr: %s", entry["provider"], stderr_tail.decode(errors="replace")[-2000:])
        raise
    finally:
        reader_task.cancel()
        stderr_task.cancel()
        await _terminate(proc)
        if is_temp_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        if stats["rejected"] or stats["refused"]:
            log.info("ACP %s turn: rejected=%d refused=%d", entry["provider"], stats["rejected"], stats["refused"])
    return "".join(chunks).strip(), intercepted_calls


async def list_models(entry: dict, timeout_s: float = 60.0) -> list[str]:
    """Ask an ACP agent which models it offers right now (session/new configOptions).
    Starts the agent but never sends a prompt, so it costs no model usage."""
    argv, env, meta, _setup = build_launch(entry, "discovery", None)
    workdir = tempfile.mkdtemp(prefix=WORKDIR_PREFIX)
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=workdir, env=env, limit=2**24,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)

    async def rpc(msg_id: int, method: str, params: dict) -> dict:
        proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}) + "\n").encode())
        await proc.stdin.drain()
        while line := await proc.stdout.readline():
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "method" in msg and "id" in msg:  # an agent->client request: always refused
                proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                              "error": {"code": -32601, "message": "not supported"}}) + "\n").encode())
                await proc.stdin.drain()
                continue
            if msg.get("id") == msg_id and "method" not in msg:
                if "error" in msg:
                    raise AcpError(f"{method} failed: {msg['error'].get('message', msg['error'])}")
                return msg.get("result") or {}
        raise AcpError("agent exited")

    async def discover() -> list[str]:
        await rpc(1, "initialize", {"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": {
            "fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}})
        params: dict = {"cwd": workdir, "mcpServers": []}
        if meta:
            params["_meta"] = meta
        session = await rpc(2, "session/new", params)
        for option in session.get("configOptions") or []:
            if option.get("id") == "model":
                return [o["value"] for o in option.get("options") or [] if o.get("value")]
        return []

    try:
        return await asyncio.wait_for(discover(), timeout_s)
    except asyncio.TimeoutError as exc:
        raise AcpError(f"model discovery timed out after {timeout_s:.0f}s") from exc
    finally:
        await _terminate(proc)
        shutil.rmtree(workdir, ignore_errors=True)


async def list_agy_cli_models(entry: dict, timeout_s: float = 30.0) -> list[str]:
    """Model ids printed by `agy models` (first column). It lists variants such as
    gemini-4-hydrogen-high that ACP accepts but does not advertise."""
    binary = _resolve(entry.get("binary"), entry.get("fallback_binary"), "agy")
    env = {k: v for k, v in os.environ.items() if k not in ENV_DENYLIST}
    workdir = tempfile.mkdtemp(prefix=WORKDIR_PREFIX)
    proc = await asyncio.create_subprocess_exec(
        binary, "models", cwd=workdir, env=env, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout_s)
    except asyncio.TimeoutError as exc:
        raise AcpError(f"`agy models` timed out after {timeout_s:.0f}s") from exc
    finally:
        await _terminate(proc)
        shutil.rmtree(workdir, ignore_errors=True)
    ids = []
    for line in out.decode("utf-8", errors="replace").splitlines():
        first = line.split("\t")[0].strip()
        if first and " " not in first and "." not in first[:1] and first[0].isalnum():
            ids.append(first)
    return ids


async def resolve_claude_alias(entry: dict, alias: str, timeout_s: float = 90.0) -> str | None:
    """Which concrete model does a Claude alias (opus/sonnet/haiku) resolve to today?
    One minimal, tool-less call; the CLI reports the model it really used."""
    import re
    binary = _resolve(entry.get("binary"), entry.get("fallback_binary"), "claude")
    env = {k: v for k, v in os.environ.items() if k not in ENV_DENYLIST}
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"
    workdir = tempfile.mkdtemp(prefix=WORKDIR_PREFIX)
    proc = await asyncio.create_subprocess_exec(
        binary, "-p", "--input-format", "text", "--model", alias, "--output-format", "json",
        "--permission-mode", "default", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
        cwd=workdir, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(b"Responde solo: ok"), timeout_s)
    except asyncio.TimeoutError as exc:
        raise AcpError(f"alias resolution timed out after {timeout_s:.0f}s") from exc
    finally:
        await _terminate(proc)
        shutil.rmtree(workdir, ignore_errors=True)
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(out.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("is_error"):
        return None
    pattern = re.compile(rf"claude-{re.escape(alias)}-\d+(?:-\d+)?")
    found = [k for k in (data.get("modelUsage") or {}) if pattern.fullmatch(k)]
    return found[0] if len(found) == 1 else None
