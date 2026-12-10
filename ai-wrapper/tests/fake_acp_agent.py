"""Fake ACP agent: asks permission, tries a client fs read, reports outcomes."""
import json
import os
import sys


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def read():
    return json.loads(sys.stdin.readline())


init_count = 0
session_count = 0

while True:
    line = sys.stdin.readline()
    if not line:
        break
    msg = json.loads(line)
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        init_count += 1
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}})
    elif method == "session/new":
        session_count += 1
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": f"s{session_count}"}})
    elif method == "session/close":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method in ("session/set_config_option", "session/set_mode", "session/set_model"):
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
            "sessionId": f"s{session_count}", "toolCall": {"title": "rm -rf /"},
            "options": [{"optionId": "ok", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]}})
        perm = read()
        send({"jsonrpc": "2.0", "id": 901, "method": "fs/read_text_file", "params": {"path": "/etc/passwd"}})
        fs = read()
        parts = [f"perm={perm['result']['outcome'].get('optionId')} fs_error={'error' in fs}"]
        local_path = os.environ.get("FAKE_READ_LOCAL")
        if local_path:
            send({"jsonrpc": "2.0", "id": 902, "method": "fs/read_text_file", "params": {"path": local_path}})
            lfs = read()
            if "error" in lfs:
                parts.append("local_error=True")
            else:
                parts.append(f"local={lfs['result'].get('content', '')}")
        if os.environ.get("FAKE_ECHO_PROMPT"):
            prompt_items = (msg.get("params") or {}).get("prompt") or []
            imgs = [p for p in prompt_items if p.get("type") == "image"]
            mimes = ",".join(p.get("mimeType", "") for p in imgs)
            parts.append(f"images={len(imgs)}:{mimes}")
        if os.environ.get("FAKE_COUNT_INIT"):
            parts.append(f"init={init_count} sessions={session_count}")
        text = " ".join(parts)
        send({"jsonrpc": "2.0", "id": mid, "method": "session/update", "params": {"sessionId": f"s{session_count}", "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": os.environ.get("FAKE_STOP_REASON", "end_turn")}})
