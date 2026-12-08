"""Fake ACP agent: asks permission, tries a client fs read, reports outcomes."""
import json
import os
import sys


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def read():
    return json.loads(sys.stdin.readline())


while True:
    line = sys.stdin.readline()
    if not line:
        break
    msg = json.loads(line)
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s1"}})
    elif method in ("session/set_config_option", "session/set_mode", "session/set_model"):
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
            "sessionId": "s1", "toolCall": {"title": "rm -rf /"},
            "options": [{"optionId": "ok", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]}})
        perm = read()
        send({"jsonrpc": "2.0", "id": 901, "method": "fs/read_text_file", "params": {"path": "/etc/passwd"}})
        fs = read()
        text = f"perm={perm['result']['outcome'].get('optionId')} fs_error={'error' in fs}"
        send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": os.environ.get("FAKE_STOP_REASON", "end_turn")}})
