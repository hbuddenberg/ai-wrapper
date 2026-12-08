import os
import time

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import acp_proxy  # noqa: E402
import main  # noqa: E402
from main import _build_cli_prompt, _utf8_len  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object"}}}]


def build(messages, tools=None, max_bytes=None):
    return _build_cli_prompt(messages, tools=tools, max_bytes=max_bytes)


def convo(n, size=2000):
    msgs = [{"role": "system", "content": "SYSTEM-RULES"}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"U{i:03d} " + "x" * size})
        msgs.append({"role": "assistant", "content": f"A{i:03d} " + "y" * size})
    msgs.append({"role": "user", "content": "PREGUNTA-FINAL"})
    return msgs


def test_no_budget_keeps_everything_and_no_files():
    p, _, files = build(convo(10))
    assert "U000" in p and "PREGUNTA-FINAL" in p and files == {}


def test_overflow_moves_oldest_turns_to_a_file_instead_of_dropping_them():
    p, _, files = build(convo(60), max_bytes=30_000)
    assert _utf8_len(p) <= 30_000
    assert "SYSTEM-RULES" in p and "U059" in p and "PREGUNTA-FINAL" in p
    assert p.rstrip().endswith("[Assistant]:")
    assert "U000" not in p and "./conversation_history.md" in p
    saved = files["conversation_history.md"]
    assert "U000" in saved and "A001" in saved and saved.index("U000") < saved.index("U010")
    assert "PREGUNTA-FINAL" not in saved  # the latest turn stays in the prompt


def test_tools_section_appears_once():
    p, _, _ = build(convo(2), tools=TOOLS, max_bytes=50_000)
    assert p.count("[Available Tools]") == 1


def test_oversized_latest_message_is_shortened_and_saved_in_full():
    big = "INICIO " + "z" * 200_000 + " FIN-DEL-MENSAJE"
    p, _, files = build([{"role": "user", "content": "viejo"}, {"role": "user", "content": big}], max_bytes=40_000)
    assert _utf8_len(p) <= 40_000
    assert "INICIO" in p and "FIN-DEL-MENSAJE" in p and "latest_message_full.md" in p
    assert big in files["latest_message_full.md"]


def test_huge_system_prompt_is_shortened_and_saved_in_full():
    system = "S" * 150_000
    p, _, files = build([{"role": "system", "content": system}] + convo(3)[1:], max_bytes=100_000)
    assert _utf8_len(p) <= 100_000
    assert "system_instructions_full.md" in p and "PREGUNTA-FINAL" in p and "U002" in p
    assert files["system_instructions_full.md"] == system


def test_multibyte_text_respects_byte_budget():
    msgs = [{"role": "user", "content": "ñandú áéíóú " * 5000} for _ in range(8)] + [{"role": "user", "content": "FIN"}]
    p, _, files = build(msgs, max_bytes=20_000)
    assert _utf8_len(p) <= 20_000 and "FIN" in p and "conversation_history.md" in files


def test_spill_is_capped():
    msgs = [{"role": "user", "content": "q" * 3_000_000} for _ in range(4)] + [{"role": "user", "content": "FIN"}]
    _, _, files = build(msgs, max_bytes=30_000)
    assert _utf8_len(files["conversation_history.md"]) <= main.SPILL_MAX_BYTES + 200


def test_write_context_files_private_and_rejects_paths(tmp_path):
    acp_proxy.write_context_files(str(tmp_path), {"conversation_history.md": "hola"})
    f = tmp_path / "conversation_history.md"
    assert f.read_text() == "hola" and (f.stat().st_mode & 0o777) == 0o600
    for bad in ("../x.md", "/etc/x", ".hidden", "a/b.md"):
        try:
            acp_proxy.write_context_files(str(tmp_path), {bad: "x"})
        except acp_proxy.AcpError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_sweep_removes_only_old_acp_workdirs(tmp_path):
    old, fresh, other = (tmp_path / "acp-proxy-old"), (tmp_path / "acp-proxy-new"), (tmp_path / "keep-me")
    for d in (old, fresh, other):
        d.mkdir()
    past = time.time() - 7200
    os.utime(old, (past, past))
    os.utime(other, (past, past))
    assert acp_proxy.sweep_stale_workdirs(max_age_s=1800, root=str(tmp_path)) == 1
    assert not old.exists() and fresh.exists() and other.exists()
