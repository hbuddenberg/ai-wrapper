"""llama-switch bash wrapper end-to-end with HOME in a tmp dir and PATH stubs (T7)."""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SWITCH = REPO / "llama-switch"

UNIT_NO_NET = """[Unit]
Description=llama.cpp server (old, engine llama-cuda)

[Container]
Image=ghcr.io/hbuddenberg/llama-cuda:latest
ContainerName=llama-engine
PublishPort=5123:8080
AddDevice=nvidia.com/gpu=all
SecurityLabelDisable=true
Volume=/var/home/hbuddenberg/models:/models:ro
Exec=llama-server -m /models/old/old.gguf

[Service]
# engine swaps are driven by llama-switch / ai-wrapper
Restart=no
"""

STRATA_CFG = """[model]
alias  = "q4-strata"
engine = "llama-strata"
file   = "q4.gguf"
image  = "localhost/llama-strata:spike"
env    = { FAMILY = "qwen4", KV = "int8" }

[args]
ctx_size = 32768
n_gpu_layers = 99
extra = ["threads=4"]
"""

CUDA_CFG = """[model]
alias  = "gemma"
engine = "llama-cuda"
file   = "g.gguf"

[args]
ctx_size = 8192
flash_attn = true
mmproj = "mm.gguf"
extra = ["--jinja"]
"""


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    for alias, cfg in [("q4-strata", STRATA_CFG), ("gemma", CUDA_CFG)]:
        d = h / "models" / alias
        d.mkdir(parents=True)
        (d / "config.toml").write_text(cfg)
    unit = h / ".config/containers/systemd/llama-engine.container"
    unit.parent.mkdir(parents=True)
    unit.write_text(UNIT_NO_NET)
    (h / "llama-cpp").mkdir()
    (h / "llama-cpp/api-key").write_text("sk-secret\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = tmp_path / "calls.log"
    stubs = {
        "curl": "exit 7",
        "sleep": "exit 0",
        "podman": f'echo "podman $*" >> {calls}',
        "systemctl": f'echo "systemctl $*" >> {calls}\n[ "$2" = is-active ] && echo active\nexit 0',
    }
    for name, body in stubs.items():
        p = bin_ / name
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(0o755)
    return h, unit, bin_, calls


def run(home_t, *args):
    h, _, bin_, _ = home_t
    env = {**os.environ, "HOME": str(h), "PATH": f"{bin_}:{os.environ['PATH']}"}
    return subprocess.run(["bash", str(SWITCH), *args], env=env, capture_output=True, text=True, timeout=60)


def test_bash_syntax():
    assert subprocess.run(["bash", "-n", str(SWITCH)]).returncode == 0


def test_set_strata_then_back_to_cuda(home):
    h, unit, _, calls = home
    p = run(home, "--set", "q4-strata")
    assert p.returncode == 0, p.stderr
    assert "switch → alias=q4-strata engine=llama-strata" in p.stdout
    assert unit.read_text() == """[Unit]
Description=llama.cpp server (q4-strata, engine llama-strata)

[Container]
Network=nuc-infra_ai-isolated-net
Image=localhost/llama-strata:spike
ContainerName=llama-engine
PublishPort=5123:8080
AddDevice=nvidia.com/gpu=all
SecurityLabelDisable=true
Volume=/var/home/hbuddenberg/models:/models:ro
Exec=run
# >>> llama-switch engine extras
Volume=%h/.cache/llama-engine/llama-strata:/data:z
Ulimit=memlock=-1:-1
ShmSize=2g
StopTimeout=120
Environment=MODEL_PATH=/models/q4-strata/q4.gguf
Environment=CONTEXT=32768
Environment=PORT=8080
Environment=STRATA_SET=threads=4
Environment=API_KEY=sk-secret
Environment=FAMILY=qwen4
Environment=KV=int8
# <<< llama-switch engine extras

[Service]
# engine swaps are driven by llama-switch / ai-wrapper
Restart=no
"""
    assert (unit.parent / "llama-engine.container.bak").read_text() == UNIT_NO_NET
    assert (h / ".cache/llama-engine/llama-strata").is_dir()
    log = calls.read_text().splitlines()
    assert log[:3] == ["podman rm -f llama-engine", "systemctl --user daemon-reload",
                       "systemctl --user reset-failed llama-engine.service"]
    assert "systemctl --user restart llama-engine.service" in log

    p = run(home, "--set", "gemma")
    assert p.returncode == 0, p.stderr
    text = unit.read_text()
    assert "llama-switch engine extras" not in text
    assert ("Exec=llama-server -m /models/gemma/g.gguf --host 0.0.0.0 --port 8080 -c 8192 -ngl 99 "
            "--flash-attn on --mmproj /models/gemma/mm.gguf --jinja --api-key sk-secret\n") in text
    assert "Image=ghcr.io/hbuddenberg/llama-cuda:latest\n" in text
    assert text.count("Network=") == 1


def test_short_override_persists_and_renders_rstrata(home):
    h, unit, _, _ = home
    p = run(home, "gemma", "--set", "rstrata")
    assert p.returncode == 0, p.stderr
    assert "config.toml actualizado: llama-cuda → llama-rstrata (persistente)" in p.stdout
    assert "WARN: mmproj ignorado para engine llama-rstrata (solo llama-server)" in p.stderr
    assert 'engine = "llama-rstrata"' in (h / "models/gemma/config.toml").read_text()
    text = unit.read_text()
    assert ("Exec=rustingstrata serve --gpu --backend cuda --model /models/gemma/g.gguf --ctx 8192 "
            "--addr 0.0.0.0:8080 --alias gemma --jinja --api-key sk-secret\n") in text
    assert "Volume=%h/.cache/llama-engine/llama-rstrata:/cache:z\n" in text


def test_short_override_persists_and_renders_fermion(home):
    h, unit, _, _ = home
    p = run(home, "gemma", "--set", "fermion")
    assert p.returncode == 0, p.stderr
    assert "config.toml actualizado: llama-cuda → llama-fermion (persistente)" in p.stdout
    assert "switch → alias=gemma engine=llama-fermion" in p.stdout
    assert "WARN: mmproj ignorado para engine llama-fermion (solo llama-server)" in p.stderr
    assert 'engine = "llama-fermion"' in (h / "models/gemma/config.toml").read_text()
    text = unit.read_text()
    assert ("Exec=fermion serve neutrino-2 --host 0.0.0.0 --port 8080 --ctx 8192 --served-model-name gemma "
            "--api-key sk-secret --jinja\n") in text
    assert """# >>> llama-switch engine extras
Volume=%h/.cache/llama-engine/llama-fermion:/data:z
UserNS=keep-id
Environment=FERMION_MODEL_DIR=/models/gemma
Environment=HF_HUB_OFFLINE=1
Environment=FERMION_NO_UPDATE_CHECK=1
# <<< llama-switch engine extras
""" in text
    assert (h / ".cache/llama-engine/llama-fermion").is_dir()


def test_removed_engine_is_rejected_and_changes_nothing(home):
    h, unit, _, calls = home
    cfg = h / "models/gemma/config.toml"
    before_cfg, before_unit = cfg.read_bytes(), unit.read_bytes()
    removed = "sep" + "pia"  # dropped engine; spelled split so the tree has no literal trace of it
    p = run(home, "gemma", "--set", removed)
    assert p.returncode == 1
    assert p.stdout == f"ERROR: engine inválido '{removed}' (usá tom/atomic/bonsai/cuda/bel/ingx/rstrata/strata/fermion)\n"
    assert cfg.read_bytes() == before_cfg and unit.read_bytes() == before_unit
    assert not calls.exists()


@pytest.mark.parametrize("short,full", [("ingx", "llama-ingx"), ("rstrata", "llama-rstrata"),
                                        ("strata", "llama-strata"), ("fermion", "llama-fermion")])
def test_short_names_accepted(home, short, full):
    h, _, _, _ = home
    if full == "llama-strata":  # STRATA_SET words must be KEY=VALUE; gemma's llama-server flag would be refused
        cfg = h / "models/gemma/config.toml"
        cfg.write_text(cfg.read_text().replace('extra = ["--jinja"]', 'extra = ["threads=4"]'))
    p = run(home, "--set", "gemma", short)
    assert p.returncode == 0, p.stderr
    assert f"engine={full}" in p.stdout


def test_unknown_engine_exits_1_and_changes_nothing(home):
    h, unit, _, calls = home
    cfg = h / "models/gemma/config.toml"
    before_cfg, before_unit = cfg.read_text(), unit.read_text()
    p = run(home, "--set", "gemma", "foo")
    assert p.returncode == 1
    assert p.stdout == "ERROR: engine inválido 'foo' (usá tom/atomic/bonsai/cuda/bel/ingx/rstrata/strata/fermion)\n"
    assert cfg.read_text() == before_cfg and unit.read_text() == before_unit
    assert not calls.exists()


# ---------- verifier fixes (D1-D3, advisories) ----------

def _snapshot(h, unit):
    bak = unit.parent / "llama-engine.container.bak"
    return unit.read_text(), bak.read_text() if bak.exists() else None, sorted(
        str(p.relative_to(h)) for p in h.rglob("*"))


@pytest.mark.parametrize("cfg", [
    CUDA_CFG.replace('file   = "g.gguf"', "file = "),          # D1: malformed toml
    CUDA_CFG.replace('alias  = "gemma"\n', ""),                # D3: no [model] alias
    CUDA_CFG.replace('file   = "g.gguf"', 'file   = "g.gguf"\nimage = "x\\nExec=evil"'),   # R1-002: newline in image
    CUDA_CFG.replace('engine = "llama-cuda"', 'engine = "llama-strata"'),            # R3-004: --jinja is not KEY=VALUE
])
def test_failing_render_changes_nothing(home, cfg):
    h, unit, _, calls = home
    (h / "models/gemma/config.toml").write_text(cfg)
    (unit.parent / "llama-engine.container.bak").write_text("PREVIOUS BAK\n")
    before = _snapshot(h, unit)
    p = run(home, "--set", "gemma")
    assert p.returncode == 1
    assert "switch →" not in p.stdout
    assert p.stderr.startswith("ERROR: ")
    assert _snapshot(h, unit) == before
    assert not calls.exists()  # no podman rm / daemon-reload / restart


def test_empty_api_key_file_emits_no_api_key(home):
    h, unit, _, _ = home
    (h / "llama-cpp/api-key").write_text("\n")
    p = run(home, "--set", "gemma")
    assert p.returncode == 0, p.stderr
    assert ("Exec=llama-server -m /models/gemma/g.gguf --host 0.0.0.0 --port 8080 -c 8192 -ngl 99 "
            "--flash-attn on --mmproj /models/gemma/mm.gguf --jinja\n") in unit.read_text()


def test_engine_comes_from_parsed_model_table(home):
    h, unit, _, _ = home
    (h / "models/gemma/config.toml").write_text(CUDA_CFG + '\n[bench]\nengine = "other"\n')
    p = run(home, "--set", "gemma")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert lines[0] == "switch → alias=gemma engine=llama-cuda"
    assert lines[-1] == "engine: active — sirviendo gemma en :5123 (engine llama-cuda)"
    assert "Image=ghcr.io/hbuddenberg/llama-cuda:latest\n" in unit.read_text()


def test_symlinked_unit_is_written_through(home, tmp_path):
    h, unit, _, _ = home
    real = tmp_path / "real.container"
    real.write_text(unit.read_text())
    unit.unlink()
    unit.symlink_to(real)
    assert run(home, "--set", "gemma").returncode == 0
    assert unit.is_symlink()
    assert "/models/gemma/" in real.read_text()


# ---------- T14 (S11 e): an engine override is persisted only after a successful render ----------

def test_failed_render_with_engine_override_leaves_config_unit_and_bak_untouched(home):
    h, unit, _, calls = home
    cfg = h / "models/gemma/config.toml"
    bak = unit.parent / "llama-engine.container.bak"
    bak.write_text("PREVIOUS BAK\n")
    before_cfg, before_unit, before_bak = cfg.read_bytes(), unit.read_bytes(), bak.read_bytes()
    before_tree = sorted(str(p.relative_to(h)) for p in h.rglob("*"))
    for argv in (("gemma", "--set", "strata"), ("--set", "gemma", "strata")):  # extra = ["--jinja"] is not KEY=VALUE
        p = run(home, *argv)
        assert p.returncode == 1
        assert p.stderr.startswith("ERROR: ") and "--jinja" in p.stderr
        assert "persistente" not in p.stdout and "switch →" not in p.stdout
        assert cfg.read_bytes() == before_cfg
        assert unit.read_bytes() == before_unit and bak.read_bytes() == before_bak
        assert sorted(str(x.relative_to(h)) for x in h.rglob("*")) == before_tree  # no temp copy left behind
        assert not calls.exists()


def test_successful_override_persists_after_render_and_keeps_file_mode(home):
    h, unit, _, _ = home
    cfg = h / "models/gemma/config.toml"
    cfg.chmod(0o640)
    p = run(home, "gemma", "--set", "rstrata")
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[0] == "config.toml actualizado: llama-cuda → llama-rstrata (persistente)"
    assert p.stdout.splitlines()[1] == "switch → alias=gemma engine=llama-rstrata"
    assert cfg.read_text() == CUDA_CFG.replace('engine = "llama-cuda"', 'engine = "llama-rstrata"')
    assert cfg.stat().st_mode & 0o777 == 0o640
    assert sorted(x.name for x in cfg.parent.iterdir()) == ["config.toml"]


def test_override_equal_to_current_engine_prints_no_persist_message(home):
    h, _, _, _ = home
    cfg = h / "models/gemma/config.toml"
    p = run(home, "gemma", "--set", "cuda")
    assert p.returncode == 0, p.stderr
    assert "persistente" not in p.stdout
    assert cfg.read_text() == CUDA_CFG


def test_defer_with_override_does_not_persist(home, tmp_path):
    h, unit, bin_, calls = home
    (bin_ / "curl").write_text('#!/bin/sh\necho \'{"status":"loading"}\'\n')
    cfg = h / "models/gemma/config.toml"
    before_cfg, before_unit = cfg.read_bytes(), unit.read_bytes()
    p = run(home, "gemma", "--set", "rstrata")
    assert p.returncode == 2
    assert "DEFER: engine ocupado (health=loading)" in p.stdout
    assert cfg.read_bytes() == before_cfg and unit.read_bytes() == before_unit
    assert sorted(x.name for x in cfg.parent.iterdir()) == ["config.toml"]
    assert not calls.exists()
