"""engine-spike/install-aliases.sh: only spike folders are created/removed (D4)."""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "engine-spike" / "install-aliases.sh"
ALIASES = sorted(p.name for p in (REPO / "engine-spike/aliases").iterdir() if (p / "config.toml").is_file())
SRC = "qwen4-35b-a3b-gsq-iq3xxs"
F1 = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = "qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"


def run(models, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env={**os.environ, "MODELS": str(models)},
                          capture_output=True, text=True, timeout=60)


@pytest.fixture
def models(tmp_path):
    m = tmp_path / "models"
    (m / SRC).mkdir(parents=True)
    (m / SRC / F1).write_text("shard1")
    (m / PLE).parent.mkdir(parents=True)
    (m / PLE).write_text("ple")
    return m


def tree(m):
    return sorted(str(p.relative_to(m)) for p in m.rglob("*"))


def test_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_install_and_remove_spare_non_spike_folder(models):
    keep = models / ALIASES[0]
    keep.mkdir()
    (keep / "config.toml").write_text("mine\n")
    p = run(models)
    assert p.returncode == 0, p.stderr
    assert f"skip {keep} (not a spike folder)" in p.stdout
    assert (keep / "config.toml").read_text() == "mine\n" and not (keep / ".engine-spike").exists()
    for a in ALIASES[1:]:
        d = models / a
        assert (d / ".engine-spike").is_file()
        link = d / F1
        assert os.readlink(link) == f"../{SRC}/{F1}"
        assert link.read_text() == "shard1"
        assert (d / "config.toml").read_bytes() == (REPO / "engine-spike/aliases" / a / "config.toml").read_bytes()

    p = run(models, "--remove")
    assert p.returncode == 0, p.stderr
    assert f"skip {keep} (not a spike folder)" in p.stdout
    assert (keep / "config.toml").read_text() == "mine\n"
    for a in ALIASES[1:]:
        assert not (models / a).exists()
    assert (models / SRC / F1).read_text() == "shard1" and (models / PLE).read_text() == "ple"


def test_remove_absent_folders_is_quiet_noop(models):
    before = tree(models)
    p = run(models, "--remove")
    assert p.returncode == 0, p.stderr
    assert tree(models) == before


@pytest.mark.parametrize("missing", [f"{SRC}/{F1}", PLE])
def test_install_fails_before_creating_anything_when_source_missing(models, missing):
    (models / missing).unlink()
    before = tree(models)
    p = run(models)
    assert p.returncode == 1
    assert p.stderr == f"ERROR: falta {models / missing}\n"
    assert tree(models) == before
