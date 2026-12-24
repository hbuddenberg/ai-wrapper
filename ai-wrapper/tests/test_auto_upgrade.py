import json
import os
import stat
import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "auto-upgrade.sh"
WRAPPER_IMG = "ghcr.io/hbuddenberg/llama-cpp/ai-wrapper:latest"
ALL_IMAGES = [
    WRAPPER_IMG,
    "ghcr.io/hbuddenberg/llama-cuda:latest",
    "ghcr.io/hbuddenberg/llama-atomic:latest",
    "ghcr.io/hbuddenberg/llama-tom:latest",
    "ghcr.io/hbuddenberg/llama-bonsai:latest",
    "ghcr.io/hbuddenberg/llama-betelgeuse:latest",
    "ghcr.io/hbuddenberg/llama-moe:latest",
]


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _setup_harness(tmp_path: Path, initial_state: dict) -> tuple[Path, dict[str, str]]:
    home = tmp_path / "home"
    (home / "llama-cpp" / "nuc-infra").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps(initial_state), encoding="utf-8")

    py = sys.executable

    _write_executable(
        bin_dir / "podman",
        f"""#!{py}
import json, os, sys

state_path = os.environ["FAKE_PODMAN_STATE"]
with open(state_path, "r", encoding="utf-8") as fh:
    state = json.load(fh)

args = sys.argv[1:]
if args[:2] == ["images", "-q"] and len(args) == 3:
    img_id = state["local_images"].get(args[2], "")
    if img_id:
        print(img_id[:12])
    sys.exit(0)

if args[:4] == ["image", "inspect", "--format", "{{{{.Id}}}}"] and len(args) == 5:
    img = args[4]
    img_id = state["local_images"].get(img)
    if not img_id:
        sys.exit(1)
    print(img_id)
    sys.exit(0)

if args[:4] == ["container", "inspect", "--format", "{{{{.Image}}}}"] and len(args) == 5:
    name = args[4]
    img_id = state["containers"].get(name)
    if not img_id:
        sys.exit(1)
    print(img_id)
    sys.exit(0)

if args[:2] == ["pull", "-q"] and len(args) == 3:
    img = args[2]
    if img in state.get("fail_pulls", []):
        sys.exit(1)
    state["local_images"][img] = state["remote_images"][img]
    with open(state_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    sys.exit(0)

if args[:1] == ["ps"]:
    for name in state["running"]:
        print(name)
    sys.exit(0)

sys.stderr.write(f"unexpected podman args: {{args!r}}\\n")
sys.exit(2)
""",
    )

    _write_executable(
        bin_dir / "podman-compose",
        f"""#!{py}
import json, os, sys

state_path = os.environ["FAKE_PODMAN_STATE"]
with open(state_path, "r", encoding="utf-8") as fh:
    state = json.load(fh)

state["compose_calls"].append({{"cwd": os.getcwd(), "args": sys.argv[1:]}})
wrapper_img = "{WRAPPER_IMG}"
state["containers"]["ai-wrapper"] = state["local_images"][wrapper_img]
with open(state_path, "w", encoding="utf-8") as fh:
    json.dump(state, fh)
sys.exit(0)
""",
    )

    _write_executable(bin_dir / "sleep", "#!/bin/sh\nexit 0\n")
    _write_executable(bin_dir / "curl", "#!/bin/sh\nexit 0\n")

    env = os.environ.copy()
    env["HOME"] = str(home)
    env["FAKE_PODMAN_STATE"] = str(state_file)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    return state_file, env


def _base_state(*, wrapper_local: str, wrapper_remote: str, wrapper_running: str, engine_loaded: bool) -> dict:
    same = "1" * 64
    local_images = {img: same for img in ALL_IMAGES}
    remote_images = {img: same for img in ALL_IMAGES}
    local_images[WRAPPER_IMG] = wrapper_local
    remote_images[WRAPPER_IMG] = wrapper_remote
    running = ["ai-wrapper"] + (["llama-engine"] if engine_loaded else [])
    return {
        "local_images": local_images,
        "remote_images": remote_images,
        "containers": {"ai-wrapper": wrapper_running},
        "running": running,
        "compose_calls": [],
    }


def test_deferred_wrapper_recreate_completes_on_next_idle_run(tmp_path):
    v1 = "a" * 64
    v2 = "b" * 64
    state_file, env = _setup_harness(
        tmp_path,
        _base_state(wrapper_local=v1, wrapper_remote=v2, wrapper_running=v1, engine_loaded=True),
    )

    # Run 1: wrapper image updates while llama-engine is loaded -> pull succeeds, recreate deferred
    r1 = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert r1.returncode == 0
    assert "recreación diferida" in r1.stdout
    s1 = json.loads(state_file.read_text(encoding="utf-8"))
    assert s1["local_images"][WRAPPER_IMG] == v2
    assert s1["containers"]["ai-wrapper"] == v1
    assert s1["compose_calls"] == []

    # Run 2: engine is now unloaded and no newer v3 image was pushed -> deferred recreate must run
    s1["running"] = ["ai-wrapper"]
    state_file.write_text(json.dumps(s1), encoding="utf-8")

    r2 = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert r2.returncode == 0
    assert "ai-wrapper: recreado y saludable" in r2.stdout
    s2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(s2["compose_calls"]) == 1
    assert s2["compose_calls"][0]["args"] == ["up", "-d", "--force-recreate", "--no-deps", "ai-wrapper"]
    assert s2["compose_calls"][0]["cwd"] == str(tmp_path / "home" / "llama-cpp" / "nuc-infra")
    assert s2["containers"]["ai-wrapper"] == v2


def test_noop_when_wrapper_container_already_matches_pulled_image(tmp_path):
    v1 = "a" * 64
    state_file, env = _setup_harness(
        tmp_path,
        _base_state(wrapper_local=v1, wrapper_remote=v1, wrapper_running=v1, engine_loaded=False),
    )

    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert f"{WRAPPER_IMG}: sin cambios" in res.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["compose_calls"] == []


def test_immediate_recreate_when_wrapper_updates_and_no_engine_loaded(tmp_path):
    v1 = "a" * 64
    v2 = "b" * 64
    state_file, env = _setup_harness(
        tmp_path,
        _base_state(wrapper_local=v1, wrapper_remote=v2, wrapper_running=v1, engine_loaded=False),
    )

    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert f"{WRAPPER_IMG}: actualizada" in res.stdout
    assert "ai-wrapper: recreado y saludable" in res.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(state["compose_calls"]) == 1
    assert state["containers"]["ai-wrapper"] == v2


def test_deferred_recreate_completes_even_if_second_run_pull_fails(tmp_path):
    v1 = "a" * 64
    v2 = "b" * 64
    state_file, env = _setup_harness(
        tmp_path,
        _base_state(wrapper_local=v1, wrapper_remote=v2, wrapper_running=v1, engine_loaded=True),
    )

    r1 = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert r1.returncode == 0
    s1 = json.loads(state_file.read_text(encoding="utf-8"))
    assert s1["local_images"][WRAPPER_IMG] == v2
    assert s1["containers"]["ai-wrapper"] == v1

    # Run 2: engine is idle, but registry pull fails transiently -> local v2 still updates container
    s1["running"] = ["ai-wrapper"]
    s1["fail_pulls"] = [WRAPPER_IMG]
    state_file.write_text(json.dumps(s1), encoding="utf-8")

    r2 = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert r2.returncode == 0
    assert "WARN: pull" in r2.stdout
    assert "ai-wrapper: recreado y saludable" in r2.stdout
    s2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(s2["compose_calls"]) == 1
    assert s2["containers"]["ai-wrapper"] == v2


def _missing_container_state(*, wrapper_remote: str, engine_loaded: bool) -> dict:
    base = _base_state(wrapper_local="a" * 64, wrapper_remote=wrapper_remote, wrapper_running="a" * 64,
                       engine_loaded=engine_loaded)
    base["containers"] = {}
    base["running"] = ["llama-engine"] if engine_loaded else []
    return base


def test_missing_wrapper_container_is_created_when_image_changed_and_no_engine(tmp_path):
    state_file, env = _setup_harness(tmp_path, _missing_container_state(wrapper_remote="b" * 64, engine_loaded=False))

    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert res.stderr == ""
    assert "ai-wrapper: recreado y saludable" in res.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(state["compose_calls"]) == 1
    assert state["compose_calls"][0]["args"] == ["up", "-d", "--force-recreate", "--no-deps", "ai-wrapper"]
    assert state["containers"]["ai-wrapper"] == "b" * 64


def test_missing_wrapper_container_defers_when_image_changed_and_engine_loaded(tmp_path):
    state_file, env = _setup_harness(tmp_path, _missing_container_state(wrapper_remote="b" * 64, engine_loaded=True))

    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert res.stderr == ""
    assert "ai-wrapper: imagen nueva PERO hay un engine cargado — recreación diferida" in res.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["compose_calls"] == []
    assert "ai-wrapper" not in state["containers"]


def test_missing_wrapper_container_is_a_noop_when_image_unchanged(tmp_path):
    state_file, env = _setup_harness(tmp_path, _missing_container_state(wrapper_remote="a" * 64, engine_loaded=False))

    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert res.stderr == ""
    assert "recreación" not in res.stdout and "recreado" not in res.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["compose_calls"] == []
    assert "ai-wrapper" not in state["containers"]


def test_offline_all_pulls_fail_still_recreates_stale_wrapper(tmp_path):
    v1, v2 = "a" * 64, "b" * 64
    base = _base_state(wrapper_local=v2, wrapper_remote=v2, wrapper_running=v1, engine_loaded=False)
    base["fail_pulls"] = list(ALL_IMAGES)
    state_file, env = _setup_harness(tmp_path, base)
    res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    assert res.stdout.count("WARN: pull") == len(ALL_IMAGES)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(state["compose_calls"]) == 1
    assert state["containers"]["ai-wrapper"] == v2


def test_up_to_date_wrapper_is_idempotent_across_runs(tmp_path):
    v1, v2 = "a" * 64, "b" * 64
    state_file, env = _setup_harness(
        tmp_path, _base_state(wrapper_local=v1, wrapper_remote=v2, wrapper_running=v1, engine_loaded=False))
    for _ in range(2):
        res = subprocess.run(["bash", str(SCRIPT_PATH)], env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(state["compose_calls"]) == 1
    assert state["containers"]["ai-wrapper"] == v2
