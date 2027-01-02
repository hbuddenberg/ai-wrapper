"""auto-upgrade.sh must create the engine cache dir before `podman-compose up`.

compose bind-mounts ${ENGINE_CACHE_HOST_DIR:-...} into ai-wrapper; on a fresh host
the directory is missing and the bind mount fails.

release.sh has no compose step (it generates a Quadlet that does not mount the
cache dir), so only auto-upgrade.sh is exercised here.
"""
import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AUTO_UPGRADE = REPO / "auto-upgrade.sh"


def _exe(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _harness(tmp_path: Path, cache_dir: Path) -> tuple[dict[str, str], Path]:
    home = tmp_path / "home"
    (home / "llama-cpp" / "nuc-infra").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    pulled = tmp_path / "pulled"

    # Image id changes after the first pull; no ai-wrapper container exists,
    # so the script falls back to "wrapper image changed in this run" and recreates.
    _exe(bin_dir / "podman", f"""#!/bin/sh
case "$1 $2" in
  "pull -q") touch "{pulled}"; exit 0 ;;
  "image inspect") [ -e "{pulled}" ] && echo bbbb || echo aaaa; exit 0 ;;
  "container inspect") exit 1 ;;
  "ps --format") exit 0 ;;
esac
exit 2
""")
    _exe(bin_dir / "podman-compose", f"""#!/bin/sh
if [ -d "$ENGINE_CACHE_HOST_DIR" ]; then echo "compose dir_exists=yes" >> "{calls}"
else echo "compose dir_exists=no" >> "{calls}"; fi
exit 0
""")
    _exe(bin_dir / "curl", "#!/bin/sh\nexit 0\n")
    _exe(bin_dir / "sleep", "#!/bin/sh\nexit 0\n")

    env = os.environ.copy()
    env["HOME"] = str(home)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["ENGINE_CACHE_HOST_DIR"] = str(cache_dir)
    return env, calls


def _run(env):
    return subprocess.run(["bash", str(AUTO_UPGRADE)], env=env, capture_output=True, text=True, check=False)


def test_missing_cache_dir_is_created_before_compose_up(tmp_path):
    cache_dir = tmp_path / "fresh" / "cache" / "llama-engine"
    env, calls = _harness(tmp_path, cache_dir)
    assert not cache_dir.exists()

    res = _run(env)

    assert res.returncode == 0, res.stdout + res.stderr
    assert "ai-wrapper: recreado y saludable" in res.stdout
    assert calls.read_text().splitlines() == ["compose dir_exists=yes"]
    assert cache_dir.is_dir()


def test_existing_cache_dir_content_is_untouched(tmp_path):
    cache_dir = tmp_path / "cache"
    (cache_dir / "strata").mkdir(parents=True)
    (cache_dir / "strata" / "keep").write_text("x")
    env, calls = _harness(tmp_path, cache_dir)

    res = _run(env)

    assert res.returncode == 0
    assert calls.read_text().splitlines() == ["compose dir_exists=yes"]
    assert (cache_dir / "strata" / "keep").read_text() == "x"


def test_mkdir_failure_warns_and_still_runs_compose(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, so mkdir -p below it fails")
    cache_dir = blocker / "cache"
    env, calls = _harness(tmp_path, cache_dir)

    res = _run(env)

    assert res.returncode == 0
    assert "WARN: no se pudo crear el cache dir" in res.stdout
    assert str(cache_dir) in res.stdout
    assert calls.read_text().splitlines() == ["compose dir_exists=no"]
    assert "ai-wrapper: recreado y saludable" in res.stdout
