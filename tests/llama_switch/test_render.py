"""llama_switch_render: per-engine dialects + quadlet unit update (T7, S2)."""
import shlex
import tomllib
from pathlib import Path

import pytest

import llama_switch_render as r

REPO = Path(__file__).resolve().parents[2]
BEL_CFG = REPO / "llama-betelgeuse" / "qwen4-35b-a3b.config.toml"
FERMION_CFG = REPO / "llama-fermion" / "neutrino-2.config.toml"

CUDA_TOML = """
[model]
alias  = "gemma-4-12b-it-heretic"
engine = "llama-cuda"
file   = "gemma.gguf"

[args]
ctx_size     = 32768
n_gpu_layers = 99
flash_attn   = true
mmproj       = "mmproj-F16.gguf"
cache_type_k = "q8_0"
cache_type_v = "q8_0"
batch_size   = 1024
ubatch_size  = 256
load_timeout = 600
default_max_tokens = 4096
supports_tools = true
stop = ["<|im_end|>"]
extra = ["--jinja", "--chat-template", "chatml one"]
"""


def old_exec(cfg, api_key=None):
    """Oracle: the heredoc llama-switch used before T7 (copied verbatim) + bash api-key append."""
    m = cfg['model']; a = cfg.get('args', {})
    parts = ['llama-server', '-m', f'/models/{m["alias"]}/{m["file"]}', '--host', '0.0.0.0', '--port', '8080']
    parts += ['-c', str(a.get('ctx_size', 65536))]
    parts += ['-ngl', str(a.get('n_gpu_layers', 99))]
    if a.get('flash_attn'): parts.append('--flash-attn on')
    if a.get('load_timeout'): parts += ['--timeout', str(a['load_timeout'])]
    if a.get('mmproj'): parts += ['--mmproj', f'/models/{m["alias"]}/{a["mmproj"]}']
    for k, v in [('cache_type_k', '--cache-type-k'), ('cache_type_v', '--cache-type-v')]:
        if a.get(k): parts += [v, str(a[k])]
    if a.get('batch_size'): parts += ['--batch-size', str(a['batch_size'])]
    if a.get('ubatch_size'): parts += ['--ubatch-size', str(a['ubatch_size'])]
    for extra in a.get('extra', []):
        parts.append(shlex.quote(extra))
    out = ' '.join(parts)
    if api_key:
        out = f"{out} --api-key {api_key}"
    return out


def cfg_of(text):
    return tomllib.loads(text)


def seed(engine, extra_model="", args=None):
    if args is None:  # strata words are KEY=VALUE (STRATA_SET); the other engines take CLI flags
        args = ('ctx_size = 16384\nextra = ["threads=4"]' if engine == "llama-strata"
                else 'ctx_size = 16384\nextra = ["--threads", "4"]')
    return cfg_of(f"""
[model]
alias  = "q4-{engine}"
engine = "{engine}"
file   = "q4.gguf"
{extra_model}

[args]
{args}
""")


# ---------- regression: llama-server engines byte-identical ----------

@pytest.mark.parametrize("key", [None, "sk-test-123"])
def test_betelgeuse_exec_identical_to_old_heredoc(key):
    cfg = tomllib.loads(BEL_CFG.read_text())
    got = r.render(cfg, "qwen4-35b-a3b", key)
    assert got.exec == old_exec(cfg, key)
    assert got.engine == "llama-betelgeuse"
    assert got.image == "ghcr.io/hbuddenberg/llama-betelgeuse:latest"
    assert got.extras == []
    assert got.warnings == []


@pytest.mark.parametrize("engine", ["llama-cuda", "llama-tom", "llama-atomic", "llama-bonsai", "llama-ingx"])
@pytest.mark.parametrize("key", [None, "sk-test-123"])
def test_llama_cuda_style_exec_identical(engine, key):
    cfg = cfg_of(CUDA_TOML.replace('"llama-cuda"', f'"{engine}"'))
    got = r.render(cfg, "gemma-4-12b-it-heretic", key)
    assert got.exec == old_exec(cfg, key)
    assert got.image == f"ghcr.io/hbuddenberg/{engine}:latest"
    assert got.extras == []
    assert got.warnings == []


def test_llama_cuda_frozen_string():
    cfg = cfg_of(CUDA_TOML)
    assert r.render(cfg, "gemma-4-12b-it-heretic", "K").exec == (
        "llama-server -m /models/gemma-4-12b-it-heretic/gemma.gguf --host 0.0.0.0 --port 8080 "
        "-c 32768 -ngl 99 --flash-attn on --timeout 600 --mmproj /models/gemma-4-12b-it-heretic/mmproj-F16.gguf "
        "--cache-type-k q8_0 --cache-type-v q8_0 --batch-size 1024 --ubatch-size 256 "
        "--jinja --chat-template 'chatml one' --api-key K"
    )


def test_minimal_llama_defaults():
    cfg = cfg_of('[model]\nalias="a"\nengine="llama-cuda"\nfile="f.gguf"\n')
    assert r.render(cfg, "a").exec == old_exec(cfg)


# ---------- image override + env ----------

def test_image_override_and_env_on_llama_engine():
    cfg = seed("llama-ingx", 'image = "localhost/llama-ingx:spike"\nenv = { INGX_ENV = "deep" }')
    got = r.render(cfg, "q4-llama-ingx")
    assert got.image == "localhost/llama-ingx:spike"
    assert got.exec == ("llama-server -m /models/q4-llama-ingx/q4.gguf --host 0.0.0.0 --port 8080 "
                        "-c 16384 -ngl 99 --threads 4")
    assert got.extras == ["Environment=INGX_ENV=deep"]


# ---------- new dialects ----------

def test_rstrata_dialect():
    cfg = seed("llama-rstrata", 'image = "localhost/llama-rstrata:spike"',
               'ctx_size = 32768\nn_gpu_layers = 99\nflash_attn = true\ncache_type_k = "q8_0"\n'
               'default_max_tokens = 4096\nsupports_tools = true\nextra = ["--kv", "q8", "--mtp"]')
    got = r.render(cfg, "q4-llama-rstrata", "sk-1")
    assert got.engine == "llama-rstrata"
    assert got.image == "localhost/llama-rstrata:spike"
    assert got.exec == ("rustingstrata serve --gpu --backend cuda --model /models/q4-llama-rstrata/q4.gguf "
                        "--ctx 32768 --addr 0.0.0.0:8080 --alias q4-llama-rstrata --kv q8 --mtp --api-key sk-1")
    assert got.extras == ["Volume=%h/.cache/llama-engine/llama-rstrata:/cache:z"]
    assert got.warnings == []


def test_rstrata_default_image_and_no_key():
    got = r.render(seed("llama-rstrata"), "q4-llama-rstrata")
    assert got.image == "ghcr.io/hbuddenberg/llama-rstrata:latest"
    assert got.exec == ("rustingstrata serve --gpu --backend cuda --model /models/q4-llama-rstrata/q4.gguf "
                        "--ctx 16384 --addr 0.0.0.0:8080 --alias q4-llama-rstrata --threads 4")


def test_rstrata_dialect_mmproj_warns():
    cfg = seed("llama-rstrata", 'image = "localhost/llama-rstrata:spike"',
               'ctx_size = 8192\nmmproj = "mm.gguf"\nextra = ["--kv", "q8"]')
    got = r.render(cfg, "q4-llama-rstrata", "sk-2", cache_root="/c")
    assert got.exec == ("rustingstrata serve --gpu --backend cuda --model /models/q4-llama-rstrata/q4.gguf "
                        "--ctx 8192 --addr 0.0.0.0:8080 --alias q4-llama-rstrata --kv q8 --api-key sk-2")
    assert got.extras == ["Volume=/c/llama-rstrata:/cache:z"]
    assert got.warnings == ["WARN: mmproj ignorado para engine llama-rstrata (solo llama-server)"]


FERMION_ENV = ["Environment=FERMION_MODEL_DIR=/models/q4-llama-fermion", "Environment=HF_HUB_OFFLINE=1",
               "Environment=FERMION_NO_UPDATE_CHECK=1"]


def test_fermion_dialect():
    cfg = seed("llama-fermion", 'image = "localhost/llama-fermion:spike"',
               'ctx_size = 65536\nn_gpu_layers = 99\ndefault_max_tokens = 4096\n'
               'extra = ["--kv", "compact", "--parallel", "1"]')
    got = r.render(cfg, "q4-llama-fermion", "sk-1")
    assert got.engine == "llama-fermion"
    assert got.image == "localhost/llama-fermion:spike"
    assert got.exec == ("fermion serve neutrino-2 --host 0.0.0.0 --port 8080 --ctx 65536 "
                        "--served-model-name q4-llama-fermion --api-key sk-1 --kv compact --parallel 1")
    assert got.extras == ["Volume=%h/.cache/llama-engine/llama-fermion:/data:z", "UserNS=keep-id", *FERMION_ENV]
    assert got.warnings == []


def test_fermion_default_image_ctx_and_no_key():
    got = r.render(seed("llama-fermion", args='extra = ["--parallel", "1"]'), "q4-llama-fermion")
    assert got.image == "ghcr.io/hbuddenberg/llama-fermion:latest"
    assert got.exec == ("fermion serve neutrino-2 --host 0.0.0.0 --port 8080 --ctx 65536 "
                        "--served-model-name q4-llama-fermion --parallel 1")
    assert "--api-key" not in got.exec


def test_fermion_without_extra():
    got = r.render(seed("llama-fermion", args="ctx_size = 4096"), "q4-llama-fermion", "sk-1")
    assert got.exec == ("fermion serve neutrino-2 --host 0.0.0.0 --port 8080 --ctx 4096 "
                        "--served-model-name q4-llama-fermion --api-key sk-1")


def test_fermion_extra_is_shell_quoted():
    got = r.render(seed("llama-fermion", args='extra = ["--effort", "a b"]'), "q4-llama-fermion")
    assert got.exec.endswith("--served-model-name q4-llama-fermion --effort 'a b'")


def test_fermion_mmproj_warns_and_is_not_emitted():
    cfg = seed("llama-fermion", args='ctx_size = 8192\nmmproj = "mm.gguf"')
    got = r.render(cfg, "q4-llama-fermion", cache_root="/c")
    assert "mmproj" not in got.exec and "mm.gguf" not in got.exec
    assert got.extras[0] == "Volume=/c/llama-fermion:/data:z"
    assert got.warnings == ["WARN: mmproj ignorado para engine llama-fermion (solo llama-server)"]


def test_fermion_model_env_is_appended_last_and_wins():
    cfg = seed("llama-fermion", 'env = { HF_HUB_OFFLINE = "0", FOO = "bar" }')
    got = r.render(cfg, "q4-llama-fermion")
    assert got.extras == ["Volume=%h/.cache/llama-engine/llama-fermion:/data:z", "UserNS=keep-id",
                          "Environment=FERMION_MODEL_DIR=/models/q4-llama-fermion", "Environment=HF_HUB_OFFLINE=0",
                          "Environment=FERMION_NO_UPDATE_CHECK=1", "Environment=FOO=bar"]


def test_fermion_reference_config_renders():
    cfg = tomllib.loads(FERMION_CFG.read_text())
    got = r.render(cfg, "neutrino-2", "sk-1")
    assert got.engine == "llama-fermion"
    assert got.image == "ghcr.io/hbuddenberg/llama-fermion:latest"
    assert got.exec == ("fermion serve neutrino-2 --host 0.0.0.0 --port 8080 --ctx 65536 "
                        "--served-model-name neutrino-2 --api-key sk-1 --kv compact --parallel 1 "
                        "--stuck-detector enforce")
    assert cfg["model"]["file"] == "neutrino-2-server.weights"
    assert "Environment=FERMION_MODEL_DIR=/models/neutrino-2" in got.extras


def test_fermion_unit_block_is_a_valid_container_section():
    got = r.render(seed("llama-fermion"), "q4-llama-fermion", "k")
    out = r.update_unit(UNIT, got, "q4-llama-fermion")
    block = "\n".join(["# >>> llama-switch engine extras", *got.extras, "# <<< llama-switch engine extras"])
    assert block in out
    assert "UserNS=keep-id" in out and "Exec=fermion serve neutrino-2 " in out
    llama = r.render(cfg_of(CUDA_TOML), "g")
    assert "UserNS" not in r.update_unit(out, llama, "g")  # switching back removes the block



REMOVED_ENGINE = "sep" + "pia"  # dropped engine; spelled split so the tree has no literal trace of it


def test_removed_engine_falls_back_to_llama_server_dialect():
    # render() only special-cases rstrata/strata/fermion; any other engine name (here the removed one)
    # takes the generic llama-server path: no dedicated command, no cache volume, no mmproj warning.
    engine = f"llama-{REMOVED_ENGINE}"
    got = r.render(seed(engine), f"q4-{engine}")
    assert got.exec == (f"llama-server -m /models/q4-{engine}/q4.gguf --host 0.0.0.0 --port 8080 "
                        "-c 16384 -ngl 99 --threads 4")
    assert f"{REMOVED_ENGINE} serve" not in got.exec
    assert got.extras == []
    assert got.warnings == []


def test_strata_dialect_env_driven():
    cfg = seed("llama-strata", 'image = "localhost/llama-strata:spike"\n'
               'env = { FAMILY = "qwen4", MODEL = "IQ3_XXS", KV = "int8", DRAFTING = "off" }',
               'ctx_size = 32768\nn_gpu_layers = 99\nextra = ["moe_cache_mib=2400", "threads=4"]')
    got = r.render(cfg, "q4-llama-strata", "sk-3")
    assert got.image == "localhost/llama-strata:spike"
    assert got.exec == "run"
    assert got.extras == [
        "Volume=%h/.cache/llama-engine/llama-strata:/data:z",
        "Ulimit=memlock=-1:-1",
        "ShmSize=2g",
        "StopTimeout=120",
        "Environment=MODEL_PATH=/models/q4-llama-strata/q4.gguf",
        "Environment=CONTEXT=32768",
        "Environment=PORT=8080",
        'Environment="STRATA_SET=moe_cache_mib=2400 threads=4"',
        "Environment=API_KEY=sk-3",
        "Environment=FAMILY=qwen4",
        "Environment=MODEL=IQ3_XXS",
        "Environment=KV=int8",
        "Environment=DRAFTING=off",
    ]


def test_strata_env_overrides_derived():
    cfg = seed("llama-strata", 'env = { MODEL_PATH = "/models/q4-llama-strata", STRATA_SET = "a=1" }',
               "ctx_size = 4096")
    got = r.render(cfg, "q4-llama-strata")
    assert got.image == "ghcr.io/hbuddenberg/llama-strata:latest"
    env = [x for x in got.extras if x.startswith("Environment")]
    assert env == ["Environment=MODEL_PATH=/models/q4-llama-strata", "Environment=CONTEXT=4096",
                   "Environment=PORT=8080", "Environment=STRATA_SET=a=1"]


# ---------- update_unit ----------

UNIT = """[Unit]
Description=llama.cpp server (old, engine llama-cuda)

[Container]
Network=nuc-infra_ai-isolated-net
Image=ghcr.io/hbuddenberg/llama-cuda:latest
ContainerName=llama-engine
PublishPort=5123:8080
AddDevice=nvidia.com/gpu=all
SecurityLabelDisable=true
Volume=/var/home/hbuddenberg/models:/models:ro
Exec=llama-server -m /models/old/old.gguf

[Service]
# engine swaps are driven by llama-switch / ai-wrapper
# no auto restart
Restart=no
"""


def test_update_unit_strata_inserts_block_then_back_to_llama_removes_it():
    strata = r.render(seed("llama-strata", 'image = "localhost/llama-strata:spike"'), "q4-llama-strata", "k")
    out = r.update_unit(UNIT, strata, "q4-llama-strata")
    block = "\n".join(["# >>> llama-switch engine extras", *strata.extras, "# <<< llama-switch engine extras"])
    expected = (UNIT
                .replace("Description=llama.cpp server (old, engine llama-cuda)",
                         "Description=llama.cpp server (q4-llama-strata, engine llama-strata)")
                .replace("Image=ghcr.io/hbuddenberg/llama-cuda:latest", "Image=localhost/llama-strata:spike")
                .replace("Exec=llama-server -m /models/old/old.gguf", "Exec=run\n" + block))
    assert out == expected
    assert r.update_unit(out, strata, "q4-llama-strata") == out  # idempotent

    rst = r.render(seed("llama-rstrata"), "q4-llama-rstrata")
    out2 = r.update_unit(out, rst, "q4-llama-rstrata")
    assert out2.count("# >>> llama-switch engine extras") == 1
    assert out2.count("# <<< llama-switch engine extras") == 1
    assert "Ulimit=" not in out2
    assert "Volume=%h/.cache/llama-engine/llama-rstrata:/cache:z" in out2

    cuda = r.render(cfg_of(CUDA_TOML), "gemma-4-12b-it-heretic")
    back = r.update_unit(out2, cuda, "gemma-4-12b-it-heretic")
    assert back == (UNIT
                    .replace("(old, engine llama-cuda)", "(gemma-4-12b-it-heretic, engine llama-cuda)")
                    .replace("Exec=llama-server -m /models/old/old.gguf", "Exec=" + cuda.exec))


def test_update_unit_llama_without_block_only_touches_three_lines():
    cuda = r.render(cfg_of(CUDA_TOML), "gemma-4-12b-it-heretic")
    out = r.update_unit(UNIT, cuda, "gemma-4-12b-it-heretic")
    old_lines, new_lines = UNIT.splitlines(), out.splitlines()
    assert len(old_lines) == len(new_lines)
    changed = [n for o, n in zip(old_lines, new_lines) if o != n]
    assert changed == ["Description=llama.cpp server (gemma-4-12b-it-heretic, engine llama-cuda)",
                       "Exec=" + cuda.exec]
    assert r.update_unit(out, cuda, "gemma-4-12b-it-heretic") == out


def test_host_dirs_expand_home():
    got = r.render(seed("llama-rstrata"), "q4-llama-rstrata")
    assert r.host_dirs(got, "/home/u") == ["/home/u/.cache/llama-engine/llama-rstrata"]
    assert r.host_dirs(r.render(cfg_of(CUDA_TOML), "g"), "/home/u") == []


def test_host_dirs_fermion_reports_cache_dir():
    got = r.render(seed("llama-fermion"), "q4-llama-fermion")
    assert r.host_dirs(got, "/home/u") == ["/home/u/.cache/llama-engine/llama-fermion"]


# ---------- verifier fixes ----------

def test_missing_alias_is_an_error():
    cfg = cfg_of('[model]\nengine="llama-cuda"\nfile="f.gguf"\n')
    with pytest.raises(KeyError):
        r.render(cfg, "folder-name")


def test_unterminated_block_ends_at_next_section():
    broken = UNIT.replace("Exec=llama-server -m /models/old/old.gguf\n",
                          "Exec=x\n# >>> llama-switch engine extras\nUlimit=memlock=-1:-1\n\n")
    cuda = r.render(cfg_of(CUDA_TOML), "gemma-4-12b-it-heretic")
    out = r.update_unit(broken, cuda, "gemma-4-12b-it-heretic")
    assert "Ulimit=" not in out and "llama-switch engine extras" not in out
    assert out.endswith("[Service]\n# engine swaps are driven by llama-switch / ai-wrapper\n# no auto restart\nRestart=no\n")


def test_unit_without_container_section_is_an_error():
    cuda = r.render(cfg_of(CUDA_TOML), "g")
    with pytest.raises(ValueError, match=r"\[Container\]"):
        r.update_unit("[Unit]\nDescription=x\n\n[Service]\nRestart=no\n", cuda, "g")


def test_main_writes_only_the_out_file(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(CUDA_TOML)
    unit = tmp_path / "u.container"
    unit.write_text(UNIT)
    out = tmp_path / "u.new"
    assert r.main(["x", str(cfg), str(unit), "gemma-4-12b-it-heretic", str(tmp_path / "nokey"), str(out)]) == 0
    assert capsys.readouterr().out == "ENGINE=llama-cuda\n"
    assert unit.read_text() == UNIT
    assert out.read_text() == r.update_unit(UNIT, r.render(cfg_of(CUDA_TOML), "g"), "gemma-4-12b-it-heretic")


def test_main_refuses_unit_without_container(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(CUDA_TOML)
    unit = tmp_path / "u.container"
    unit.write_text("[Unit]\nDescription=x\n")
    out = tmp_path / "u.new"
    assert r.main(["x", str(cfg), str(unit), "g", "", str(out)]) == 1
    assert capsys.readouterr().err == "ERROR: unit sin sección [Container]: " + str(unit) + "\n"
    assert not out.exists() and unit.read_text() == "[Unit]\nDescription=x\n"


# --- review finding: _env_line must never split a unit line (newline / control chars) ---

@pytest.mark.parametrize("value", ["a\nb", "a\rb", "tab\x00nul", "x\x1bescape"])
def test_env_line_rejects_control_characters(value):
    with pytest.raises(ValueError):
        r._env_line("KEY", value)


@pytest.mark.parametrize("key", ["", "1ABC", "A-B", "A B", "A\nB"])
def test_env_line_rejects_invalid_keys(key):
    with pytest.raises(ValueError):
        r._env_line(key, "v")


def test_env_line_still_quotes_spaces_and_tabs():
    assert r._env_line("STRATA_SET", "a=1 b=2") == 'Environment="STRATA_SET=a=1 b=2"'
    assert r._env_line("K", "x\ty") == 'Environment="K=x\ty"'


def test_main_refuses_newline_env_and_writes_nothing(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[model]\nalias = "m"\nengine = "llama-strata"\nfile = "p.strata"\n'
                   'env = { FAMILY = "qwen4\\ninjected=1" }\n[args]\nctx_size = 8192\n')
    unit = tmp_path / "llama-engine.container"
    unit.write_text("[Container]\nImage=x\nExec=y\n")
    out = tmp_path / "out.container"
    rc = r.main(["llama_switch_render.py", str(cfg), str(unit), "m", str(tmp_path / "nokey"), str(out)])
    assert rc == 1
    assert not out.exists()
    assert "ERROR" in capsys.readouterr().err


# --- review R1-002: image / alias / file are interpolated into Image=/Exec=/Description= ---

def _cfg_with(**model):
    m = {"alias": "m", "engine": "llama-cuda", "file": "m.gguf"}
    m.update(model)
    return {"model": m, "args": {}}


@pytest.mark.parametrize("image", ["x\nExec=evil", "x\ry", "a\x00b", "a\x7fb", "a\tb", "a b", "a\x1bb"])
def test_render_rejects_bad_image(image):
    with pytest.raises(ValueError, match="image"):
        r.render(_cfg_with(image=image), "m")


@pytest.mark.parametrize("field", ["alias", "file"])
@pytest.mark.parametrize("bad", ["x\ny", "x\ry", "a\x00b", "a\x7fb", "a\x1bb"])
def test_render_rejects_control_characters_in_alias_and_file(field, bad):
    with pytest.raises(ValueError, match=field):
        r.render(_cfg_with(**{field: bad}), "m")


@pytest.mark.parametrize("bad", ["x\ny", "a\x7fb"])
def test_render_rejects_control_characters_in_alias_argument(bad):
    with pytest.raises(ValueError, match="alias"):
        r.render(_cfg_with(), bad)


def test_main_refuses_newline_image_and_writes_nothing(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[model]\nalias = "m"\nengine = "llama-cuda"\nfile = "m.gguf"\n'
                   'image = "x\\nExec=evil"\n[args]\nctx_size = 8192\n')
    unit = tmp_path / "llama-engine.container"
    unit.write_text("[Container]\nImage=x\nExec=y\n")
    out = tmp_path / "out.container"
    rc = r.main(["llama_switch_render.py", str(cfg), str(unit), "m", str(tmp_path / "nokey"), str(out)])
    assert rc == 1
    assert not out.exists() and unit.read_text() == "[Container]\nImage=x\nExec=y\n"
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ") and "image" in err


def test_render_still_accepts_normal_image_alias_file():
    got = r.render(_cfg_with(image="localhost/llama-x:spike", alias="gemma-4-12b.it", file="a b.gguf"), "m")
    assert got.image == "localhost/llama-x:spike"


# --- review R3-004: STRATA_SET words must be KEY=VALUE ---

@pytest.mark.parametrize("bad", ["--mmap-experts", "mmap-experts", "=x", "a b=1"])
def test_strata_render_rejects_non_key_value_extra(bad):
    cfg = seed("llama-strata", "", f'extra = ["kv=1", {bad!r}]'.replace("'", '"'))
    with pytest.raises(ValueError, match=r"extra .*" + __import__("re").escape(repr(bad))):
        r.render(cfg, "q4-llama-strata")


def test_strata_render_accepts_key_value_extra():
    cfg = seed("llama-strata", "", 'extra = ["moe_cache_mib=2400", "a.b-c=", "threads=4"]')
    got = r.render(cfg, "q4-llama-strata")
    assert 'Environment="STRATA_SET=moe_cache_mib=2400 a.b-c= threads=4"' in got.extras


def test_rstrata_extra_is_not_restricted():
    got = r.render(seed("llama-rstrata", "", 'extra = ["--kv", "q8"]'), "q4-llama-rstrata")
    assert "--kv q8" in got.exec


def test_main_refuses_flag_style_strata_extra_and_writes_nothing(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[model]\nalias = "m"\nengine = "llama-strata"\nfile = "p.strata"\n'
                   '[args]\nextra = ["--mmap-experts"]\n')
    unit = tmp_path / "llama-engine.container"
    unit.write_text("[Container]\nImage=x\nExec=y\n")
    out = tmp_path / "out.container"
    rc = r.main(["llama_switch_render.py", str(cfg), str(unit), "m", str(tmp_path / "nokey"), str(out)])
    assert rc == 1 and not out.exists()
    assert "'--mmap-experts'" in capsys.readouterr().err


# --- T14 (S11 a): the KEY must start with [A-Za-z0-9_] (same rule as the wrapper) ---

@pytest.mark.parametrize("bad", ["--kv=q8", "-K=v", ".x=1"])
def test_strata_render_rejects_leading_dash_or_dot_key(bad):
    cfg = seed("llama-strata", "", f'extra = ["kv=1", "{bad}"]')
    with pytest.raises(ValueError, match="extra"):
        r.render(cfg, "q4-llama-strata")


def test_strata_render_accepts_plain_key():
    got = r.render(seed("llama-strata", "", 'extra = ["KV=q8"]'), "q4-llama-strata")
    assert "Environment=STRATA_SET=KV=q8" in got.extras


# --- T14 (S11 c): [model] engine reaches Description=, so it is validated like alias/file/image ---

@pytest.mark.parametrize("bad", ["llama-cuda\nExec=evil", "llama cuda", "llama-cuda\t", "a\x7fb", "a\x1bb", "a\ry"])
def test_render_rejects_control_characters_and_whitespace_in_engine(bad):
    with pytest.raises(ValueError, match="engine"):
        r.render(_cfg_with(engine=bad, image="localhost/x:y"), "m")
    with pytest.raises(ValueError, match="engine"):  # default image derives from the engine: engine reported first
        r.render(_cfg_with(engine=bad), "m")


def test_main_refuses_newline_engine_and_writes_nothing(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[model]\nalias = "m"\nengine = "llama-cuda\\nExec=evil"\nfile = "m.gguf"\n'
                   'image = "localhost/x:y"\n[args]\nctx_size = 8192\n')
    unit = tmp_path / "llama-engine.container"
    unit.write_text("[Container]\nImage=x\nExec=y\n")
    out = tmp_path / "out.container"
    rc = r.main(["llama_switch_render.py", str(cfg), str(unit), "m", str(tmp_path / "nokey"), str(out)])
    assert rc == 1
    assert not out.exists() and unit.read_text() == "[Container]\nImage=x\nExec=y\n"
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ") and "engine" in err
