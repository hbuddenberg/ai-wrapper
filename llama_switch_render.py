"""Render the llama-engine quadlet from ~/models/<alias>/config.toml (used by llama-switch).

Stdlib only (python3.11+ tomllib). Engine dialects:

  llama-* (tom, atomic, bonsai, cuda, betelgeuse, ingx)  llama-server flags (unchanged)
  llama-rstrata   rustingstrata serve --gpu --backend cuda --model ... --ctx ... --addr 0.0.0.0:8080 --alias ...
  llama-seppia    seppia serve <gguf> --ctx ... --host 0.0.0.0 --port 8080 --model-id ...
  llama-strata    Exec=run; settings via Environment= (MODEL_PATH, CONTEXT, PORT, STRATA_SET, API_KEY)

config.toml keys (all optional beyond model.alias/engine/file):

  [model] image = "localhost/llama-x:spike"   Image= override (default ghcr.io/hbuddenberg/<engine>:latest)
  [model] env   = { K = "v" }                 Environment= lines, any engine (strata: overrides derived vars)
  [args]  ctx_size                            every engine (default 65536)
  [args]  n_gpu_layers, flash_attn, load_timeout, mmproj, cache_type_k/v, batch_size, ubatch_size
                                              llama-server only (mmproj elsewhere: ignored with a warning)
  [args]  extra = [...]                       verbatim CLI args (strata: joined into STRATA_SET)
  wrapper-only keys (default_max_tokens, supports_*, stop, ...) are never emitted.

Engine-specific quadlet lines (cache Volume, Ulimit, ShmSize, Environment) go into a managed block
inside [Container] between BLOCK_BEGIN / BLOCK_END; re-rendering replaces it, no extras removes it.
"""
from __future__ import annotations

import os
import shlex
import sys
import tomllib
from dataclasses import dataclass, field

BLOCK_BEGIN = "# >>> llama-switch engine extras"
BLOCK_END = "# <<< llama-switch engine extras"
DEFAULT_CACHE_ROOT = "%h/.cache/llama-engine"
DEFAULT_CTX = 65536


@dataclass(frozen=True)
class Rendered:
    engine: str
    image: str
    exec: str
    extras: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _env_line(key: str, value) -> str:
    v = str(value)
    if any(c.isspace() or c in '"\\' for c in v):
        v = v.replace("\\", "\\\\").replace('"', '\\"')
        return f'Environment="{key}={v}"'
    return f"Environment={key}={v}"


def _llama_server(m, a, alias, api_key):
    parts = ['llama-server', '-m', f'/models/{alias}/{m["file"]}', '--host', '0.0.0.0', '--port', '8080']
    parts += ['-c', str(a.get('ctx_size', DEFAULT_CTX))]
    parts += ['-ngl', str(a.get('n_gpu_layers', 99))]
    if a.get('flash_attn'): parts.append('--flash-attn on')
    if a.get('load_timeout'): parts += ['--timeout', str(a['load_timeout'])]
    if a.get('mmproj'): parts += ['--mmproj', f'/models/{alias}/{a["mmproj"]}']
    for k, v in [('cache_type_k', '--cache-type-k'), ('cache_type_v', '--cache-type-v')]:
        if a.get(k): parts += [v, str(a[k])]
    if a.get('batch_size'): parts += ['--batch-size', str(a['batch_size'])]
    if a.get('ubatch_size'): parts += ['--ubatch-size', str(a['ubatch_size'])]
    parts += [shlex.quote(x) for x in a.get('extra', [])]
    if api_key: parts += ['--api-key', api_key]
    return ' '.join(parts)


def _rstrata(m, a, alias, api_key):
    parts = ['rustingstrata', 'serve', '--gpu', '--backend', 'cuda', '--model', f'/models/{alias}/{m["file"]}',
             '--ctx', str(a.get('ctx_size', DEFAULT_CTX)), '--addr', '0.0.0.0:8080', '--alias', alias]
    parts += [shlex.quote(x) for x in a.get('extra', [])]
    if api_key: parts += ['--api-key', api_key]
    return ' '.join(parts)


def _seppia(m, a, alias, api_key):
    parts = ['seppia', 'serve', f'/models/{alias}/{m["file"]}', '--ctx', str(a.get('ctx_size', DEFAULT_CTX)),
             '--host', '0.0.0.0', '--port', '8080', '--model-id', alias]
    parts += [shlex.quote(x) for x in a.get('extra', [])]
    if api_key: parts += ['--api-key', api_key]
    return ' '.join(parts)


def render(cfg: dict, alias: str, api_key: str | None = None, cache_root: str = DEFAULT_CACHE_ROOT) -> Rendered:
    m = cfg['model']
    a = cfg.get('args', {})
    engine = m['engine']
    model_alias = m.get('alias', alias)
    image = m.get('image') or f'ghcr.io/hbuddenberg/{engine}:latest'
    user_env = dict(m.get('env', {}))
    warnings: list[str] = []
    extras: list[str] = []

    if engine in ('llama-rstrata', 'llama-seppia', 'llama-strata') and a.get('mmproj'):
        warnings.append(f'WARN: mmproj ignorado para engine {engine} (solo llama-server)')

    if engine == 'llama-rstrata':
        exec_line = _rstrata(m, a, model_alias, api_key)
        extras.append(f'Volume={cache_root}/{engine}:/cache:z')
    elif engine == 'llama-seppia':
        exec_line = _seppia(m, a, model_alias, api_key)
        extras.append(f'Volume={cache_root}/{engine}:/cache:z')
    elif engine == 'llama-strata':
        exec_line = 'run'
        extras += [f'Volume={cache_root}/{engine}:/data:z', 'Ulimit=memlock=-1:-1', 'ShmSize=2g',
                   'StopTimeout=120']
        derived = {'MODEL_PATH': f'/models/{model_alias}/{m["file"]}',
                   'CONTEXT': a.get('ctx_size', DEFAULT_CTX), 'PORT': 8080}
        if a.get('extra'):
            derived['STRATA_SET'] = ' '.join(a['extra'])
        if api_key:
            derived['API_KEY'] = api_key
        derived.update(user_env)  # [model] env wins over derived values, keeps derived order
        user_env = derived
    else:
        exec_line = _llama_server(m, a, model_alias, api_key)

    extras += [_env_line(k, v) for k, v in user_env.items()]
    return Rendered(engine, image, exec_line, extras, warnings)


def update_unit(text: str, rendered: Rendered, alias: str) -> str:
    """Replace Image=/Exec=/Description= and the managed extras block; leave every other line alone."""
    out: list[str] = []
    in_block = False
    for line in text.splitlines():
        if in_block:
            in_block = line != BLOCK_END
            continue
        if line == BLOCK_BEGIN:
            in_block = True
            continue
        if line.startswith('Image='):
            line = f'Image={rendered.image}'
        elif line.startswith('Exec='):
            line = f'Exec={rendered.exec}'
        elif line.startswith('Description='):
            line = f'Description=llama.cpp server ({alias}, engine {rendered.engine})'
        out.append(line)

    if rendered.extras:
        block = [BLOCK_BEGIN, *rendered.extras, BLOCK_END]
        start = next(i for i, l in enumerate(out) if l.strip() == '[Container]')
        end = next((i for i in range(start + 1, len(out)) if out[i].startswith('[')), len(out))
        while end > start + 1 and not out[end - 1].strip():
            end -= 1
        out[end:end] = block
    return '\n'.join(out) + '\n'


def host_dirs(rendered: Rendered, home: str) -> list[str]:
    """Host paths of %h cache volumes in the extras block (must exist before podman starts)."""
    dirs = []
    for line in rendered.extras:
        if line.startswith('Volume=%h/'):
            dirs.append(home + line[len('Volume=%h'):].split(':', 1)[0])
    return dirs


def main(argv: list[str]) -> int:
    """llama_switch_render.py <config.toml> <unit> <alias> [api-key-file]"""
    cfg_path, unit_path, alias = argv[1:4]
    key_file = argv[4] if len(argv) > 4 else ''
    with open(cfg_path, 'rb') as f:
        cfg = tomllib.load(f)
    api_key = None
    if key_file and os.path.isfile(key_file):
        with open(key_file) as f:
            api_key = f.read().rstrip('\n') or None
    rendered = render(cfg, alias, api_key)
    for w in rendered.warnings:
        print(w, file=sys.stderr)
    for d in host_dirs(rendered, os.path.expanduser('~')):
        os.makedirs(d, exist_ok=True)
    with open(unit_path) as f:
        text = f.read()
    with open(unit_path, 'w') as f:
        f.write(update_unit(text, rendered, alias))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
