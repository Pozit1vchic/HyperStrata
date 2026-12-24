"""Small persistent learned-expert sidecars. No weights, prompts, KV or keys."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
import tempfile


def cache_id(cfg, cwd, native_exe):
    """Separate profiles for configurations, executables and changed model files."""
    def identity(p):
        try:
            st = p.stat()
            return [str(p), st.st_size, st.st_mtime_ns]
        except OSError:
            return [str(p), None, None]
    args = cfg.get("args") or []
    models = []
    if "--model" in args[:-1]:
        path = (cwd / args[args.index("--model") + 1]).resolve()
        match = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", path.name, re.I)
        if match and 1 <= int(match.group(2)) <= 4096:
            models = [identity(path.with_name(f"{match.group(1)}-{i:05d}-of-{match.group(2)}.gguf"))
                      for i in range(1, int(match.group(2)) + 1)]
        else:
            models = [identity(path)]
    # Only paths, not secrets, go to disk: the id stored below is a digest.
    raw = json.dumps([str(cwd), identity(native_exe), models, cfg], ensure_ascii=True,
                     sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def seed_into(state, opt, source):
    """The caller holds the state's lock. Re-seed on source change, never mutate source."""
    data = None
    if source.is_file():
        # One snapshot, so the digest and seeded bytes cannot refer to
        # different revisions if the upstream engine saves concurrently.
        # An expert-frequency profile is small even for very wide MoEs.
        max_profile = 16 << 20
        with source.open("rb") as f:
            data = f.read(max_profile + 1)
        if len(data) > max_profile:
            raise ValueError("expert profile exceeds 16 MiB; use a reviewed profile or explicit --state-mode configured")
        source_version = hashlib.sha256(data).hexdigest()
    else:
        source_version = "absent"
    name = hashlib.sha256(json.dumps([opt, os.path.normcase(str(source)), source_version]).encode()).hexdigest()
    dest = state / ("expert-" + name + ".txt")
    if not dest.exists() and data is not None:
        # A partial copy cannot become the next boot's seed.
        scratch = None
        try:
            with tempfile.NamedTemporaryFile(dir=state, prefix="seeding-", delete=False) as out:
                scratch = Path(out.name)
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
            os.replace(scratch, dest)
        finally:
            if scratch is not None:
                scratch.unlink(missing_ok=True)
    return dest


def acquire(stack, state_root, cfg, cwd, native_exe):
    from hyper_owned_state import private_dir, owner_lease
    state = private_dir(state_root / "experts" / cache_id(cfg, cwd, native_exe))
    stack.enter_context(owner_lease(state / "owner.lock"))
    return state
