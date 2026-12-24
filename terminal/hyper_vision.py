"""Managed local vision configuration. No model download or external reader launch."""
from pathlib import Path
import os
import sys

# These are the model adapters whose vision paths exist in this source tree.
# The same width is necessary but not sufficient to establish model/projector identity.
# Users must select their model's actual paired projector.
GPU_PROJECTORS = {"qwen3vl_merger", "gemma4v", "minicpmv4_7", "inkling2v"}

def _reader(name, engine, root):
    suffix = ".exe" if os.name == "nt" else ""
    choices = (Path(engine).parent, Path(root) / "terminal" / "engine-hyper")
    for folder in choices:
        p = folder / (name + suffix)
        if p.is_file() and (os.name == "nt" or os.access(p, os.X_OK)):
            return p.resolve()
    return None

def available_readers(engine, root):
    return {k: _reader("hyper" + v, engine, root) or _reader(v, engine, root) for k,v in (
        ("cpu", "strata-vision"), ("gpu", "strata-vision-cuda"))}

def configure(cfg, root, *, mmproj=None, mode=None, tokens=None, threads=None, explicit_reader=None):
    """Edit the run-owned config only. Preserve existing settings, not executable paths."""
    from gguf_reader import GGUFFile
    from hyper_model_import import first_shard
    cwd = Path(cfg["cwd"])
    def local(value):
        p = Path(value).expanduser()
        return Path(os.path.abspath(p if p.is_absolute() else cwd / p))
    old = cfg.get("vision") or {}
    if not isinstance(old, dict):
        raise ValueError("vision section must be an object")
    if mode == "off":
        if mmproj or explicit_reader or tokens or threads:
            raise ValueError("--vision-mode off conflicts with other vision arguments")
        cfg.pop("vision", None)
        return
    if not old and not mmproj:
        if mode or tokens or threads or explicit_reader:
            raise ValueError("Vision needs the matching local projector: pass --mmproj FILE.gguf")
        return
    if mmproj is None and not old.get("mmproj"):
        raise ValueError("Vision config has no mmproj; pass the matching local --mmproj")
    from strata_control import user_args
    args = user_args.merge(cfg["args"], user_args.capture(cfg))
    if "--model" not in args[:-1]:
        raise ValueError("Vision needs a native GGUF --model")
    model = first_shard(local(args[args.index("--model") + 1]))
    proj = (Path(mmproj).expanduser().resolve() if mmproj else local(old["mmproj"]))
    if not model.is_file() or not proj.is_file():
        raise ValueError("Vision text GGUF or mmproj is missing")
    if old.get("model") and mmproj is None and first_shard(local(old["model"])).resolve() != model.resolve():
        raise ValueError("Vision config references a different text GGUF; supply the matching --mmproj")
    m = GGUFFile(model).metadata
    p = GGUFFile(proj).metadata
    arch = m.get("general.architecture")
    projector = p.get("clip.projector_type") or p.get("clip.vision.projector_type")
    if p.get("general.architecture") != "clip" or p.get("clip.has_vision_encoder") is not True:
        raise ValueError("mmproj must be a GGUF CLIP container with an actual vision encoder")
    width, proj_width = m.get(f"{arch}.embedding_length"), p.get("clip.vision.projection_dim")
    if not isinstance(proj_width,int) or isinstance(proj_width,bool) or proj_width <= 0:
        raise ValueError("mmproj lacks a valid projection dimension")
    if isinstance(width,int) and width != proj_width:
        raise ValueError(f"mmproj output width {proj_width} does not match model width {width}")
    if arch == "nemochonk" and projector != "pixtral":
        raise ValueError("NemoChonk requires its matching Pixtral mmproj")
    if projector == "pixtral" and arch != "nemochonk":
        raise ValueError("This native build only exposes Pixtral image input for NemoChonk")
    if old.get('gpu') is not None and not isinstance(old['gpu'],bool):
        raise ValueError('vision.gpu must be a JSON boolean (true or false), not a device name or string')
    requested = mode or ("gpu" if old.get("gpu") else "cpu")
    if requested == "auto": # conservative RAM/VRAM policy; auto never allocates extra VRAM without request
        requested = "cpu"
    if requested == "gpu" and projector not in GPU_PROJECTORS:
        raise ValueError(f"{projector} has no GPU implementation in this build; use --vision-mode cpu")
    readers = available_readers(cfg["exe"], root)
    reader = Path(explicit_reader).expanduser().resolve() if explicit_reader else readers[requested]
    if explicit_reader:
        name=reader.name.lower().removesuffix('.exe')
        recognized={"strata-vision", "strata-vision-cuda", "hyperstrata-vision", "hyperstrata-vision-cuda"}
        allowed={"strata-vision", "hyperstrata-vision"} if requested=="cpu" else {"strata-vision-cuda", "hyperstrata-vision-cuda"}
        if name in recognized and name not in allowed:
            raise ValueError(f'{requested} mode requires its matching HyperStrata reader from this build; the other local reader was selected')
    if not reader or not reader.is_file() or (os.name!='nt' and not os.access(reader,os.X_OK)):
        raise ValueError(f"Local {requested} vision reader missing; build HyperStrata with vision or pass --vision-exe")
    vis = dict(old, exe=str(reader), model=str(model), mmproj=str(proj), gpu=(requested=="gpu"))
    if requested=="gpu" and readers["cpu"]:
        vis["cpu_exe"]=str(readers["cpu"])
    else:
        vis.pop("cpu_exe",None)
    if mode == "cpu" or (requested=="cpu" and old.get("gpu")):
        for k in ("elastic","elastic_mib","elastic_idle_s"):
            vis.pop(k,None)
    if tokens is not None:vis["max_tokens"]=tokens
    if threads is not None:vis["threads"]=threads
    if "max_tokens" not in vis:vis["max_tokens"]=300 if requested=="cpu" else 1024
    if requested=="cpu" and "threads" not in vis:vis["threads"]=max(1,min(16,(os.cpu_count() or 2)//2))
    cfg["vision"]=vis
    print(f"HyperStrata Vision: {projector} / {requested}, local reader; projector width {proj_width}",file=sys.stderr)
