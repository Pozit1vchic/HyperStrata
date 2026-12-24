"""Offline import of supported local HF SafeTensors into native GGUF.
The existing, licensed vendored converter supplies architecture-specific tensor
mapping, tokenization and metadata. No extra inference runtime is introduced.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import re

# These have both a vendored converter and the native Poly model adapter.
# We specifically exclude unreviewed dynamic-code and pickle loading paths.
SUPPORTED = {
    "Qwen3_5MoeForCausalLM": ("qwen35moe",False),
    "Qwen3_5MoeForConditionalGeneration": ("qwen35moe",True),
    # Header + actual mappings live in the bundled converter. A converted GGUF
    # still has to pass the runtime's geometry/tensor/operation gates.
    "LlamaForCausalLM": ("llama",False),
    "Qwen2ForCausalLM": ("qwen2",False),
    "Qwen3ForCausalLM": ("qwen3",False),
    "Qwen3MoeForCausalLM": ("qwen3moe",False),
    "MixtralForCausalLM": ("llama",False),
    "GemmaForCausalLM": ("gemma",False),
    "LagunaForCausalLM": ("laguna",False),
    "Lfm2MoeForCausalLM": ("lfm2moe",False),
    "DeepseekV4ForCausalLM": ("deepseek4",False),
    "Qwen4ExpForCausalLM": ("qwen4exp",False),
    "Qwen4ExpForConditionalGeneration": ("qwen4exp",True),
    "Gemma4ForCausalLM": ("gemma4",False),
    "Gemma4ForConditionalGeneration": ("gemma4",True),
}

def _converter_command(vendor,converter):
    # The portable embedded Python intentionally ignores PYTHONPATH and does
    # not bundle Torch. Never pip-install into it or assume it can import ML
    # modules. A user-selected *full* conversion venv lives separately.
    var=os.environ.get("HYPERSTRATA_IMPORT_PYTHON")
    python=Path(var).expanduser() if var else Path(sys.executable)
    if not python.is_absolute() or not python.is_file():
        raise ValueError("HYPERSTRATA_IMPORT_PYTHON must be an absolute path to the full conversion venv interpreter")
    if not var and os.name=="nt" and list(python.parent.glob("python*._pth")):
        raise ValueError("portable Python does not include Torch/Transformers. Use ready GGUF, or set HYPERSTRATA_IMPORT_PYTHON to a separate full venv; see MODEL-LOADER-RU.md")
    return [str(python),"-I","-B","-c",
            "import sys,runpy,importlib.util; from pathlib import Path; "
            "vendor,script=sys.argv[1:3]; sys.path[:0]=[vendor,str(Path(script).parent)]; "
            "missing=[m for m in ('torch','transformers','safetensors','numpy','yaml','tqdm') if importlib.util.find_spec(m) is None]; "
            "missing and sys.exit('HyperStrata import-hf: missing '+', '.join(missing)+'; select a prepared full venv via HYPERSTRATA_IMPORT_PYTHON. No packages installed.'); "
            "sys.argv=sys.argv[2:]; runpy.run_path(script,run_name='__main__')",str(vendor),str(converter)]

def first_shard(path):
    path=Path(os.path.abspath(Path(path).expanduser()))
    match=re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf",path.name,re.I)
    if not match:
        return path
    prefix,index,count=match.groups()
    if not 1<=int(index)<=int(count) or int(count)>10000:raise ValueError("invalid GGUF shard numbering")
    paths=[path.with_name(f"{prefix}-{i:05d}-of-{count}.gguf") for i in range(1,int(count)+1)]
    for p in paths:
        if not p.is_file():raise ValueError(f"GGUF shard missing: {p.name}")
    return paths[0]

def import_model(model,output,root,*,outtype="bf16",mmproj=False,split_max_size=None):
    """Output must be a new directory. No source modification, no automatic downloads."""
    from gguf_reader import GGUFFile
    from hyper_loader import _json, _resolve, inspect_model
    logical,store=_resolve(model)
    source=logical.resolve()
    target=Path(output).resolve()
    if not source.is_dir():raise ValueError("SafeTensors import requires a local HF model directory with config and tokenizer")
    if target==source or source in target.parents or target in source.parents:
        raise ValueError("import output must be outside the source model directory")
    if store and any(not f.resolve().is_relative_to(store) for f in source.rglob("*") if f.is_symlink()):
        raise ValueError("cached snapshot contains a reference outside its repository")
    for item in ("config.json","tokenizer_config.json"):
        if not (source/item).is_file():raise ValueError(f"missing {item}")
    config=_json(source/"config.json",8<<20)
    tokenizer_config=_json(source/"tokenizer_config.json",8<<20)
    if any(source.glob("*.py")):
        raise ValueError("import refuses repositories containing custom Python; supply a data-only snapshot")
    subconfig=config.get("text_config")
    if config.get("quantization_config") or (isinstance(subconfig,dict) and subconfig.get("quantization_config")):
        raise ValueError("prequantized SafeTensors are inspection-only: refusing implicit wholesale dequantization")
    if config.get("auto_map") or tokenizer_config.get("auto_map") or (isinstance(subconfig,dict) and subconfig.get("auto_map")):
        raise ValueError("dynamic/remote model or tokenizer code is not allowed for offline import")
    archs=config.get("architectures")
    if not isinstance(archs,list) or len(archs)!=1 or not isinstance(archs[0],str) or archs[0] not in SUPPORTED:
        raise ValueError("no reviewed native SafeTensors conversion for this architecture; use a compatible GGUF")
    arch,has_vision=SUPPORTED[archs[0]]
    if mmproj and not has_vision:raise ValueError("this source declaration is not multimodal")
    shards=list(source.glob("*.safetensors"))
    if not shards:raise ValueError("no local .safetensors shards present")
    if any(source.glob("*.bin")) or any(source.glob("*.pt")) or any(source.glob("*.pth")):
        raise ValueError("do not mix pickle weights with SafeTensors in an import directory")
    index=source/"model.safetensors.index.json"
    if not index.is_file() and len(shards)!=1: raise ValueError("sharded SafeTensors needs model.safetensors.index.json")
    # Preflight the exact indexed tensors before handing a directory to the
    # converter. Its directory scanner must see precisely those same shards.
    inventory=inspect_model(index if index.is_file() else shards[0])
    if set(inventory["shards"])!={str(f) for f in shards}:
        raise ValueError("extra SafeTensors file not in the index; isolate the model into a single directory")
    if set(inventory["tensor_types"])-{"F16","BF16","F32","F64","I64","I32","BOOL"}:
        raise ValueError("source contains packed or low-precision tensor storage: no implicit requantization path")
    vendor=root/"engine"/"third_party"/"strata-gguf-py"
    converter=vendor/"converter"/"convert_hf_to_gguf.py"
    if not converter.is_file():raise ValueError("explicit SafeTensors conversion needs the full HyperStrata source package and converter dependencies")
    if outtype not in ("f32","f16","bf16","q8_0"):
        raise ValueError("unsupported explicit import precision")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",
             PYTHONPATH=str(vendor),PYTHONDONTWRITEBYTECODE="1")
    env["HYPERSTRATA_DATA_ONLY_IMPORT"]="1"
    env["NO_LOCAL_GGUF"]="1" # pin bundled gguf from PYTHONPATH instead of absent upstream directory
    if split_max_size and not re.fullmatch(r"[1-9][0-9]*[KMG]?",split_max_size):raise ValueError("invalid --split-max-size")
    command=_converter_command(vendor,converter)
    target.mkdir(parents=False,exist_ok=False)
    args=[*command,str(source),"--outfile",str(target/"model.gguf"),"--outtype",outtype]
    if split_max_size:
        args+=["--split-max-size",split_max_size]
    else:args+=["--use-temp-file"]
    subprocess.run(args,cwd=target,env=env,check=True)
    candidates=sorted(target.glob("model*.gguf"))
    if not candidates:raise RuntimeError("converter produced no GGUF")
    first=first_shard(candidates[0])
    result=inspect_model(first)
    if result["architecture"]!=arch:raise RuntimeError("converted GGUF architecture differs from native adapter")
    report={"model":str(first),"architecture":arch,"outtype":outtype,"source_kind":"local_safetensors",
            "qualification":"header only; native inference not validated"}
    if mmproj:
        projector=target/"mmproj.gguf"
        subprocess.run([*command,str(source),"--mmproj","--outfile",str(projector),"--outtype","f16","--use-temp-file"],
                       cwd=target,env=env,check=True)
        meta=GGUFFile(projector).metadata
        if meta.get("general.architecture")!="clip" or not meta.get("clip.has_vision_encoder"):
            raise RuntimeError("conversion did not yield a compatible image projector container")
        report["mmproj"]=str(projector)
    (target/"hyper-import.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
