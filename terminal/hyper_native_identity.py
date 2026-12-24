"""Bind a HyperStrata source release to the selected native artifact.

The install receipt proves which binary bytes the builder installed. The native
no-model handshake and INFO marker are independent executable-side checks.
Neither executes an inference, benchmark, model load or GPU calibration.
Legacy upstream baselines must remain exempt from this HyperStrata-only check.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PERF_SCHEMA = 110
RECEIPT_SCHEMA = 'hyperstrata-native-build-v1'
PROBE_SCHEMA = 'hyperstrata.native.build.v1'
PERF400_ABI=20


def product_version():
    return (ROOT/'HYPERSTRATA_VERSION').read_text(encoding='ascii').strip()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def verify_receipt(exe, *, required=False):
    """Verify installed receipt without launching the native binary."""
    exe=Path(exe).resolve()
    receipt=exe.parent/'BUILD.json'
    if not receipt.is_file():
        if required:
            raise ValueError(f'Native install has no HyperStrata build receipt: {exe}. Rebuild with BUILD-HYPERSTRATA.bat or explicitly select a current direct-CMake binary with --exe.')
        return None
    try:
        record=json.loads(receipt.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError) as e:
        raise ValueError(f'Invalid native build receipt: {receipt}') from e
    if not isinstance(record,dict) or record.get('schema')!=RECEIPT_SCHEMA:
        if required:
            raise ValueError(f'Native install receipt predates this source release: {receipt}. Rebuild HyperStrata.')
        # Explicit direct-CMake may share the old upstream BUILD.json; the
        # intrinsic preflight still must pass. Never treat it as our receipt.
        return None
    if record.get('product_version')!=product_version():
        raise ValueError(f'Native install is from {record.get("product_version")!r}, but source release is {product_version()!r}. Rebuild HyperStrata; selected {exe}.')
    manifest=ROOT/'HYPERSTRATA_SOURCE_SHA256.txt'
    digest=sha256(manifest) if manifest.is_file() else None
    if record.get('source_manifest_sha256')!=digest:
        raise ValueError(f'Native install belongs to a different source manifest: {exe}. Rebuild this checkout.')
    files=record.get('files')
    if not isinstance(files,dict) or files.get(exe.name)!=sha256(exe):
        raise ValueError(f'Native executable does not match the successful build receipt: {exe}. Rebuild; do not benchmark this file.')
    return {'receipt':str(receipt),'sha256':files[exe.name],'product_version':record['product_version']}


def require_native_build_info(info):
    """Verify the actual loaded engine INFO (not a file or Python version)."""
    if (not isinstance(info,dict) or type(info.get('hyper_perf_schema')) is not int or
        info['hyper_perf_schema']!=PERF_SCHEMA or info.get('hyper_product_version')!=product_version() or
        type(info.get('perf400_abi')) is not int or info['perf400_abi']!=PERF400_ABI):
        raise ValueError(f'Native INFO does not report HyperStrata {product_version()} PERF schema {PERF_SCHEMA}; stale/wrong binary. Rebuild and select the actual linked executable before measuring.')
    return {'product_version':info['hyper_product_version'],'perf_schema':info['hyper_perf_schema'],'perf400_abi':info['perf400_abi']}


def executable_build_info(exe, *, lib_dirs=(), env=None):
    """Execute only the stand-alone, no-model build identity command.

    This is called by the user-run launch/matrix, not during cloud source review.
    PATH changes are confined to the child to find already installed DLLs.
    """
    exe=Path(exe).resolve()
    child=dict(os.environ if env is None else env)
    # The identity process doesn't need the customer's API tokens.
    for key in list(child):
        if key.upper() in {'STRATA_API_KEY','STRATA_TELEMETRY_KEY','HYPERSTRATA_API_KEY','OPENAI_API_KEY','ANTHROPIC_API_KEY','ANTHROPIC_AUTH_TOKEN','STRATA_OWNER_ATTEST_KEY'}:
            child.pop(key,None)
    if os.name=='nt':
        toolkit=child.get('CUDA_PATH','').strip('"')
        paths=[str(exe.parent),*(str(p) for p in lib_dirs)]
        if toolkit:
            paths.extend(str(p) for p in (Path(toolkit)/'bin'/'x64',Path(toolkit)/'bin') if p.is_dir())
        child['PATH']=os.pathsep.join([*dict.fromkeys(paths),child.get('PATH','')])
    try:
        r=subprocess.run([str(exe),'--hyper-build-info'],cwd=exe.parent,env=child,
                         stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15,check=False)
        if r.returncode or len(r.stdout)>4096:
            raise ValueError('native build identity command failed or used an unsupported protocol')
        record=json.loads(r.stdout.decode('utf-8'))
        if not isinstance(record,dict) or record.get('schema')!=PROBE_SCHEMA:
            raise ValueError('native build identity schema unavailable')
        require_native_build_info({'hyper_product_version':record.get('product_version'),'hyper_perf_schema':record.get('hyper_perf_schema'),'perf400_abi':record.get('perf400_abi')})
        manifest=ROOT/'HYPERSTRATA_SOURCE_SHA256.txt'
        if record.get('perf400_abi')!=PERF400_ABI or record.get('source_manifest_sha256')!=(sha256(manifest) if manifest.is_file() else ''):
            raise ValueError('native ABI/source manifest differs from this release')
    except (ValueError,OSError,UnicodeError,subprocess.TimeoutExpired) as e:
        # Do not echo arbitrary subprocess output, inherited environment or keys.
        raise ValueError(f'Could not verify native build identity of {exe}. Build this HyperStrata release; if DLL loading fails, use the existing CUDA toolkit/lib_dirs. No model started.') from e
    return record
