"""Render a Kaggle job into kaggle/build/<job>/ with the reference engine inlined (one self-contained script).

Placeholders in the job source (kaggle/<job>/<source>, see JOB_SOURCES):
    __INKLING_REF__  -> engine/ref/inkling_ref.py
    __QUANT__        -> engine/ref/quant.py
    __CU_SOURCE__    -> engine/kernels/nvfp4_moe.cu
    __LOWBIT__       -> engine/quant/lowbit.py
    __CPU_MOE_C__    -> engine/kernels/cpu_moe.c
    __KV_LATENT__    -> engine/kv/latent.py
    __INKLING_JAX__  -> engine/jax/inkling_jax.py
    __ENGINE_TGZ_B64__ -> base64 of a tar.gz of the engine sources (ENGINE_FILES: reference, runtime, hot-expert
                          plans, both kernels); the job unpacks it and imports `engine.*` unchanged
    __SGF_TGZ_B64__  -> base64 of a tar.gz of sgf/*.py (SGF_FILES); the job unpacks it and imports `sgf.*`
A placeholder the job source does not use is skipped; one it uses must occur exactly once. The sources go in raw
triple-quoted strings, so they must not contain ''' and must not end in a backslash.

Usage (from the repository root):
    python kaggle/render.py ink_kv_analysis
    KAGGLE_USER=<your kaggle username> python kaggle/render.py ink_kv_analysis   # kernel id under your account
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACEHOLDERS = {
    "__INKLING_REF__": "engine/ref/inkling_ref.py",
    "__QUANT__": "engine/ref/quant.py",
    "__CU_SOURCE__": "engine/kernels/nvfp4_moe.cu",
    "__LOWBIT__": "engine/quant/lowbit.py",
    "__CPU_MOE_C__": "engine/kernels/cpu_moe.c",
    "__KV_LATENT__": "engine/kv/latent.py",
    "__INKLING_JAX__": "engine/jax/inkling_jax.py",
}
# Job source file inside kaggle/<job>/ when it is not named <job>.py.
JOB_SOURCES = {"ink_moe_bench": "bench_template.py"}
ENGINE_TOKEN = "__ENGINE_TGZ_B64__"
ENGINE_FILES = ("engine/ref/inkling_ref.py", "engine/ref/quant.py", "engine/runtime/*.py", "engine/runtime/plans/*.json",
                "engine/kernels/*.cu", "engine/kernels/cpu_moe.c", "engine/kernels/cpu_moe_build.py")
SGF_TOKEN = "__SGF_TGZ_B64__"
SGF_FILES = ("sgf/*.py", "sgf/decode/*.py", "kernels/*.cu", "tests/test_*.py")  # kernels/*.cu: FastNB skinny GEMV source


def tgz_b64(patterns) -> str:
    """Deterministic tar.gz (sorted names, mtime 0, no owners) of the files matching `patterns`, base64-encoded."""
    import base64
    import glob
    import gzip
    import io
    import tarfile
    names = sorted({os.path.relpath(p, ROOT) for pat in patterns for p in glob.glob(os.path.join(ROOT, pat))})
    if not names:
        raise SystemExit(f"no files found for {tuple(patterns)}")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in names:
            data = open(os.path.join(ROOT, name), "rb").read()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tar.addfile(ti, io.BytesIO(data))
    return base64.b64encode(gzip.compress(raw.getvalue(), mtime=0)).decode("ascii")


def engine_tgz_b64() -> str:
    return tgz_b64(ENGINE_FILES)


def sgf_tgz_b64() -> str:
    return tgz_b64(SGF_FILES)


def render(job: str) -> str:
    src_dir = os.path.join(ROOT, "kaggle", job)
    src_name = JOB_SOURCES.get(job, f"{job}.py")
    code_file = os.path.join(src_dir, src_name)
    with open(code_file, encoding="utf-8") as fh:
        text = fh.read()
    for token, builder in ((ENGINE_TOKEN, engine_tgz_b64), (SGF_TOKEN, sgf_tgz_b64)):
        n_tok = text.count(token)
        if n_tok > 1:
            raise SystemExit(f"{code_file}: placeholder {token} occurs {n_tok} times, expected 1")
        if n_tok:
            text = text.replace(token, builder())
    for token, rel in PLACEHOLDERS.items():
        count = text.count(token)
        if count == 0:
            continue  # this job does not inline that file
        if count != 1:
            raise SystemExit(f"{code_file}: placeholder {token} occurs {count} times, expected 1")
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            payload = fh.read()
        if "'''" in payload or payload.endswith("\\"):
            raise SystemExit(f"{rel} cannot be embedded in a raw triple-quoted string")
        text = text.replace(token, payload)
    out_dir = os.path.join(ROOT, "kaggle", "build", job)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, src_name)
    with open(out_file, "w", encoding="utf-8") as fh:
        fh.write(text)
    meta = os.path.join(src_dir, "kernel-metadata.json")
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as fh:
            meta_d = json.load(fh)
        owner = os.environ.get("KAGGLE_USER")
        if owner:  # teammates push the same job under their own Kaggle account
            meta_d["id"] = owner + "/" + meta_d["id"].split("/", 1)[1]
            meta_d["kernel_sources"] = [owner + "/" + k.split("/", 1)[1] for k in meta_d.get("kernel_sources", [])]
        with open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
            json.dump(meta_d, fh, indent=2)
            fh.write("\n")
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", nargs="?", default="ink_kv_analysis")
    args = ap.parse_args()
    out = render(args.job)
    print(out)


if __name__ == "__main__":
    main()
