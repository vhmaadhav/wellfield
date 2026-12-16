"""Pre-flight checks for a Kaggle job directory before `kaggle kernels push` (queue waits are long: a job must work
on the first try). Static only: nothing is executed, no weights are loaded, so it is safe on the 16 GB Mac.

Usage (repository root):  python3 tools/kaggle_preflight.py kaggle/build/ink_lowbit_calib [more dirs ...]
Exit code 0 = no FAIL (WARNs are printed but allowed), 1 = at least one FAIL.

Checks
  metadata : required keys, owner <teammate>, private, code_file exists, accelerator flags consistent with
             machine_shape (GPU: NvidiaTeslaT4, TPU: TpuV5E8), internet on when the script downloads anything.
  script   : py_compile; ruff undefined-name / syntax checks (F821/F822/F823/E9) when ruff is installed;
             excepthook -> os._exit(1) in the first lines and os._exit(0) as the last statement; no unrendered
             render.py placeholders; wall budget (BUDGET_S) under the platform limit with >= 30 min margin;
             results written more than once (incremental saves); known gated datasets only with a fallback.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

OWNER = os.environ.get("KAGGLE_USER") or "your-kaggle-user"  # set KAGGLE_USER to your Kaggle account
SHAPES = {"gpu": {"NvidiaTeslaT4"}, "tpu": {"TpuV5E8"}}
LIMIT_H = {"gpu": 12.0, "tpu": 9.0, "cpu": 12.0}  # Kaggle session limits (CPU: no accelerator, machine_shape "")
MARGIN_S = 1800
PLACEHOLDERS = ("__INKLING_REF__", "__QUANT__", "__CU_SOURCE__", "__LOWBIT__", "__CPU_MOE_C__",
                "__KV_LATENT__", "__INKLING_JAX__", "__ENGINE_TGZ_B64__", "__SGF_TGZ_B64__")
GATED = ("bigcode/the-stack-smol", "bigcode/the-stack", "meta-llama/")
DOWNLOAD_HINTS = ("hf_hub_download", "snapshot_download", "load_dataset", "pip install", "git clone",
                  "urllib.request", "requests.get", "wget ", "curl ")
RUFF = shutil.which("ruff") or os.path.expanduser("~/.local/bin/ruff")


def check(job_dir: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    fail = lambda m: out.append(("FAIL", m))  # noqa: E731
    warn = lambda m: out.append(("WARN", m))  # noqa: E731
    ok = lambda m: out.append(("ok", m))  # noqa: E731

    meta_p = os.path.join(job_dir, "kernel-metadata.json")
    if not os.path.isfile(meta_p):
        fail("kernel-metadata.json missing")
        return out
    try:
        meta = json.load(open(meta_p))
    except Exception as e:  # noqa: BLE001
        fail(f"kernel-metadata.json unreadable: {e}")
        return out

    for k in ("id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_tpu",
              "enable_internet", "machine_shape"):
        if k not in meta:
            fail(f"metadata key missing: {k}")
    kid = str(meta.get("id", ""))
    if not kid.startswith(OWNER + "/"):
        fail(f"id {kid!r} is not under {OWNER}/")
    if str(meta.get("is_private")).lower() != "true":
        fail("is_private must be true")
    truthy = lambda v: str(v).lower() == "true"  # noqa: E731
    gpu, tpu = truthy(meta.get("enable_gpu")), truthy(meta.get("enable_tpu"))
    shape = meta.get("machine_shape", "")
    if gpu and tpu:
        fail("enable_gpu and enable_tpu are both true")
    acc = "gpu" if gpu else "tpu" if tpu else None
    if acc is None:
        # CPU-only job: no GPU/TPU queue. machine_shape must be empty or absent; anything else is only a warning.
        if shape in ("", None):
            warn("no accelerator enabled: CPU session (machine_shape empty, no GPU/TPU queue)")
        else:
            warn(f"CPU session but machine_shape {shape!r} is set; Kaggle ignores it for CPU, set it to \"\"")
    elif shape not in SHAPES[acc]:
        fail(f"machine_shape {shape!r} not in known-good {sorted(SHAPES[acc])} for {acc}")
    else:
        ok(f"{acc} session, machine_shape {shape}")

    code_p = os.path.join(job_dir, str(meta.get("code_file", "")))
    if not os.path.isfile(code_p):
        fail(f"code_file {meta.get('code_file')!r} not found in {job_dir}")
        return out
    src = open(code_p, encoding="utf-8").read()

    try:
        compile(src, code_p, "exec")
        ok("compiles")
    except SyntaxError as e:
        fail(f"compile: {e}"[:300])

    if os.path.exists(RUFF):
        r = subprocess.run([RUFF, "check", "--no-cache", "--isolated", "--select", "F821,F822,F823,E9",
                            "--output-format", "concise", code_p], capture_output=True, text=True)
        issues = [ln for ln in r.stdout.splitlines() if re.search(r":\d+:\d+:", ln)]
        # ruff reports names used inside a lambda and `del`-ed later in the same scope as F821 (false positive).
        deleted = set()
        for m_del in re.finditer(r"^\s*del\s+([\w\s,]+)$", src, re.M):
            deleted.update(n.strip() for n in m_del.group(1).split(","))
        real = []
        for ln in issues:
            nm = re.search(r"Undefined name `(\w+)`", ln)
            if nm and nm.group(1) in deleted:
                continue
            real.append(ln)
        if len(real) < len(issues):
            warn(f"ruff: {len(issues) - len(real)} F821 on names del-ed later (lambda false positive), ignored")
        for ln in real[:15]:
            fail("ruff " + ln.split(code_p)[-1].lstrip(":"))
        if not real:
            ok("ruff: no undefined names / syntax errors")
    else:
        warn("ruff not installed (uv tool install ruff) — undefined-name check skipped")

    head = "\n".join(src.splitlines()[:12])
    if "excepthook" in head and "_exit(1)" in head:
        ok("excepthook -> os._exit(1) header")
    else:
        fail("missing excepthook -> os._exit(1) in the first 12 lines")
    code_lines = [ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if code_lines and re.search(r"_exit\(0\)\s*$", code_lines[-1]):
        ok("os._exit(0) footer")
    else:
        fail("last statement is not os._exit(0)")

    left = [p for p in PLACEHOLDERS if p in src]
    if left:
        fail(f"unrendered placeholders {left} — push kaggle/build/<job>, run kaggle/render.py first")

    m = re.search(r"^BUDGET_S\s*=\s*([0-9.\s*+()]+)$", src, re.M)
    lim_key = acc or "cpu"
    if m:
        budget = float(eval(m.group(1), {"__builtins__": {}}))  # digits and * + ( ) only
        limit = LIMIT_H[lim_key] * 3600
        if budget > limit - MARGIN_S:
            fail(f"BUDGET_S {budget / 3600:.2f} h too close to the {lim_key} limit {LIMIT_H[lim_key]} h")
        else:
            ok(f"budget {budget / 3600:.2f} h < {lim_key} limit {LIMIT_H[lim_key]} h")
    else:
        warn("no BUDGET_S constant found — make sure the job stops before the session limit")

    n_saves = len(re.findall(r"\bsave\(\)|json\.dump\(", src))
    if n_saves >= 3:
        ok(f"incremental result writes ({n_saves} call sites)")
    else:
        warn(f"only {n_saves} result-write call sites — a kill late in the run may lose everything")

    for g in GATED:
        for m_g in re.finditer(r"load_dataset\(\s*[\"']" + re.escape(g), src):
            after = src[m_g.end():m_g.end() + 1500]
            fallback = re.search(r"except|codeparrot", after)
            (warn if fallback else fail)(f"gated dataset {g!r} loaded at char {m_g.start()} "
                                         f"{'(has a fallback)' if fallback else 'with NO fallback'}")
            break

    downloads = [h for h in DOWNLOAD_HINTS if h in src]
    if downloads and not truthy(meta.get("enable_internet")):
        fail(f"script downloads ({downloads[:3]}) but enable_internet is false")
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    bad = 0
    for d in argv:
        res = check(d)
        nf = sum(1 for s, _ in res if s == "FAIL")
        bad += nf
        print(f"== {d}: {'PASS' if nf == 0 else f'{nf} FAIL'}")
        for s, m in res:
            print(f"  [{s}] {m}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
