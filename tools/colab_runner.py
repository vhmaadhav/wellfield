"""Run SGF RULER / LongBench plans on a Google Colab T4 VM via `colab` CLI and always release the VM.

Usage:
  python3 tools/colab_runner.py --plan kaggle/plans/research_step3_dev_ablate.json \
      --out-dir results/colab_step3_dev --session sgf-dev-ablate --gpu T4
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REMOTE_SCRIPT = r'''
import gc, json, os, shutil, subprocess, sys, tarfile, time, traceback

t_start = time.time()
os.makedirs("/content/work", exist_ok=True)
with tarfile.open("/content/payload.tar.gz", "r:gz") as tf:
    tf.extractall("/content/work")

SRC = "/content/work"
OUT = "/content/work/out"
os.makedirs(OUT, exist_ok=True)
MODEL_DIR = "/tmp/nb43"
DATA_DIR = "/tmp/ruler_data"
os.chdir(SRC)
sys.path.insert(0, SRC)

with open("/content/work/plan.json", encoding="utf-8") as fh:
    PLAN = json.load(fh)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - t_start:7.1f}s] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "colab_run.log"), "a", encoding="utf-8") as lf:
        lf.write(line + "\n")

import torch
env = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpus": [f"{torch.cuda.get_device_name(i)} {torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB"
             for i in range(torch.cuda.device_count())],
}
log(f"env: {json.dumps(env)}")

# Install minimal missing deps
need = []
for pkg in ("wonderwords", "huggingface_hub"):
    try:
        __import__(pkg)
    except ImportError:
        need.append(pkg)
if need:
    log(f"installing {need}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + need, check=True)

STATE = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "env": env, "plan": PLAN, "stages": {}}

if "test" in PLAN.get("stages", []):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=SRC,
                       env=dict(os.environ, PYTHONPATH=SRC, OMP_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    open(os.path.join(OUT, "pytest.log"), "w").write(p.stdout)
    log(f"pytest rc={p.returncode} ({time.time() - t0:.1f}s):\n{p.stdout[-800:]}")
    STATE["stages"]["test"] = {"status": "ok" if p.returncode == 0 else "error", "rc": p.returncode,
                               "seconds": round(time.time() - t0, 1)}
    if p.returncode != 0:
        open("/content/work/state.json", "w").write(json.dumps(STATE, indent=1))
        raise SystemExit(p.returncode)

# Download model once
repo_id = PLAN.get("model_repo", "Nanbeige/Nanbeige4.3-3B")
if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
    t0 = time.time()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id, local_dir=MODEL_DIR,
                      allow_patterns=["*.json", "*.safetensors", "*.py", "tokenizer*", "*.model"])
    log(f"downloaded {repo_id} in {time.time() - t0:.1f}s")

# Pre-generate all required RULER + LongBench datasets
from sgf import run_ruler
jobs = PLAN.get("ruler_jobs", [])
seed_default = int(PLAN.get("seed", 42))
chunk_default = int(PLAN.get("chunk", 512))
sink_default = int(PLAN.get("sink_filter", 1))
want = {}
lb_tasks = set()
for j in jobs:
    if j.get("bench") == "mechanisms":
        continue
    if j.get("bench") == "longbench":
        ts = ("passage_count", "gov_report") if j.get("tasks", "all") == "all" else j["tasks"].split(",")
        lb_tasks.update(t.strip() for t in ts if t.strip())
    else:
        ts = run_ruler.TASKS if j.get("tasks", "all") == "all" else j["tasks"].split(",")
        sd = int(j.get("seed", seed_default))
        for x in str(j["lengths"]).split(","):
            want.setdefault((int(x), int(j["n"]), sd), set()).update(ts)
for (L, n, sd), ts in sorted(want.items()):
    t0 = time.time()
    tasks_ordered = [x for x in run_ruler.TASKS if x in ts]
    run_ruler.pregenerate(MODEL_DIR, DATA_DIR, [L], tasks_ordered, n, sd)
    log(f"data L={L} n={n} seed={sd} ({len(tasks_ordered)} tasks) in {time.time() - t0:.1f}s")
if lb_tasks:
    from sgf import longbench
    t0 = time.time()
    longbench.ensure_longbench(DATA_DIR, sorted(lb_tasks))
    log(f"data longbench ({sorted(lb_tasks)}) in {time.time() - t0:.1f}s")

# Run all jobs sequentially on cuda:0 (single-GPU Colab VM)
budget_s = float(PLAN.get("budget_h", 3.0)) * 3600.0
t_end = t_start + budget_s
records = []
for idx, j in enumerate(jobs):
    rem = max(60.0, t_end - time.time())
    name = j.get("name") or f"{j['arm']}_{idx}"
    chunk = int(j.get("chunk", chunk_default))
    if j.get("bench") == "mechanisms":
        cmd = [
            sys.executable, "-m", "sgf.mechanisms", "--exp", str(j["exp"]),
            "--model", MODEL_DIR, "--backend", str(j.get("backend", "nb")),
            "--device", "cuda:0", "--data-dir", DATA_DIR,
            "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(rem)),
            "--n", str(j.get("n", 10)),
        ] + list(j.get("extra", []))
    elif j.get("bench") == "longbench":
        cmd = [
            sys.executable, "-m", "sgf.longbench", "--model", MODEL_DIR, "--arm", j["arm"],
            "--tasks", j.get("tasks", "passage_count,gov_report"),
            "--split", str(j.get("split", "test")), "--n", str(j["n"]),
            "--devices", "cuda:0", "--dtype", "fp16", "--data-dir", DATA_DIR,
            "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(rem)),
            "--chunk", str(chunk), "--G", str(PLAN["G"]), "--W", str(PLAN["W"]),
            "--B", str(PLAN["B"]), "--S", str(PLAN["S"]), "--sink-filter", str(sink_default),
        ] + list(j.get("extra", []))
    else:
        sd = int(j.get("seed", seed_default))
        cmd = [
            sys.executable, "-m", "sgf.run_ruler", "--model", MODEL_DIR, "--arm", j["arm"],
            "--lengths", str(j["lengths"]), "--tasks", j.get("tasks", "all"), "--n", str(j["n"]),
            "--devices", "cuda:0", "--dtype", "fp16", "--data-dir", DATA_DIR,
            "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(rem)),
            "--chunk", str(chunk), "--G", str(PLAN["G"]), "--W", str(PLAN["W"]),
            "--B", str(PLAN["B"]), "--S", str(PLAN["S"]), "--seed", str(sd),
            "--sink-filter", str(sink_default),
        ] + list(j.get("extra", []))
    log(f"launch {name}: {' '.join(cmd[3:])}")
    t0 = time.time()
    log_p = os.path.join(OUT, name + ".log")
    with open(log_p, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=SRC,
                              env=dict(os.environ, PYTHONPATH=SRC, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"),
                              stdout=lf, stderr=subprocess.STDOUT)
    dt = round(time.time() - t0, 1)
    rec = {"name": name, "arm": j["arm"], "returncode": proc.returncode, "seconds": dt, "args": " ".join(cmd[3:])}
    records.append(rec)
    log(f"done {name}: rc={proc.returncode} in {dt}s")
    gc.collect()
    torch.cuda.empty_cache()

STATE["finished_s"] = round(time.time() - t_start, 1)
STATE["stages"]["ruler"] = {
    "status": "ok" if all(r["returncode"] == 0 for r in records) else "error",
    "seconds": STATE["finished_s"],
    "result": records,
}
with open("/content/work/state.json", "w", encoding="utf-8") as fh:
    json.dump(STATE, fh, indent=1)

with tarfile.open("/content/out_bundle.tar.gz", "w:gz") as tf:
    tf.add("/content/work/state.json", arcname="state.json")
    tf.add(OUT, arcname="out")
log(f"ALL DONE in {STATE['finished_s']}s -> /content/out_bundle.tar.gz")
'''


def _pack_payload(plan_path: Path, out_tgz: Path) -> None:
    patterns = ("sgf/*.py", "sgf/decode/*.py", "kernels/*.cu", "tests/test_*.py", "tools/audit_run.py")
    files = sorted({os.path.relpath(p, ROOT) for pat in patterns for p in glob.glob(str(ROOT / pat))})
    with tarfile.open(out_tgz, "w:gz") as tf:
        for rel in files:
            tf.add(ROOT / rel, arcname=rel)
        tf.add(plan_path, arcname="plan.json")


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--high-mem", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tgz = Path(td) / "payload.tar.gz"
        script_p = Path(td) / "remote_run.py"
        _pack_payload(args.plan, tgz)
        script_p.write_text(REMOTE_SCRIPT, encoding="utf-8")

        new_cmd = ["colab", "new", "-s", args.session, "--gpu", args.gpu]
        if args.high_mem:
            new_cmd.append("--high-mem")
        _run(new_cmd)
        try:
            _run(["colab", "upload", "-s", args.session, str(tgz), "/content/payload.tar.gz"])
            exec_res = _run(["colab", "exec", "-s", args.session, "--timeout", "0", "-f", str(script_p)], check=False)
            out_bundle = args.out_dir / "out_bundle.tar.gz"
            dl = _run(["colab", "download", "-s", args.session, "/content/out_bundle.tar.gz", str(out_bundle)], check=False)
            if dl.returncode == 0 and out_bundle.exists():
                with tarfile.open(out_bundle, "r:gz") as tf:
                    tf.extractall(args.out_dir)
                out_bundle.unlink()
                print(f"SAVED results to {args.out_dir}", flush=True)
            else:
                print(f"WARNING: download failed (rc={dl.returncode})", flush=True)
            if exec_res.returncode != 0:
                sys.exit(exec_res.returncode)
        finally:
            _run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
