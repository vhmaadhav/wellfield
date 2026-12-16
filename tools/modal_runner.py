"""Modal T4 / T4x2 runner for SGF on Nanbeige4.3-3B with persistent Volume caching and cost tracking.

Subcommands (via `modal run tools/modal_runner.py --cmd ...`):
  prep      CPU-only: download Nanbeige4.3-3B and pregenerate RULER samples onto Volume `sgf-nanbeige-cache`.
  profile   Run full pytest suite + sgf/profile_inference.py on T4:2 (or T4).
  ruler     Fan out RULER jobs in parallel across Modal T4 (or T4:2) workers and save outputs locally.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import modal

app = modal.App("sgf-nanbeige-overnight")
vol = modal.Volume.from_name("sgf-nanbeige-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel")
    .pip_install(
        "pytest",
        "transformers==5.20.2",
        "wonderwords",
        "sentencepiece",
        "tiktoken",
        "datasets",
        "huggingface_hub",
        extra_options="--break-system-packages",
    )
    .add_local_dir("sgf", "/root/sgf", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir("tests", "/root/tests", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir("tools", "/root/tools", ignore=["**/__pycache__/**", "**/*.pyc"])
)

VOL_DIR = "/vol"
MODEL_DIR = "/vol/nb43"
DATA_DIR = "/vol/ruler_data"
RUNS_DIR = "/vol/runs"

# Approximate Modal hourly rates (GPU + container CPU/RAM) for live budget tracking
RATE_CPU_HR = 0.12
RATE_T4_HR = 0.66
RATE_T4X2_HR = 1.25


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={VOL_DIR: vol},
    timeout=3600,
    retries=0,
)
def prep_cache_remote(specs_json: str) -> str:
    """CPU-only: download model once and pregenerate requested (lengths, tasks, n, seed) sample files."""
    import os
    import sys
    from huggingface_hub import snapshot_download

    os.chdir("/root")
    sys.path.insert(0, "/root")
    from sgf import run_ruler

    t0 = time.perf_counter()
    vol.reload()
    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        print("Downloading Nanbeige/Nanbeige4.3-3B to volume...", flush=True)
        snapshot_download(
            "Nanbeige/Nanbeige4.3-3B",
            local_dir=MODEL_DIR,
            allow_patterns=["*.json", "*.safetensors", "*.py", "tokenizer*", "*.model"],
        )
        vol.commit()
    else:
        print("Model already cached in volume.", flush=True)

    specs = json.loads(specs_json)
    summary = {}
    for sp in specs:
        lengths = [int(x) for x in sp["lengths"]]
        tasks = list(run_ruler.TASKS) if sp["tasks"] == "all" else list(sp["tasks"])
        n = int(sp["n"])
        seed = int(sp["seed"])
        t1 = time.perf_counter()
        counts = run_ruler.pregenerate(MODEL_DIR, DATA_DIR, lengths, tasks, n, seed)
        vol.commit()
        key = f"L={lengths}_n={n}_s={seed}"
        summary[key] = {"counts": counts, "seconds": round(time.perf_counter() - t1, 1)}
        print(f"Prepared {key}: {len(counts)} sets in {summary[key]['seconds']}s", flush=True)

    dt = time.perf_counter() - t0
    return json.dumps({
        "seconds": round(dt, 1),
        "est_usd": round(dt / 3600 * RATE_CPU_HR, 4),
        "summary": summary,
    }, indent=1)


@app.function(
    image=image,
    gpu="T4:2",
    cpu=4,
    memory=24576,
    volumes={VOL_DIR: vol},
    timeout=1800,
    retries=0,
)
def test_and_profile_remote(run_profile: bool = True) -> str:
    """Run full pytest (CPU + CUDA + TP2 tests) and comprehensive T4x2 profile."""
    import os
    import subprocess
    import sys
    import torch

    os.chdir("/root")
    sys.path.insert(0, "/root")
    vol.reload()

    t0 = time.perf_counter()
    env_info = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    print("ENV:", env_info, flush=True)

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        cwd="/root",
        env=dict(os.environ, OMP_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout, flush=True)
    test_ok = proc.returncode == 0

    prof = None
    prof_err = None
    if test_ok and run_profile:
        try:
            from sgf.profile_inference import profile
            prof = profile(MODEL_DIR, device="cuda:0")
        except Exception:
            import traceback
            prof_err = traceback.format_exc()
            print("PROFILE ERROR:", prof_err, flush=True)

    dt = time.perf_counter() - t0
    return json.dumps({
        "env": env_info,
        "test_rc": proc.returncode,
        "pytest_out": proc.stdout,
        "profile": prof,
        "profile_error": prof_err,
        "seconds": round(dt, 1),
        "est_usd": round(dt / 3600 * RATE_T4X2_HR, 4),
    }, indent=1, default=str)


def _exec_ruler_job(job_json: str, rate_hr: float) -> str:
    import os
    import subprocess
    import sys
    import torch

    os.chdir("/root")
    sys.path.insert(0, "/root")
    vol.reload()

    job = json.loads(job_json)
    run_name = job["run_name"]
    job_name = job["name"]
    out_dir = os.path.join(RUNS_DIR, run_name, "out")
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, f"{job_name}.jsonl")
    log_path = os.path.join(out_dir, f"{job_name}.log")

    cmd = [
        sys.executable, "-m", "sgf.run_ruler",
        "--model", MODEL_DIR,
        "--arm", job["arm"],
        "--lengths", str(job["lengths"]),
        "--tasks", str(job.get("tasks", "all")),
        "--n", str(job.get("n", 1)),
        "--devices", str(job.get("devices", "cuda:0")),
        "--dtype", str(job.get("dtype", "fp16")),
        "--data-dir", DATA_DIR,
        "--out", jsonl_path,
        "--budget-s", str(int(job.get("budget_s", 7200))),
        "--chunk", str(job.get("chunk", 512)),
        "--G", str(job.get("G", 1024)),
        "--W", str(job.get("W", 512)),
        "--B", str(job.get("B", 256)),
        "--S", str(job.get("S", 4096)),
        "--seed", str(job.get("seed", 42)),
        "--sink-filter", str(job.get("sink_filter", 1)),
    ] + [str(x) for x in job.get("extra", [])]

    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONPATH="/root", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd="/root", env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    vol.commit()

    jsonl_text = Path(jsonl_path).read_text(encoding="utf-8") if os.path.exists(jsonl_path) else ""
    summary_p = jsonl_path + ".summary.json"
    summary_text = Path(summary_p).read_text(encoding="utf-8") if os.path.exists(summary_p) else "{}"
    log_text = Path(log_path).read_text(encoding="utf-8", errors="replace") if os.path.exists(log_path) else ""

    return json.dumps({
        "name": job_name,
        "arm": job["arm"],
        "args": " ".join(cmd[3:]),
        "returncode": proc.returncode,
        "seconds": round(dt, 1),
        "est_usd": round(dt / 3600 * rate_hr, 4),
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "jsonl": jsonl_text,
        "summary": summary_text,
        "log": log_text,
    })


@app.function(
    image=image,
    gpu="T4",
    cpu=2,
    memory=24576,
    volumes={VOL_DIR: vol},
    timeout=10800,
    retries=0,
)
def run_ruler_t4(job_json: str) -> str:
    return _exec_ruler_job(job_json, RATE_T4_HR)


@app.function(
    image=image,
    gpu="T4:2",
    cpu=4,
    memory=32768,
    volumes={VOL_DIR: vol},
    timeout=10800,
    retries=0,
)
def run_ruler_t4x2(job_json: str) -> str:
    return _exec_ruler_job(job_json, RATE_T4X2_HR)


@app.local_entrypoint()
def main(
    cmd: str = "profile",
    plan: str = "",
    out_dir: str = "",
    run_profile: bool = True,
):
    if cmd == "prep":
        if plan.lstrip().startswith(("[", "{")):
            specs = json.loads(plan)
        else:
            specs = json.loads(Path(plan).read_text(encoding="utf-8"))
        res = json.loads(prep_cache_remote.remote(json.dumps(specs)))
        print(json.dumps(res, indent=2))
        if out_dir:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "prep.json").write_text(json.dumps(res, indent=1))
        return

    if cmd == "profile":
        res = json.loads(test_and_profile_remote.remote(run_profile=run_profile))
        print(f"test_rc={res['test_rc']} seconds={res['seconds']}s est_usd=${res['est_usd']}")
        if out_dir:
            p = Path(out_dir)
            (p / "out").mkdir(parents=True, exist_ok=True)
            (p / "out" / "pytest.log").write_text(res["pytest_out"])
            (p / "profile.json").write_text(json.dumps(res, indent=1))
        else:
            print(json.dumps(res.get("profile"), indent=2))
        return

    if cmd == "ruler":
        plan_obj = json.loads(Path(plan).read_text(encoding="utf-8"))
        run_name = plan_obj["run_name"]
        target = Path(out_dir) if out_dir else Path("results") / run_name
        (target / "out").mkdir(parents=True, exist_ok=True)
        jobs_1gpu, jobs_2gpu = [], []
        for idx, j in enumerate(plan_obj["jobs"]):
            item = dict(j)
            item["run_name"] = run_name
            item.setdefault("name", f"{j['arm']}_{idx}")
            for k in ("G", "W", "B", "S", "chunk", "seed", "sink_filter"):
                if k in plan_obj and k not in item:
                    item[k] = plan_obj[k]
            if j.get("gpus", 1) == 2 or "," in str(j.get("devices", "")):
                item.setdefault("devices", "cuda:0,cuda:1")
                jobs_2gpu.append(json.dumps(item))
            else:
                item.setdefault("devices", "cuda:0")
                jobs_1gpu.append(json.dumps(item))

        t_wall = time.perf_counter()
        handles = [run_ruler_t4.spawn(j) for j in jobs_1gpu] + [run_ruler_t4x2.spawn(j) for j in jobs_2gpu]
        results_raw = [h.get() for h in handles]

        total_usd = 0.0
        job_records = []
        for raw in results_raw:
            r = json.loads(raw)
            name = r["name"]
            total_usd += r["est_usd"]
            (target / "out" / f"{name}.jsonl").write_text(r["jsonl"], encoding="utf-8")
            (target / "out" / f"{name}.jsonl.summary.json").write_text(r["summary"], encoding="utf-8")
            (target / "out" / f"{name}.log").write_text(r["log"], encoding="utf-8")
            job_records.append({
                "name": name, "arm": r["arm"], "returncode": r["returncode"],
                "seconds": r["seconds"], "est_usd": r["est_usd"], "args": r["args"],
            })
            print(f"DONE {name}: rc={r['returncode']} in {r['seconds']}s (~${r['est_usd']})", flush=True)

        state = {
            "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "finished_s": round(time.perf_counter() - t_wall, 1),
            "est_total_usd": round(total_usd, 4),
            "plan": plan_obj,
            "stages": {
                "ruler": {
                    "status": "ok" if all(j["returncode"] == 0 for j in job_records) else "error",
                    "seconds": round(time.perf_counter() - t_wall, 1),
                    "result": job_records,
                }
            },
        }
        (target / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"SAVED {target} | wall={state['finished_s']}s | est_total_usd=${state['est_total_usd']:.4f}", flush=True)
        return

    raise ValueError(f"unknown cmd {cmd!r}")
