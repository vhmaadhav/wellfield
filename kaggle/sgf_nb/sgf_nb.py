import sys as _sys0, os as _os0, traceback as _tb0
def _hard_exit_on_error(et, ev, tb):  # worker threads can keep a finished kernel alive: always hard-exit
    _tb0.print_exception(et, ev, tb); _sys0.stdout.flush(); _sys0.stderr.flush(); _os0._exit(1)
_sys0.excepthook = _hard_exit_on_error

# sgf_nb.py: Kaggle script job (2x T4, internet on). SGF-style cache on Nanbeige4.3-3B using our own forward
# (sgf/nb_model.py). Stages: env -> src (unpack sgf/*.py) -> deps -> download -> data (RULER samples cached once)
#   -> parity (4 texts x 512 tokens vs the HF fp32 reference; fp32 and fp16 on 2 GPUs; chunked FullKV vs SGFField
#   check; tokenizer fast vs slow) -> ruler (sgf/run_ruler.py arms, per PLAN) -> summary.
# Edit PLAN before each push. Rendered by kaggle/render.py: _SGF_TGZ_B64 below becomes the sgf/*.py sources.

import base64
import gc
import importlib.metadata
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

import torch

PLAN = {"stages": ["parity", "ruler"],
        "ruler_jobs": [
            {"arm": "sgf", "devices": "cuda:0", "lengths": "4096,8192,16384,32768", "n": 5},
            {"arm": "stream", "devices": "cuda:1", "lengths": "4096,8192,16384,32768", "n": 5},
            {"after": "parallel", "arm": "full", "devices": "cuda:0,cuda:1", "lengths": "4096,8192,16384,32768",
             "n": 5}],
        "budget_h": 8.0, "G": 1024, "W": 512, "B": 256, "S": 4096,
        "decode_bench": {"ctx": 8192, "new": 256, "quant": "fp16,int8", "graph": "0,1", "prompt": "random",
                         "timeout_h": 1.0}}  # used only when "decode_bench" is in stages
# optional PLAN keys with defaults: "chunk" 512, "sink_filter" 1, "seed" 42, per-job "tasks" "all"

if PLAN["budget_h"] > 11.0:
    raise RuntimeError("PLAN budget_h must stay under the 12 h GPU session limit")
T0 = time.time()
BUDGET_S = 3600.0 * PLAN["budget_h"]
DEADLINE = T0 + BUDGET_S
RESERVE_S = 1200.0  # every ruler process is told to end this long before the budget (plus a 5 min kill grace)
GRACE_S = 300.0
BASE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("sgf_nb_out")
OUT = os.path.join(BASE, "out")
STATE_PATH = os.path.join(BASE, "state.json")
LOGFILE = os.path.join(OUT, "sgf_nb.log")
SRC = os.path.join(BASE, "src")
MODEL_DIR = "/tmp/nb43"
DATA_DIR = "/tmp/ruler_data"
PARITY_DIR = "/tmp/sgf_parity"
REPO_ID = "Nanbeige/Nanbeige4.3-3B"
DEPS = ["wonderwords"]  # pip packages sgf/ruler_gen.py needs (keep in sync with its imports)
SEED = int(PLAN.get("seed", 42))
CHUNK = int(PLAN.get("chunk", 512))
SINK_FILTER = int(PLAN.get("sink_filter", 1))
PAR_DEVICES = ("cuda:0", "cuda:1")
PARITY_TOKENS = 512
PARITY_LONG = 2048
PARITY_TEXTS = 4

_SGF_TGZ_B64 = r'''__SGF_TGZ_B64__'''

REF_SCRIPT = r'''
import json, sys
import torch
import transformers
from transformers import AutoModelForCausalLM

texts_path, model_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
with open(texts_path) as fh:
    texts = json.load(fh)["ids"]
print("transformers", transformers.__version__, flush=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, device_map="auto",
                                             trust_remote_code=True)
model.eval()
outs = []
with torch.no_grad():
    for ids in texts:
        x = torch.tensor([ids], dtype=torch.long, device=model.device)
        outs.append(model(x).logits[0].float().cpu())
torch.save(outs, out_path)
print("reference logits saved", [tuple(o.shape) for o in outs], flush=True)
'''

STATE = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "stages": {}, "flags": {},
         "plan": PLAN}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(LOGFILE, "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def save():
    STATE["updated_s"] = round(time.time() - T0, 1)
    try:
        os.makedirs(BASE, exist_ok=True)
        with open(STATE_PATH + ".tmp", "w") as fh:
            json.dump(STATE, fh, indent=1, default=str)
        os.replace(STATE_PATH + ".tmp", STATE_PATH)
    except Exception as ex:
        log(f"save failed: {ex!r}")


def stage(name, fn, *args):
    d = STATE["stages"].setdefault(name, {})
    if time.time() > DEADLINE:
        d["status"] = "skipped (deadline)"
        save()
        return None
    t0 = time.time()
    try:
        d["result"] = fn(*args)
        d["status"] = "ok"
    except Exception as ex:
        d["status"] = "error"
        d["error"] = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))[-4000:]
        log(f"[{name}] ERROR: {ex!r}")
    d["seconds"] = round(time.time() - t0, 1)
    save()
    return d.get("result")


def ruler_jobs():
    return PLAN.get("ruler_jobs", [])  # decode-only plans have no ruler jobs: data stage pregenerates nothing


def stage_env():
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpus": [f"{torch.cuda.get_device_name(i)} {torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB"
                     for i in range(torch.cuda.device_count())],
            "disk_free_gb": {p: round(shutil.disk_usage(p).free / 1e9, 1) for p in ("/tmp", BASE)}}
    for pkg in ("transformers", "accelerate", "tokenizers", "huggingface_hub"):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except Exception:
            info[pkg] = "missing"
    log(f"env: {json.dumps(info)}")
    need = 2 if ("parity" in PLAN["stages"] or "ruler" in PLAN["stages"]) else 1
    if torch.cuda.device_count() < need:
        raise RuntimeError(f"this plan needs {need} GPU(s), found {torch.cuda.device_count()}")
    return info


def stage_src():
    if os.path.isdir(SRC):
        shutil.rmtree(SRC)
    os.makedirs(SRC)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_SGF_TGZ_B64)), mode="r:gz") as tar:
        names = tar.getnames()
        if any(n.startswith("/") or ".." in n.split("/") for n in names):
            raise RuntimeError("unsafe path in the embedded sgf archive")
        try:
            tar.extractall(SRC, filter="data")
        except TypeError:
            tar.extractall(SRC)
    for n in names:  # compile only here: imports (wonderwords etc.) wait for the deps stage; kernels/*.cu is not Python
        if n.endswith(".py"):
            with open(os.path.join(SRC, n), encoding="utf-8") as fh:
                compile(fh.read(), n, "exec")
    sys.path.insert(0, SRC)
    log(f"src: {names}")
    return {"files": names}


def stage_deps():
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPS], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("pip install failed: " + r.stderr[-1500:])
    return {"installed": DEPS}


def stage_test():
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=SRC,
                          env=dict(os.environ, OMP_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log(proc.stdout[-4000:])
    with open(os.path.join(OUT, "pytest.log"), "w") as fh:
        fh.write(proc.stdout)
    proc.check_returncode()
    return proc.stdout.strip().splitlines()[-1]


def stage_download():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO_ID, local_dir=MODEL_DIR,
                          allow_patterns=["*.json", "*.safetensors", "*.py", "tokenizer*", "*.model"])
    total = 0
    for root, _, fs in os.walk(MODEL_DIR):
        for f in fs:
            total += os.path.getsize(os.path.join(root, f))
    log(f"downloaded {REPO_ID} -> {MODEL_DIR}: {total / 1e9:.2f} GB")
    return {"path": p, "gb": round(total / 1e9, 2)}


def stage_data():
    from sgf import run_ruler
    jobs = ruler_jobs()
    want = {}   # (length, n, seed) -> tasks some job runs there (1M-token cwe cannot be generated: too few words)
    lb_tasks = set()
    has_mech = False
    for j in jobs:
        if j.get("bench") == "mechanisms":
            has_mech = True
            continue
        if j.get("bench") == "longbench":
            ts = ("passage_count", "gov_report") if j.get("tasks", "all") == "all" else j["tasks"].split(",")
            lb_tasks.update(t.strip() for t in ts if t.strip())
            continue
        ts = run_ruler.TASKS if j.get("tasks", "all") == "all" else j["tasks"].split(",")
        sd = int(j.get("seed", SEED))
        for x in j["lengths"].split(","):
            want.setdefault((int(x), int(j["n"]), sd), set()).update(ts)
    if has_mech:
        from sgf import mechanisms
        t = time.time()
        mechanisms._ensure_data(DATA_DIR)
        log(f"data mechanisms prepared in {time.time() - t:.0f} s")
    pairs = sorted(want)
    counts = {}
    for L, n, sd in pairs:
        t = time.time()
        tasks = [x for x in run_ruler.TASKS if x in want[(L, n, sd)]]
        counts[f"L={L},n={n},s={sd}"] = run_ruler.pregenerate(MODEL_DIR, DATA_DIR, [L], tasks, n, sd)
        log(f"data L={L} n={n} seed={sd} ({len(tasks)} tasks): {time.time() - t:.0f} s")
    if lb_tasks:
        from sgf import longbench
        t = time.time()
        longbench.ensure_longbench(DATA_DIR, sorted(lb_tasks))
        log(f"data longbench ({sorted(lb_tasks)}): {time.time() - t:.0f} s")
    return {"pairs": pairs, "samples": counts, "longbench": sorted(lb_tasks)}


def _compare(ref, ours):
    """ref, ours: [T, V] logits (CPU). KL(ref || ours) per position, top-1 agreement, max abs logit diff."""
    r, o = ref.float(), ours.float()
    lpr, lpo = torch.log_softmax(r, -1), torch.log_softmax(o, -1)
    kl = (lpr.exp() * (lpr - lpo)).sum(-1)
    return {"positions": int(r.shape[0]), "max_abs_logit_diff": float((r - o).abs().max()),
            "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "top1_agree": float((r.argmax(-1) == o.argmax(-1)).float().mean())}


def _mean_rows(rows):
    keys = [k for k in rows[0] if k != "positions"]
    return {"per_text": rows, "mean": {k: sum(r[k] for r in rows) / len(rows) for k in keys}}


def _all_logits(model, cfg, ids, FullKV):
    cache = FullKV(cfg, model, max_len=len(ids) + 8)
    lg = model.forward(torch.tensor(ids, dtype=torch.long, device=torch.device(PAR_DEVICES[0])), cache,
                       logits="all")
    out = lg.float().cpu()
    del cache
    return out


def _chunk_check(model, cfg, ids, anc, FullKV, SGFField):
    """FullKV vs SGFField (no eviction) on the same chunked prefill; compare all positions of the last chunk."""
    chunks = [ids[i:i + 512] for i in range(0, len(ids), 512)]
    last = {}
    for name, cache in (("full", FullKV(cfg, model, max_len=len(ids) + 8)),
                        ("sgf", SGFField(cfg, model, anchor_len=anc, G=100000, W=PLAN["W"], B=PLAN["B"],
                                         S=10 ** 7, chunk=512, sink_ids=set()))):
        for ci, ch in enumerate(chunks):
            lg = model.forward(torch.tensor(ch, dtype=torch.long, device=torch.device(PAR_DEVICES[0])), cache,
                               logits="all" if ci == len(chunks) - 1 else "last")
        last[name] = lg.float().cpu()
        del cache
    res = _compare(last["full"], last["sgf"])
    res["chunks"] = len(chunks)
    return res


def _ref_logits(texts_path, ref_path):
    """HF fp32 reference in a fresh subprocess; on failure pip-install transformers==4.51.1 and retry once."""
    os.makedirs(PARITY_DIR, exist_ok=True)
    script = os.path.join(PARITY_DIR, "ref_logits.py")
    with open(script, "w") as fh:
        fh.write(REF_SCRIPT)
    attempts = []
    for k in range(2):
        if k == 1:
            pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.1"],
                                 capture_output=True, text=True)
            attempts.append({"pip_rc": pip.returncode, "pip_err": pip.stderr[-400:]})
        r = subprocess.run([sys.executable, script, texts_path, MODEL_DIR, ref_path], capture_output=True,
                           text=True, cwd=PARITY_DIR)
        with open(os.path.join(OUT, f"parity_ref_try{k}.log"), "w") as fh:
            fh.write(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
        attempts.append({"rc": r.returncode, "err_tail": r.stderr[-600:]})
        if r.returncode == 0 and os.path.exists(ref_path):
            return {"ok": True, "attempts": attempts}
    return {"ok": False, "attempts": attempts}


def stage_parity():
    from transformers import AutoTokenizer
    from sgf import ruler_gen, run_ruler
    from sgf.caches import FullKV, SGFField
    from sgf.nb_model import NBConfig, NBModel

    out = {"fp16_fallback_fp32": False}
    fast = run_ruler.load_tokenizer(MODEL_DIR)
    try:
        slow = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, use_fast=False)
    except Exception as ex:
        slow = None
        out["slow_tokenizer_error"] = repr(ex)[:300]
    run_ruler.ensure_prepared(DATA_DIR)
    anc = run_ruler.anchor_len(fast)
    samples = list(ruler_gen.generate("niah_single_2", 4096, PARITY_TEXTS, fast, DATA_DIR, SEED,
                                      run_ruler.overhead_tokens(fast)))
    # Texts: natural English from the RULER haystack (PG essays), taken from the middle of each sample.
    texts, ids_list = [], []
    for s in samples[:PARITY_TEXTS]:
        full_ids = fast(s["input"], add_special_tokens=False)["input_ids"]
        mid = len(full_ids) // 3
        text = fast.decode(full_ids[mid:mid + PARITY_TOKENS + 64])
        ids = fast(text, add_special_tokens=False)["input_ids"][:PARITY_TOKENS]
        if len(ids) < PARITY_TOKENS:
            raise RuntimeError("parity text too short")
        texts.append(text)
        ids_list.append(ids)
    long_ids = fast(fast.decode(list(full_ids[mid:mid + PARITY_LONG + 64])), add_special_tokens=False)["input_ids"][:PARITY_LONG]
    out["tokens"] = {"texts": len(ids_list), "per_text": PARITY_TOKENS, "long": len(long_ids)}

    # (e) tokenizer: fast vs slow ids on the texts
    if slow is None:
        out["tokenizer_fast_eq_slow"] = None
    else:
        out["tokenizer_fast_eq_slow"] = all(fast(t, add_special_tokens=False)["input_ids"] ==
                                            slow(t, add_special_tokens=False)["input_ids"] for t in texts)

    # (a) HF reference logits (fp32)
    os.makedirs(PARITY_DIR, exist_ok=True)
    texts_path = os.path.join(PARITY_DIR, "texts.json")
    with open(texts_path, "w") as fh:
        json.dump({"ids": ids_list, "texts": texts}, fh)
    ref_path = os.path.join(PARITY_DIR, "ref.pt")
    ref_info = _ref_logits(texts_path, ref_path)
    out["reference"] = ref_info
    ref = torch.load(ref_path, map_location="cpu", weights_only=True) if ref_info["ok"] else None
    cfg = NBConfig.from_json(os.path.join(MODEL_DIR, "config.json"))

    def ours(dtype, name):
        model = NBModel.from_pretrained(MODEL_DIR, dtype=dtype, devices=PAR_DEVICES)
        try:
            res = {}
            logits = [_all_logits(model, cfg, ids, FullKV) for ids in ids_list]
            if ref is not None:
                res["vs_ref"] = _mean_rows([_compare(ref[i], logits[i]) for i in range(len(ids_list))])
            if name == "fp16":
                res["chunking"] = _chunk_check(model, cfg, long_ids, anc, FullKV, SGFField)
            log(f"parity {name} vs ref (mean): {json.dumps(res.get('vs_ref', {}).get('mean', {}))}")
            return res
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    out["fp32"] = ours(torch.float32, "fp32")
    out["fp16"] = ours(torch.float16, "fp16")
    if ref is None:
        out["fp16_verified"] = False
        log("parity: no reference logits, fp16 NOT verified, keeping fp16 for the ruler stage")
    else:
        m = out["fp16"]["vs_ref"]["mean"]
        out["fp16_verified"] = True
        out["fp16_fallback_fp32"] = bool(m["top1_agree"] < 0.97 or m["kl_mean"] > 0.02)
        log(f"parity fp16 vs ref: top1={m['top1_agree']:.4f} KL={m['kl_mean']:.5f} -> "
            f"fallback_fp32={out['fp16_fallback_fp32']}")
    STATE["flags"]["fp16_verified"] = out["fp16_verified"]
    STATE["flags"]["fp16_fallback_fp32"] = out["fp16_fallback_fp32"]
    with open(os.path.join(OUT, "parity.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    return out


def _job_name(i, jobs):
    if jobs[i].get("name"):
        return jobs[i]["name"]
    base = jobs[i]["arm"]
    earlier = [jobs[k]["arm"] for k in range(i)]
    return base if base not in earlier else f"{base}_{i}"


def _job_cmd(i, j, name, budget_s, fallback):
    devices = "cuda:0,cuda:1" if fallback else j["devices"]
    dtype = "fp32" if fallback else "fp16"
    chunk = int(j.get("chunk", CHUNK))
    if j.get("bench") == "mechanisms":
        return [sys.executable, "-m", "sgf.mechanisms", "--exp", str(j["exp"]),
                "--model", MODEL_DIR, "--backend", str(j.get("backend", "nb")),
                "--device", devices, "--data-dir", DATA_DIR,
                "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(budget_s)),
                "--n", str(j.get("n", 10))] + list(j.get("extra", []))
    if j.get("bench") == "longbench":
        return [sys.executable, "-m", "sgf.longbench", "--model", MODEL_DIR, "--arm", j["arm"],
                "--tasks", j.get("tasks", "passage_count,gov_report"),
                "--split", str(j.get("split", "test")), "--n", str(j["n"]),
                "--devices", devices, "--dtype", dtype, "--data-dir", DATA_DIR,
                "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(budget_s)),
                "--chunk", str(chunk), "--G", str(PLAN["G"]), "--W", str(PLAN["W"]), "--B", str(PLAN["B"]),
                "--S", str(PLAN["S"]), "--sink-filter", str(SINK_FILTER)] + list(j.get("extra", []))
    seed = int(j.get("seed", SEED))
    return [sys.executable, "-m", "sgf.run_ruler", "--model", MODEL_DIR, "--arm", j["arm"],
            "--lengths", j["lengths"], "--tasks", j.get("tasks", "all"), "--n", str(j["n"]),
            "--devices", devices, "--dtype", dtype, "--data-dir", DATA_DIR,
            "--out", os.path.join(OUT, name + ".jsonl"), "--budget-s", str(int(budget_s)),
            "--chunk", str(chunk), "--G", str(PLAN["G"]), "--W", str(PLAN["W"]), "--B", str(PLAN["B"]),
            "--S", str(PLAN["S"]), "--seed", str(seed), "--sink-filter", str(SINK_FILTER)] + list(j.get("extra", []))


def _launch(i, j, name, t_end, fallback):
    """Start one run_ruler subprocess (cwd = unpacked src); returns (proc, logfile, record)."""
    budget = t_end - time.time()
    cmd = _job_cmd(i, j, name, budget, fallback)
    logf = open(os.path.join(OUT, name + ".log"), "w")
    dev_flag = "--devices" if "--devices" in cmd else "--device"
    log(f"launch {name}: budget {budget / 3600:.2f} h, devices {cmd[cmd.index(dev_flag) + 1]}")
    rec = {"name": name, "arm": j["arm"], "budget_s": int(budget), "args": " ".join(cmd[3:])}
    proc = subprocess.Popen(cmd, cwd=SRC, env=dict(os.environ, PYTHONPATH=SRC, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=logf,
                            stderr=subprocess.STDOUT)
    return proc, logf, rec, time.time()


def _finish(proc, logf, rec, t0, t_end):
    try:
        rec["returncode"] = proc.wait(timeout=max(1.0, t_end + GRACE_S - time.time()))
    except subprocess.TimeoutExpired:
        proc.kill()
        rec["returncode"] = "killed (timeout)"
        proc.wait()
    logf.close()
    rec["seconds"] = round(time.time() - t0, 1)
    log(f"done {rec['name']}: rc={rec['returncode']} in {rec['seconds']} s")
    save()
    return rec


def stage_ruler():
    fallback = bool(STATE["flags"].get("fp16_fallback_fp32", False))
    if fallback:
        log("ruler: fp16 failed the parity gate, running every job sequentially with --dtype fp32 on cuda:0,cuda:1")
    t_end = T0 + BUDGET_S - RESERVE_S
    jobs = ruler_jobs()
    names = [_job_name(i, jobs) for i in range(len(jobs))]
    results = []
    if fallback:  # fp32 needs both GPUs for one model: run the jobs one after another
        for i, j in enumerate(jobs):
            if t_end - time.time() < GRACE_S:
                results.append({"name": names[i], "status": "skipped (budget)"})
                continue
            results.append(_finish(*_launch(i, j, names[i], t_end, True), t_end))
        return results
    parallel = [i for i, j in enumerate(jobs) if not j.get("after")]
    after = [i for i, j in enumerate(jobs) if j.get("after")]
    # lanes: jobs with the same "lane" run one after another; different lanes run at the same time
    import threading
    lanes = {}
    for i in parallel:
        lanes.setdefault(jobs[i].get("lane", f"_solo{i}"), []).append(i)
    lock = threading.Lock()

    def run_lane(idx):
        for i in idx:
            if t_end - time.time() < GRACE_S:
                with lock:
                    results.append({"name": names[i], "status": "skipped (budget)"})
                continue
            rec = _finish(*_launch(i, jobs[i], names[i], t_end, False), t_end)
            with lock:
                results.append(rec)

    threads = [threading.Thread(target=run_lane, args=(idx,), daemon=True) for idx in lanes.values()]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for i in after:
        if t_end - time.time() < GRACE_S:
            results.append({"name": names[i], "status": "skipped (budget)"})
            continue
        results.append(_finish(*_launch(i, jobs[i], names[i], t_end, False), t_end))
    return results


def stage_decode_bench():
    """sgf.decode.bench on cuda:0: FastNB (fp16 and int8, eager and CUDA graph) against the eager SGFDecode path.
    Needs sgf/decode/*.py and kernels/skinny_gemm.cu in the embedded sources (PLAN decode_bench, stage "decode_bench")."""
    cfg = PLAN["decode_bench"]
    for rel in ("sgf/decode/bench.py", "sgf/decode/engine.py", "sgf/decode/kernels.py", "kernels/skinny_gemm.cu"):
        if not os.path.isfile(os.path.join(SRC, rel)):
            raise RuntimeError(f"{rel} is not in the embedded sources: add it to the archive in kaggle/render.py")
    # optional D4 keys: spec ("1" or "0,1"), drafter_repo, ctx_window, prompts, model_repo (default: REPO_ID)
    spec = str(cfg.get("spec", "")).strip()
    model_dir = MODEL_DIR
    if cfg.get("model_repo") and cfg["model_repo"] != REPO_ID:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(repo_id=cfg["model_repo"], local_dir="/tmp/nb_alt")
    drafter_dir = None
    if spec:
        from huggingface_hub import snapshot_download
        for rel in ("sgf/decode/spec.py", "sgf/decode/dflash.py"):
            if not os.path.isfile(os.path.join(SRC, rel)):
                raise RuntimeError(f"{rel} is not in the embedded sources: add it to the archive in kaggle/render.py")
        drafter_dir = snapshot_download(repo_id=cfg.get("drafter_repo", "Nanbeige/Nanbeige4.3-3B-Dflash2"),
                                        local_dir="/tmp/dflash2")
    prompts = str(cfg.get("prompts", "niah,story"))
    out_json = os.path.join(OUT, "decode_bench.json")
    cmd = [sys.executable, "-m", "sgf.decode.bench", "--model", model_dir, "--device", "cuda:0",
           "--ctx", str(cfg["ctx"]), "--new", str(cfg["new"]), "--out", out_json]
    if spec:
        cmd += ["--spec", spec, "--drafter", drafter_dir, "--ctx-window", str(cfg.get("ctx_window", 4096)),
                "--prompts", prompts]
    else:
        cmd += ["--quant", cfg["quant"], "--graph", cfg["graph"]]
    if cfg.get("prompt") == "niah" or (spec and "niah" in prompts):
        cmd += ["--data-dir", DATA_DIR]
    env = dict(os.environ, PYTHONPATH=SRC, SGF_SKINNY_CU=os.path.join(SRC, "kernels", "skinny_gemm.cu"))
    logf = os.path.join(OUT, "decode_bench.log")
    limit = min(3600.0 * float(cfg.get("timeout_h", 1.0)), max(60.0, DEADLINE - time.time()))
    with open(logf, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=fh, stderr=subprocess.STDOUT)
    try:
        rc = proc.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError(f"decode_bench killed after {limit:.0f} s (log {logf})")
    log(f"decode_bench: rc={rc}, log {logf}")
    if rc != 0:
        raise RuntimeError(f"decode_bench failed with rc={rc} (log {logf})")
    with open(out_json) as fh:
        res = json.load(fh)
    if spec:
        for r in res.get("runs", []):
            sp = r.get("spec", {})
            log(f"decode_bench spec {r['prompt']}: tok_s={sp.get('tok_s')} mean_accept={sp.get('mean_accept_len')} "
                f"peak_gb={sp.get('decode_peak_gb')} lossless={r.get('spec_equals_eager_fp16')}")
        return {"spec_runs": res.get("runs", [])}
    for s in res.get("settings", []):
        log(f"decode_bench {s['quant']} graph={s['graph']}: tok_s={s['tok_s']} peak_gb={s['decode_peak_gb']} "
            f"top1={s.get('top1_agree_vs_eager_fp16')} kl={s.get('mean_kl_vs_eager_fp16')}")
    return {"settings": res.get("settings", []), "eager_sgf_decode": res.get("eager_sgf_decode")}


def stage_summary():
    summaries = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.endswith(".summary.json"):
            with open(os.path.join(OUT, fn)) as fh:
                summaries[fn] = json.load(fh)
            log(f"== {fn}")
            for key, row in summaries[fn].items():
                if not isinstance(row, dict):
                    continue
                log(f"  {key}: n={row.get('n')} errors={row.get('errors')} overall={row.get('overall')} "
                    f"prefill_tok_s={row.get('median_prefill_tok_s')} decode_tok_s={row.get('median_decode_tok_s')} "
                    f"resident_bytes={row.get('median_resident_bytes')}")
    files = {fn: os.path.getsize(os.path.join(OUT, fn)) for fn in sorted(os.listdir(OUT))}
    log(f"out files: {json.dumps(files)}")
    return {"summaries": summaries, "files": files}


def main():
    os.makedirs(OUT, exist_ok=True)
    log(f"sgf_nb start: budget={BUDGET_S / 3600:.1f} h, out={OUT}, stages={PLAN['stages']}")
    if stage("env", stage_env) is None:
        return
    if stage("src", stage_src) is None:
        return
    if stage("deps", stage_deps) is None:
        return
    if "test" in PLAN["stages"]:
        stage("test", stage_test)
        if PLAN["stages"] == ["test"]:
            return
    if stage("download", stage_download) is None:
        return
    if "profile" in PLAN["stages"]:
        from sgf.profile_inference import profile
        timings = stage("profile", profile, MODEL_DIR)
        # RULER runs in separate processes that need the GPU allocator's cached blocks.
        gc.collect()
        torch.cuda.empty_cache()
        log(f"profile: {json.dumps(timings)}")
        if not {"parity", "ruler"}.intersection(PLAN["stages"]):
            return
    if stage("data", stage_data) is None:
        return
    if "parity" in PLAN["stages"]:
        stage("parity", stage_parity)
    if "ruler" in PLAN["stages"]:
        stage("ruler", stage_ruler)
    if "decode_bench" in PLAN["stages"]:
        stage("decode_bench", stage_decode_bench)
    stage("summary", stage_summary)


if __name__ == "__main__":
    try:
        main()
    finally:
        STATE["finished_s"] = round(time.time() - T0, 1)
        save()
import sys as _sys, os as _os
_sys.stdout.flush(); _sys.stderr.flush()
_os._exit(0)
