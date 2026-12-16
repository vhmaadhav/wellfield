# Reproduce

## Rebuild every number from the raw files (no GPU)

```bash
bash scripts/check_launch.sh                         # recomputes the headline figures and checks the launch posts
python3 sgf/report.py results/kaggle_res1_32klb/out/*.jsonl   # per-task tables for one run
python3 tools/verify_mechanisms.py                   # mechanism experiments 1 to 5b
python3 launch/charts/make_charts.py                 # redraws the charts from results/
```

Each folder in `results/` has the plan it ran (`state.json`), the raw per-document `.jsonl` lines and the logs.
[`RUNS.md`](../RUNS.md) lists every run with its date, platform, seed, `n` and folder.

## Rerun on a free Kaggle T4

Each run is a plan file in `kaggle/plans/`. `make_build.py` renders a Kaggle job from a plan; set `KAGGLE_USER` to
your own account.

```bash
export KAGGLE_USER=<your-kaggle-user>
python3 kaggle/sgf_nb/make_build.py million sgf-t4-million "$(cat kaggle/plans/kaggle_1m_gaps_and_speed.json)"
python3 tools/kaggle_preflight.py kaggle/build/million
kaggle kernels push -p kaggle/build/million --accelerator NvidiaTeslaT4
kaggle kernels output "$KAGGLE_USER/sgf-t4-million" -p results/my_1m_run
python3 sgf/report.py results/my_1m_run/out/*.jsonl
```

Jobs with the same `lane` run one after another; different lanes run in parallel, one per GPU. Keep `budget_h`
under 11 (Kaggle sessions end at 12 hours). The job exits by itself so it does not hold the GPU.

## Rerun on Colab

`tools/colab_runner.py` runs the `colab_*.json` plans in `kaggle/plans/` on a Colab T4 and writes the same
`results/<run>/out/*.jsonl` layout.

## Generating the RULER data

`sgf/ruler_gen.py` is a port of NVIDIA/RULER (commit db43f92). Data is generated on the job from a seed: dev runs
use seed 42, held-out runs seed 1234. Settings are chosen on seed 42 and only then run on seed 1234.

More on the forward pass, kernels and trade-offs: [`reports/inference.md`](../reports/inference.md).
