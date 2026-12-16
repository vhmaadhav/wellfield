# Results

One folder per run, named in [`RUNS.md`](../RUNS.md). Each holds the run plan and stage status (`state.json`), the
raw per-prompt `.jsonl` files in `out/` (one line per document: prompt and fed token counts, timings, cache bytes,
peak GPU memory, prediction, score), and logs.

Folder prefixes give the platform: `kaggle_*` and `sgf_*` (Kaggle T4), `modal_*` (Modal T4), `colab_*` (Colab T4).
Numbers from different platforms are never combined in one claim.

Rebuild tables:

```bash
python3 sgf/report.py results/<run>/out/*.jsonl      # per-task tables for one run
python3 tools/verify_mechanisms.py                   # mechanism experiments 1 to 5b
bash scripts/check_launch.sh                         # headline numbers used in the README and launch posts
```

Account names in job names and paths have been replaced with `<kaggle-user>` and `<modal-workspace>`.
