# Quick start

## 1. Install

```bash
git clone https://github.com/vhmaadhav/wellfield && cd wellfield
pip install -r requirements.txt
```

Python 3.10+ and PyTorch 2.4+. Colab and Kaggle GPU images already have PyTorch. No model weights are stored in
the repo; download the checkpoint once:

```bash
huggingface-cli download Nanbeige/Nanbeige4.3-3B --local-dir ~/models/nb43
```

## 2. Run the tests

```bash
python3 -m pytest -q tests/test_sgf.py    # CPU reference tests, a few seconds
python3 -m pytest -q tests                # everything; some tests need a CUDA GPU
```

## 3. Ask a question over a long document

Two modes, chosen with `--arm`:

| arm | what the model reads | when to use it |
|---|---|---|
| `sgf_orb` | the whole document goes into the fixed-size field, then the best-matching sentences are re-read exactly | you want the model to have seen everything; questions about facts and chains of facts |
| `orb_compact` (default) | only about 1.7K tokens of selected sentences plus the tail; no field | a quick lookup; it can miss evidence it did not select |

```bash
# full field + recall
python3 -m sgf.answer --model ~/models/nb43 --document book.txt \
    --question "Who signed the second treaty?" --arm sgf_orb --fast-kernels --recall-v2 --R 512 --recall-mass-cap 4

# retrieval path
python3 -m sgf.answer --model ~/models/nb43 --document book.txt --question "Who signed the second treaty?"
```

The command prints JSON with the answer, input and retained token counts, and timings. To keep the model loaded
between questions:

```python
from sgf.answer import DocumentQA

qa = DocumentQA("~/models/nb43", arm="sgf_orb", fast_kernels=True, recall_v2=True, R=512, recall_mass_cap=4)
result = qa.ask(document_text, "Who signed the second treaty?", max_new=128)
print(result["pred"], result["wall_s"], result["prefill_tokens"])
```

What to expect on one T4 (fp16, Kaggle, medians): a 32K-token document is read at about 855 tok/s; a 1M-token
document takes about 17 minutes to read, and answers come at about 12.5 tok/s. See [results.md](results.md).

## 4. On a free GPU

Open [`notebooks/wellfield_colab.ipynb`](../notebooks/wellfield_colab.ipynb) in Colab (Runtime → T4 GPU) or
import it into Kaggle (Accelerator → GPU T4). It clones this repo, runs the CPU tests, downloads the model, asks a
question with the retrieval path, then runs the full field and prints the cache size as the document grows.

## 5. Useful flags

| flag | effect |
|---|---|
| `--fast-kernels` | NVRTC kernels for the merge and RoPE; falls back to PyTorch if compilation fails |
| `--merge-metric cosine_inv --bias-mode sublinear` | outlier-protected merge; helps field-only recall of rare facts on real prose (opt-in) |
| `--recall-v2 --R 512 --recall-mass-cap 4` | the recall settings used for the 1M-token results: better multi-hop selection, a 512-token recalled pool, and a cap on the well bias while recalled text is read |
| `--quant w4a16_lm8` | 4-bit weights for faster decode |
| `--context 96` | widen each recalled span by 96 tokens each side (retrieval path) |

Every flag of the benchmark driver is in `python3 -m sgf.run_ruler --help`.
