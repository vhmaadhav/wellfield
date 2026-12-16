"""
RULER synthetic long-context benchmark generator, ported for the InklingLoop / SGF harness.

Port of NVIDIA/RULER (https://github.com/NVIDIA/RULER, Apache-2.0), pinned to commit
db43f92ff634bbce1c33d1fb15858aec4bba509a. Sources ported:
  scripts/data/synthetic/constants.py, scripts/synthetic.yaml,
  scripts/data/synthetic/{niah,variable_tracking,common_words_extraction,
  freq_words_extraction,qa}.py, scripts/eval/synthetic/constants.py,
  scripts/data/synthetic/json/download_*.{py,sh}, scripts/data/prepare.py (template assembly).

Public API:
  TASKS                       the 13 RULER task names, in RULER's order
  TASK_CONFIG                 task -> {base, args, tokens_to_generate, metric, template, answer_prefix}
  prepare_data(data_dir)      download (cached) essays, english words, SQuAD v2 dev, HotpotQA dev
  generate(task, max_seq_length, n_samples, tokenizer, data_dir, seed=42, overhead_tokens=0)
  score(task, pred, outputs)  per-sample metric, 0..100
  aggregate(task, preds, outputs_list)  mean of score over samples, rounded to 2 decimals (RULER)

Runtime requirements (all imported lazily, so the module imports with the standard library only):
  numpy        generate() (RULER seeds and draws from numpy in vt, fwe)
  wonderwords  niah (word pool), cwe
  datasets     only if a SQuAD/HotpotQA URL fails in prepare_data
  scipy        only if fwe alpha != 2.0
  Pip: numpy wonderwords  (+ datasets for the HF fallback, + scipy for non-default alpha).

Deviations from RULER
---------------------
1. nltk `sent_tokenize` (used for essay haystacks in niah) is replaced by a regex splitter
   (`_sent_tokenize`). Sentence boundaries differ slightly from punkt, so the needle insertion
   points differ; the distribution is the same. Not bit-identical to RULER.
2. PaulGraham HTML essays: BeautifulSoup + html2text (markdown, with escape_all) are replaced by a
   stdlib HTMLParser that extracts the text of the first <font> element. Words are the same up to
   markdown escaping; essay text is whitespace-normalised before use anyway.
   The `unicode_escape` decode quirk of RULER's script is replaced by utf-8 (errors=replace).
3. Token counting uses `len(tokenizer(text, add_special_tokens=False).input_ids)` (RULER uses
   `tokenize()`, same count for HF tokenizers). The length budget is
   tokens(input) + tokens(answer_prefix) + overhead_tokens + tokens_to_generate <= max_seq_length,
   counting input and prefix separately (RULER counts input+prefix as one string).
4. `overhead_tokens` is a new parameter (for the chat template etc.); 0 reproduces RULER.
5. zeta(alpha) for fwe: closed form pi^2/6 when alpha == 2.0 (the only value in synthetic.yaml),
   scipy.special.zeta otherwise (lazy import).
6. Retry loops in RULER's sample generation spin forever when the haystack cannot shrink further;
   here they raise RuntimeError instead.
7. Not ported (unused by the 13 configs): remove_newline_tab, model_template_token, pre_samples,
   add_fewshot flag, token_position_answer, essay haystack for variable tracking (the vt config
   uses noise only), custom templates (templates are fixed to RULER's constants).
   The variable-tracking one-shot example is kept (RULER's main() always adds it).
8. Downloads: the essay URL list and english_words.json are fetched from NVIDIA/RULER at the pinned
   commit (raw.githubusercontent.com) instead of being bundled. SQuAD and HotpotQA use RULER's URLs;
   on failure they fall back to Hugging Face `datasets` (rajpurkar/squad_v2; hotpotqa/hotpot_qa).
   The HF SQuAD fallback rebuilds RULER's nested JSON and derives is_impossible from empty answers.
9. `score` returns the unrounded per-sample value; `aggregate` applies RULER's round(., 2) on the mean.
10. The niah word pool is wonderwords nouns x adjectives (RULER builds the full product too, which is
    large: check memory on the first run).

Seeding: random.seed(seed) and np.random.seed(seed) at the start of generate(), mirroring RULER's
per-process seeding. Draw order follows RULER's functions (estimate, binary search, sampling).
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import string
import urllib.request
import uuid
from functools import lru_cache
from html.parser import HTMLParser

logger = logging.getLogger(__name__)

RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
_RULER_JSON = f"https://raw.githubusercontent.com/NVIDIA/RULER/{RULER_COMMIT}/scripts/data/synthetic/json"
_ESSAY_URLS_FILE = f"{_RULER_JSON}/PaulGrahamEssays_URLs.txt"
_ENGLISH_WORDS_URL = f"{_RULER_JSON}/english_words.json"
_SQUAD_URLS = ["https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"]
_HOTPOT_URLS = [
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/"
    "7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
]

# ----------------------------------------------------------------------------
# Task constants (scripts/data/synthetic/constants.py, RULER @ pinned commit)
# ----------------------------------------------------------------------------

_BASE = {
    "niah": {
        "tokens_to_generate": 128,
        "template": """Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?""",
        "answer_prefix": """ The special magic {type_needle_v} for {query} mentioned in the provided text are""",
    },
    "variable_tracking": {
        "tokens_to_generate": 30,
        "template": """Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all variables that are assigned the value {query} in the text above.""",
        "answer_prefix": """ Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are assigned the value {query}, they are: """,
    },
    "common_words_extraction": {
        "tokens_to_generate": 120,
        "template": """Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?""",
        "answer_prefix": """ Answer: The top 10 words that appear most often in the list are:""",
    },
    "freq_words_extraction": {
        "tokens_to_generate": 50,
        "template": """Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. {context}\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text?""",
        "answer_prefix": """ Answer: According to the coded text above, the three most frequently appeared words are:""",
    },
    "qa": {
        "tokens_to_generate": 32,
        "template": """Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}""",
        "answer_prefix": """ Answer:""",
    },
}

# Full templates as RULER's prepare.py builds them (base chat template is "{task_template}").
_NIAH_FULL = _BASE["niah"]["template"] + _BASE["niah"]["answer_prefix"]
_VT_FULL = _BASE["variable_tracking"]["template"] + _BASE["variable_tracking"]["answer_prefix"]
_CWE_FULL = _BASE["common_words_extraction"]["template"] + _BASE["common_words_extraction"]["answer_prefix"]
_FWE_FULL = _BASE["freq_words_extraction"]["template"] + _BASE["freq_words_extraction"]["answer_prefix"]
_QA_FULL = _BASE["qa"]["template"] + _BASE["qa"]["answer_prefix"]

_NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
_NIAH_NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
_VT_NOISE = _NIAH_NOISE
_DOCUMENT_PROMPT = "Document {i}:\n{document}"
_DEPTHS = [round(i * (100 / 39)) for i in range(40)]  # np.round(np.linspace(0, 100, 40)) as ints
_CTRL_CHARS = re.compile(r"[\x00-\x1f]")
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=["\'(\[]?[A-Z0-9])')

# ----------------------------------------------------------------------------
# synthetic.yaml (task configs) merged with constants, as prepare.py does
# ----------------------------------------------------------------------------

TASKS = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]

_NIAH_ARGS = {
    "niah_single_1": dict(type_haystack="noise", type_needle_k="words", type_needle_v="numbers",
                          num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_2": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                          num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_3": dict(type_haystack="essay", type_needle_k="words", type_needle_v="uuids",
                          num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_1": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                            num_needle_k=4, num_needle_v=1, num_needle_q=1),
    "niah_multikey_2": dict(type_haystack="needle", type_needle_k="words", type_needle_v="numbers",
                            num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_3": dict(type_haystack="needle", type_needle_k="uuids", type_needle_v="uuids",
                            num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multivalue": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                            num_needle_k=1, num_needle_v=4, num_needle_q=1),
    "niah_multiquery": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                            num_needle_k=1, num_needle_v=1, num_needle_q=4),
}


def _make_cfg(name, base, args, metric):
    b = _BASE[base]
    return {
        "base": base,
        "args": dict(args),
        "tokens_to_generate": b["tokens_to_generate"],
        "metric": metric,
        "template": b["template"],
        "answer_prefix": b["answer_prefix"],
    }


TASK_CONFIG = {}
for _name, _a in _NIAH_ARGS.items():
    TASK_CONFIG[_name] = _make_cfg(_name, "niah", _a, "string_match_all")
TASK_CONFIG["vt"] = _make_cfg("vt", "variable_tracking",
                              dict(type_haystack="noise", num_chains=1, num_hops=4), "string_match_all")
TASK_CONFIG["cwe"] = _make_cfg("cwe", "common_words_extraction",
                               dict(freq_cw=30, freq_ucw=3, num_cw=10), "string_match_all")
TASK_CONFIG["fwe"] = _make_cfg("fwe", "freq_words_extraction", dict(alpha=2.0), "string_match_all")
TASK_CONFIG["qa_1"] = _make_cfg("qa_1", "qa", dict(dataset="squad"), "string_match_part")
TASK_CONFIG["qa_2"] = _make_cfg("qa_2", "qa", dict(dataset="hotpotqa"), "string_match_part")
assert list(TASK_CONFIG) == TASKS


# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------

_UA = {"User-Agent": "ruler-port/1.0 (synthetic long-context generator)"}


def _fetch(url: str, tries: int = 3) -> bytes:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as e:  # network errors, HTTP errors
            last = e
    raise RuntimeError(f"download failed: {url}: {last}")


def _write_atomic(path: str, data: bytes) -> None:
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


class _FirstFontText(HTMLParser):
    """Plain text of the first <font> element (stand-in for bs4 find('font') + html2text)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.started = False
        self.done = False
        self.depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "font":
            self.started = True
            self.depth += 1
        elif self.started and tag in ("br", "p", "div", "li", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.done or not self.started:
            return
        if tag == "font":
            self.depth -= 1
            if self.depth <= 0:
                self.done = True
        elif tag in ("p", "div", "li", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.started and not self.done:
            self.parts.append(data)


def _html_to_text(html: str) -> str:
    p = _FirstFontText()
    p.feed(html)
    p.close()
    return "".join(p.parts).strip()


def _build_essays(path: str) -> None:
    urls = [u.strip() for u in _fetch(_ESSAY_URLS_FILE).decode("utf-8").splitlines() if u.strip()]
    repo, html = {}, {}
    for url in urls:
        try:
            if ".html" in url:
                fname = url.split("/")[-1].replace(".html", ".txt")
                text = _html_to_text(_fetch(url).decode("utf-8", errors="replace"))
                if text:
                    html[fname] = text
            else:
                fname = url.split("/")[-1]
                repo[fname] = _fetch(url).decode("utf-8", errors="replace")
        except Exception as e:
            logger.warning("essay download failed: %s (%s)", url, e)
    if len(repo) + len(html) < 0.9 * len(urls):
        raise RuntimeError(f"only {len(repo) + len(html)} of {len(urls)} essays downloaded")
    # RULER: files_repo (sorted) then files_html (sorted), concatenated with no separator.
    text = "".join(repo[f] for f in sorted(repo)) + "".join(html[f] for f in sorted(html))
    _write_atomic(path, json.dumps({"text": text}).encode("utf-8"))
    logger.info("wrote %d essays (%d repo, %d html)", len(repo) + len(html), len(repo), len(html))


def _hf_squad():
    from datasets import load_dataset  # lazy

    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    arts = {}
    for ex in ds:
        pars = arts.setdefault(ex["title"], {})
        qas = pars.setdefault(ex["context"], [])
        texts = list(ex["answers"]["text"])
        qas.append({
            "id": ex["id"],
            "question": ex["question"],
            "is_impossible": len(texts) == 0,
            "answers": [{"text": t} for t in texts],
        })
    return {
        "version": "v2.0",
        "data": [
            {"title": t, "paragraphs": [{"context": c, "qas": q} for c, q in pars.items()]}
            for t, pars in arts.items()
        ],
    }


def _hf_hotpot():
    from datasets import load_dataset  # lazy

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    out = []
    for ex in ds:
        ctx = ex["context"]
        out.append({
            "_id": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "context": [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"])],
        })
    return out


def _download_json(urls, path, hf_fallback):
    for url in urls:
        try:
            data = _fetch(url, tries=2)
            json.loads(data)  # validate before caching
            _write_atomic(path, data)
            return
        except Exception as e:
            logger.warning("download failed: %s (%s)", url, e)
    logger.info("falling back to Hugging Face datasets for %s", path)
    _write_atomic(path, json.dumps(hf_fallback()).encode("utf-8"))


def prepare_data(data_dir: str) -> None:
    """Download (skip if cached) the files the 13 tasks need into data_dir."""
    os.makedirs(data_dir, exist_ok=True)
    p_essay = os.path.join(data_dir, "PaulGrahamEssays.json")
    p_words = os.path.join(data_dir, "english_words.json")
    p_squad = os.path.join(data_dir, "squad.json")
    p_hotpot = os.path.join(data_dir, "hotpotqa.json")
    if not os.path.exists(p_essay):
        _build_essays(p_essay)
    if not os.path.exists(p_words):
        _write_atomic(p_words, _fetch(_ENGLISH_WORDS_URL))
    if not os.path.exists(p_squad):
        _download_json(_SQUAD_URLS, p_squad, _hf_squad)
    if not os.path.exists(p_hotpot):
        _download_json(_HOTPOT_URLS, p_hotpot, _hf_hotpot)


# ----------------------------------------------------------------------------
# Cached data loaders
# ----------------------------------------------------------------------------

def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=4)
def _essay_words(data_dir: str) -> list:
    essay = _load_json(os.path.join(data_dir, "PaulGrahamEssays.json"))["text"]
    return re.sub(r"\s+", " ", essay).split(" ")


@lru_cache(maxsize=4)
def _english_words(data_dir: str) -> list:
    return list(_load_json(os.path.join(data_dir, "english_words.json")).values())


@lru_cache(maxsize=1)
def _wonder_lists():
    import wonderwords  # lazy

    get = wonderwords.random_word._get_words_from_text_file  # same private helper RULER uses
    return get("nounlist.txt"), get("adjectivelist.txt"), get("verblist.txt")


@lru_cache(maxsize=1)
def _niah_words() -> list:
    nouns, adjs, _ = _wonder_lists()
    words = [f"{adj}-{noun}" for adj in adjs for noun in nouns]
    return sorted(list(set(words)))


@lru_cache(maxsize=8)
def _cwe_words(seed: int) -> list:
    nouns, adjs, verbs = _wonder_lists()
    words = sorted(list(set(nouns + adjs + verbs)))
    random.Random(seed).shuffle(words)
    return words


def _read_squad(data):
    total_docs = sorted(list(set(p["context"] for d in data["data"] for p in d["paragraphs"])))
    idx = {c: i for i, c in enumerate(total_docs)}
    qas = []
    for d in data["data"]:
        more_docs = [idx[p["context"]] for p in d["paragraphs"]]
        for p in d["paragraphs"]:
            for q in p["qas"]:
                if not q["is_impossible"]:
                    qas.append({
                        "query": q["question"],
                        "outputs": [a["text"] for a in q["answers"]],
                        "context": [idx[p["context"]]],
                        "more_context": [i for i in more_docs if i != idx[p["context"]]],
                    })
    return qas, total_docs


def _read_hotpotqa(data):
    total_docs = sorted(list(set(f"{t}\n{''.join(p)}" for d in data for t, p in d["context"])))
    idx = {c: i for i, c in enumerate(total_docs)}
    qas = []
    for d in data:
        qas.append({
            "query": d["question"],
            "outputs": [d["answer"]],
            "context": [idx[f"{t}\n{''.join(p)}"] for t, p in d["context"]],
        })
    return qas, total_docs


@lru_cache(maxsize=4)
def _qa_data(dataset: str, data_dir: str):
    if dataset == "squad":
        return _read_squad(_load_json(os.path.join(data_dir, "squad.json")))
    if dataset == "hotpotqa":
        return _read_hotpotqa(_load_json(os.path.join(data_dir, "hotpotqa.json")))
    raise NotImplementedError(dataset)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _sent_tokenize(text: str) -> list:
    """Deviation 1: regex stand-in for nltk punkt sent_tokenize."""
    return [s for s in _SENT_SPLIT.split(text) if s]


def _zeta(alpha: float) -> float:
    if alpha == 2.0:
        return math.pi ** 2 / 6
    from scipy.special import zeta  # lazy, deviation 5

    return float(zeta(alpha))


def _bsearch(lo: int, hi: int, fits):
    """RULER's binary search: largest n in [lo, hi] with fits(n) True, else None."""
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if fits(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _vt_chains(num_chains: int, num_hops: int, is_icl: bool):
    import numpy as np  # lazy

    k = 3 if is_icl else 5
    num_hops = min(10, num_hops) if is_icl else num_hops
    vars_all = [
        "".join(random.choices(string.ascii_uppercase, k=k)).upper()
        for _ in range((num_hops + 1) * num_chains)
    ]
    while len(set(vars_all)) < num_chains * (num_hops + 1):
        vars_all.append("".join(random.choices(string.ascii_uppercase, k=k)).upper())

    vars_ret, chains_ret = [], []
    for i in range(0, len(vars_all), num_hops + 1):
        this_vars = vars_all[i:i + num_hops + 1]
        vars_ret.append(this_vars)
        if is_icl:
            this_chain = [f"VAR {this_vars[0]} = 12345"]
        else:
            this_chain = [f"VAR {this_vars[0]} = {str(np.random.randint(10000, 99999))}"]
        for j in range(num_hops):
            this_chain.append(f"VAR {this_vars[j + 1]} = VAR {this_vars[j]} ")
        chains_ret.append(this_chain)
    return vars_ret, chains_ret


def _randomize_icl(icl_example: str, num_hops: int) -> str:
    import numpy as np  # lazy

    tgt = icl_example.strip().split()[-num_hops - 1:]
    for item in tgt:
        new_item = "".join(random.choices(string.ascii_uppercase, k=len(item))).upper()
        icl_example = icl_example.replace(item, new_item)
    new_value = str(np.random.randint(10000, 99999))
    return icl_example.replace("12345", new_value)


# ----------------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------------

class _Gen:
    def __init__(self, task, max_seq_length, tokenizer, data_dir, seed, overhead):
        self.task = task
        self.cfg = TASK_CONFIG[task]
        self.base = self.cfg["base"]
        self.args = dict(self.cfg["args"])
        if self.base == "niah":
            # RULER: args.num_needle_k = max(args.num_needle_k, args.num_needle_q)
            self.args["num_needle_k"] = max(self.args["num_needle_k"], self.args["num_needle_q"])
        self.ttg = self.cfg["tokens_to_generate"]
        self.max = max_seq_length
        self.tok = tokenizer
        self.data_dir = data_dir
        self.seed = seed
        self.overhead = overhead
        self.prefix_key = self.cfg["answer_prefix"][:10]  # RULER locates the prefix with [:10]

    # --- token accounting -------------------------------------------------
    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def _parts(self, full: str):
        """Split a RULER full text into (input, answer_prefix, token count of both)."""
        idx = full.rfind(self.prefix_key)
        if idx < 0:
            raise ValueError("answer prefix not found")
        body, prefix = full[:idx], full[idx:]
        return body, prefix, self.count(body) + self.count(prefix)

    def _fits(self, full: str, extra: int = 0) -> bool:
        return self._parts(full)[2] + self.overhead + extra + self.ttg <= self.max

    def _sample(self, n_samples, num, inc, io):
        out = []
        for index in range(n_samples):
            used = num
            while True:
                try:
                    full, answers = io(used, index)
                    body, prefix, text_tok = self._parts(full)
                    length = text_tok + self.overhead
                    if length + self.ttg > self.max:
                        raise ValueError(f"{length} exceeds max_seq_length")
                    break
                except Exception:
                    if used > inc:
                        used -= inc
                    else:
                        raise RuntimeError(f"{self.task}: cannot fit sample {index} in {self.max} tokens")
            out.append({
                "index": index,
                "task": self.task,
                "input": body,
                "answer_prefix": prefix,
                "outputs": list(answers),
                "length": length,
                "max_new_tokens": self.ttg,
                "metric": self.cfg["metric"],
            })
        return out

    # --- niah -------------------------------------------------------------
    def _niah_rand(self, t: str) -> str:
        if t == "numbers":
            return str(random.randint(10 ** 6, 10 ** 7 - 1))
        if t == "words":
            return random.choice(_niah_words())
        if t == "uuids":
            return str(uuid.UUID(int=random.getrandbits(128), version=4))
        raise NotImplementedError(t)

    def _niah_io(self, n):
        a = self.args
        keys, values, needles = [], [], []
        for _ in range(a["num_needle_k"]):
            keys.append(self._niah_rand(a["type_needle_k"]))
            value = []
            for _ in range(a["num_needle_v"]):
                value.append(self._niah_rand(a["type_needle_v"]))
                needles.append(_NEEDLE.format(type_needle_v=a["type_needle_v"], key=keys[-1], value=value[-1]))
            values.append(value)
        random.Random(self.seed).shuffle(needles)

        ht = a["type_haystack"]
        if ht == "essay":
            haystack = _essay_words(self.data_dir)
            if n <= len(haystack):
                text = " ".join(haystack[:n])
            else:
                repeats = (n + len(haystack) - 1) // len(haystack)
                text = " ".join((haystack * repeats)[:n])
            doc = _sent_tokenize(text.strip())
            depths = random.sample(_DEPTHS, len(needles))
            pos = [0] + sorted(int(len(doc) * (d / 100)) for d in depths) + [len(doc)]
            parts = []
            for i in range(1, len(pos)):
                last, nxt = pos[i - 1], pos[i]
                parts.append(" ".join(doc[last:nxt]))
                if i - 1 < len(needles):
                    parts.append(needles[i - 1])
            context = " ".join(parts)
        else:
            if ht == "noise":
                sentences = [_NIAH_NOISE] * n
            elif ht == "needle":
                sentences = [
                    _NEEDLE.format(
                        type_needle_v=a["type_needle_v"],
                        key=self._niah_rand(a["type_needle_k"]),
                        value=self._niah_rand(a["type_needle_v"]),
                    )
                    for _ in range(n)
                ]
            else:
                raise NotImplementedError(ht)
            indexes = sorted(random.sample(range(n), len(needles)), reverse=True)
            for index, element in zip(indexes, needles):
                sentences.insert(index, element)
            context = "\n".join(sentences)

        indices = random.sample(range(a["num_needle_k"]), a["num_needle_q"])
        queries = [keys[i] for i in indices]
        answers = [x for i in indices for x in values[i]]
        query = ", ".join(queries[:-1]) + ", and " + queries[-1] if len(queries) > 1 else queries[0]

        template = _NIAH_FULL
        tnv = a["type_needle_v"]
        if a["num_needle_q"] * a["num_needle_v"] == 1:
            template = (template.replace("Some", "A").replace("are all", "is")
                        .replace("are", "is").replace("answers", "answer"))
            tnv = tnv[:-1]
        full = template.format(type_needle_v=tnv, context=context, query=query)
        return full, answers

    def run_niah(self, n):
        essay = self.args["type_haystack"] == "essay"
        inc = 500 if essay else 25
        if not essay and self.max < 4096:
            inc = 5
        full0, _ = self._niah_io(inc)
        per = self._parts(full0)[2] / inc
        est = int((self.max / per) * 3)
        hi = max(est, inc * 2)
        num = _bsearch(inc, hi, lambda m: self._fits(self._niah_io(m)[0])) or inc
        logger.info("%s: haystack size %d", self.task, num)
        return self._sample(n, num, inc, lambda u, i: self._niah_io(u))

    # --- variable tracking ------------------------------------------------
    def _vt_io(self, n, is_icl, num_chains, num_hops):
        vars_, chains = _vt_chains(num_chains, num_hops, is_icl)
        value = chains[0][0].split("=")[-1].strip()
        sentences = [_VT_NOISE] * n
        for chain in chains:
            positions = sorted(random.sample(range(len(sentences)), len(chain)))
            for insert_pi, j in zip(positions, range(len(chain))):
                sentences.insert(insert_pi + j, chain[j])
        context = "\n".join(sentences).replace(". \n", ".\n")
        full = _VT_FULL.format(context=context, query=value, num_v=num_hops + 1)
        return full, vars_[0]

    def _vt_icl(self, num_chains, num_hops):
        """RULER main(): one-shot example from a 500-token budget, no icl of its own."""
        cap, inc = 500, 5
        io = lambda m: self._vt_io(m, True, num_chains, num_hops)  # noqa: E731
        full0, _ = io(inc)
        per = self.count(full0) / inc
        est = int((cap / per) * 3)
        hi = max(est, inc * 2)
        num = _bsearch(inc, hi, lambda m: self.count(io(m)[0]) <= cap) or inc
        used = num
        while True:
            full, ans = io(used)
            if self.count(full) <= cap:
                return full, ans
            if used > inc:
                used -= inc
            else:
                raise RuntimeError("vt one-shot example does not fit")

    def run_vt(self, n):
        a = self.args
        nc, nh = a["num_chains"], a["num_hops"]
        icl_full, icl_ans = self._vt_icl(nc, nh)
        icl_str = icl_full + " " + " ".join(icl_ans) + "\n"
        example_tokens = self.count(icl_str)
        inc = 5 if self.max < 4096 else 10  # noise haystack
        est_full, _ = self._vt_io(inc, False, nc, nh)
        per = self._parts(est_full)[2] / inc
        est = int((self.max / per) * 3)
        hi = max(est, inc * 2)
        num = _bsearch(
            inc, hi,
            lambda m: self._fits(self._vt_io(m, False, nc, nh)[0], extra=example_tokens),
        ) or inc
        logger.info("%s: haystack size %d", self.task, num)

        def io(u, i):
            full, ans = self._vt_io(u, False, nc, nh)
            cut = full.index(_BASE["variable_tracking"]["template"][:20])
            full = full[:cut] + _randomize_icl(icl_str, nh) + "\n" + full[cut:]
            return full, ans

        return self._sample(n, num, inc, io)

    # --- common words extraction -----------------------------------------
    def _cwe_example(self, num_words, common_repeats, uncommon_repeats):
        a = self.args
        common_nums = a["num_cw"]
        words = _cwe_words(self.seed)
        if num_words <= len(words):
            wl_full = random.sample(words, num_words)
        else:
            wl_full = random.sample(_english_words(self.data_dir), num_words)
        common, uncommon = wl_full[:common_nums], wl_full[common_nums:]
        word_list = common * int(common_repeats) + uncommon * int(uncommon_repeats)
        random.Random(self.seed).shuffle(word_list)
        context = " ".join(f"{i + 1}. {w}" for i, w in enumerate(word_list))
        return context, common

    def _cwe_io(self, n):
        a = self.args
        if self.max < 4096:
            ctx_ex, ans_ex = self._cwe_example(20, 3, 1)
            cm, ua = 6, 1
        else:
            ctx_ex, ans_ex = self._cwe_example(40, 10, 3)
            cm, ua = a["freq_cw"], a["freq_ucw"]
        shot = _CWE_FULL.format(num_cw=a["num_cw"], context=ctx_ex, query="") + " " + " ".join(
            f"{i + 1}. {w}" for i, w in enumerate(ans_ex))
        context, answer = self._cwe_example(n, cm, ua)
        input_text = _CWE_FULL.format(num_cw=a["num_cw"], context=context, query="")
        return shot + "\n" + input_text, answer

    def run_cwe(self, n):
        inc = 10
        est_full, _ = self._cwe_io(4096)
        per = self._parts(est_full)[2] / 4096
        est = int(self.max // per) * 2
        hi = max(est, inc * 2)
        num = _bsearch(inc, hi, lambda m: self._fits(self._cwe_io(m)[0])) or inc
        logger.info("%s: word count %d", self.task, num)
        return self._sample(n, num, inc, lambda u, i: self._cwe_io(u))

    # --- frequency words extraction --------------------------------------
    def _fwe_gen(self, budget, num_words, vocab_size, inc, alpha):
        import numpy as np  # lazy

        coded_wordlen = 6
        vocab = ["".join(random.choices(string.ascii_lowercase, k=coded_wordlen)) for _ in range(vocab_size)]
        while len(set(vocab)) < vocab_size:
            vocab.append("".join(random.choices(string.ascii_lowercase, k=coded_wordlen)))
        vocab = sorted(list(set(vocab)))
        random.Random(self.seed).shuffle(vocab)
        vocab[0] = "..."  # top-ranked word treated as noise
        zeta_a = _zeta(alpha)

        def gen_text(nw):
            k = np.arange(1, len(vocab) + 1)
            cnt = nw * (k ** -alpha) / zeta_a
            sampled = [[w] * zi for w, zi in zip(vocab, cnt.astype(int))]
            sampled = [x for wl in sampled for x in wl]
            random.Random(self.seed).shuffle(sampled)
            return _FWE_FULL.format(context=" ".join(sampled), query=""), vocab[1:4]

        if num_words > 0:
            text, ans = gen_text(num_words)
            while self._parts(text)[2] > budget:
                num_words -= inc
                text, ans = gen_text(num_words)
        else:
            num_words = budget // coded_wordlen
            text, ans = gen_text(num_words)
            while self._parts(text)[2] < budget:
                num_words += inc
                text, ans = gen_text(num_words)
            num_words -= inc
        text, ans = gen_text(num_words)
        return text, ans, num_words

    def run_fwe(self, n):
        budget = self.max - self.ttg - self.overhead
        vocab_size = budget // 50
        inc = budget // 32
        alpha = self.args["alpha"]
        _, _, num_example = self._fwe_gen(budget, -1, vocab_size, inc, alpha)
        logger.info("%s: word count %d", self.task, num_example)
        return self._sample(
            n, num_example, inc,
            lambda u, i: self._fwe_gen(budget, u, vocab_size, inc, alpha)[:2],
        )

    # --- qa ----------------------------------------------------------------
    def _qa_io(self, index, n):
        qas, docs = _qa_data(self.args["dataset"], self.data_dir)
        q = qas[index]
        curr_q, curr_a, curr_docs = q["query"], q["outputs"], q["context"]
        curr_more = q.get("more_context", [])
        if n < len(docs):
            if (n - len(curr_docs)) > len(curr_more):
                excl = set(curr_docs + curr_more)
                addition = [i for i in range(len(docs)) if i not in excl]
                all_docs = curr_docs + curr_more + random.sample(
                    addition, max(0, n - len(curr_docs) - len(curr_more)))
            else:
                all_docs = curr_docs + random.sample(curr_more, n - len(curr_docs))
            all_docs = [docs[i] for i in all_docs]
        else:
            repeats = (n + len(docs) - 1) // len(docs)
            all_docs = (docs * repeats)[:n]
        random.Random(self.seed).shuffle(all_docs)
        context = "\n\n".join(_DOCUMENT_PROMPT.format(i=i + 1, document=d) for i, d in enumerate(all_docs))
        return _QA_FULL.format(context=context, query=curr_q), curr_a

    def run_qa(self, n):
        inc = 10
        est_full, _ = self._qa_io(0, inc)
        per = self._parts(est_full)[2] / inc
        est = int((self.max / per) * 3)
        hi = max(est, inc * 2)
        num = _bsearch(inc, hi, lambda m: self._fits(self._qa_io(0, m)[0])) or inc
        logger.info("%s: doc count %d", self.task, num)
        return self._sample(n, num, inc, lambda u, i: self._qa_io(i, u))


def generate(task: str, max_seq_length: int, n_samples: int, tokenizer, data_dir: str,
             seed: int = 42, overhead_tokens: int = 0) -> list:
    """
    Generate RULER samples for one task.

    Each sample: {index, task, input, answer_prefix, outputs, length, max_new_tokens, metric}.
    `input` is the RULER input without the answer prefix; `answer_prefix` is appended after the
    chat generation prompt by the harness. Constraint:
      tokens(input) + tokens(answer_prefix) + overhead_tokens + tokens_to_generate <= max_seq_length
    """
    if task not in TASK_CONFIG:
        raise ValueError(f"unknown task {task!r}")
    if n_samples <= 0:
        return []
    import numpy as np  # lazy

    random.seed(seed)
    np.random.seed(seed)
    g = _Gen(task, max_seq_length, tokenizer, data_dir, seed, overhead_tokens)
    dispatch = {
        "niah": g.run_niah,
        "variable_tracking": g.run_vt,
        "common_words_extraction": g.run_cwe,
        "freq_words_extraction": g.run_fwe,
        "qa": g.run_qa,
    }
    return dispatch[g.base](n_samples)


# ----------------------------------------------------------------------------
# Scoring (scripts/eval/synthetic/constants.py + evaluate.py postprocess)
# ----------------------------------------------------------------------------

def _postprocess(pred: str) -> str:
    pred = pred.strip()
    return _CTRL_CHARS.sub("\n", pred).strip()


def score(task: str, pred: str, outputs: list) -> float:
    """Per-sample RULER score in 0..100 (string_match_all: mean hit rate; string_match_part: any hit)."""
    metric = TASK_CONFIG[task]["metric"]
    refs = [r.lower() for r in outputs]
    if not refs:
        raise ValueError("empty outputs")
    p = _postprocess(pred).lower()
    if metric == "string_match_all":
        return 100.0 * sum(1.0 if r in p else 0.0 for r in refs) / len(refs)
    if metric == "string_match_part":
        return 100.0 if any(r in p for r in refs) else 0.0
    raise ValueError(metric)


def aggregate(task: str, preds: list, outputs_list: list) -> float:
    """RULER's dataset-level score: mean of per-sample scores, rounded to 2 decimals."""
    if not preds:
        return 0.0
    return round(sum(score(task, p, o) for p, o in zip(preds, outputs_list)) / len(preds), 2)
