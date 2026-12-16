"""CPU unit tests for sgf/mechanisms.py (MechField masking/shuffling/forking, VT essay/shuffle controls)."""
from __future__ import annotations

import torch

from sgf import mechanisms
from sgf.nb_model import NBConfig, NBModel


def _tiny():
    cfg = NBConfig(hidden=64, n_layers=1, n_loops=2, n_heads=4, n_kv=2, head_dim=16, inter=128, vocab=128,
                   eps=1e-5, theta=1e4, eos=1)
    sd = NBModel.random_state_dict(cfg, seed=7)
    m = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    return cfg, m


def test_mech_field_mask_fork_and_shuffle():
    cfg, m = _tiny()
    c = mechanisms.MechField(cfg, m, anchor_len=4, G=8, W=4, B=4, S=32, chunk=4, cuda_kernels=False)
    ids = torch.arange(32, dtype=torch.long)
    for i in range(0, 32, 4):
        m.forward(ids[i : i + 4], c, logits="none")
    assert c.n > 0

    f_mask = c.fork("cpu")
    f_mask.mask_wells = True
    b_norm = c._compute_well_bias([0])
    b_mask = f_mask._compute_well_bias([0])
    assert float(b_mask.max()) <= -9999.0
    assert float(b_norm.min()) >= -1.0

    f_shuf = c.fork("cpu")
    orig_wp = f_shuf.wp[0][:, : f_shuf.n].clone()
    f_shuf.shuffle_well_positions(seed=42)
    # Same multiset of positions per head
    assert torch.allclose(orig_wp.sort(dim=1).values, f_shuf.wp[0][:, : f_shuf.n].sort(dim=1).values)
    # Original cache untouched
    assert torch.equal(c.wp[0][:, : c.n], orig_wp)

    ws = c.well_mass_summary(var_token_ranges=[(4, 12)])
    assert ws["n_wells"] == c.n
    assert 0.0 <= ws["frac_mass_eq_1"] <= 1.0


def test_vt_essay_and_shuffled_controls_preserve_chains_and_shot():
    shot = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
            "The grass is green.\nVAR A = 111\nVAR B = VAR A\n"
            "Question: Find all variables that are assigned the value 111 in the text above. Answer: A B\n")
    body = ("\n".join([
        "The grass is green. The sky is blue.",
        "VAR X = 99999",
        "The grass is green. The sky is blue.",
        "VAR Y = VAR X",
        "The grass is green. The sky is blue.",
        "VAR Z = VAR Y",
        "The grass is green. The sky is blue.",
    ]))
    tail = "\nQuestion: Find all variables that are assigned the value 99999 in the text above."
    sample = {
        "task": "vt",
        "input": shot + "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n" + body + tail,
        "answer_prefix": " Answer:",
        "outputs": ["X", "Y", "Z"],
        "max_new_tokens": 30,
    }
    ess = mechanisms.make_vt_essay(sample, ["Essay chunk alpha one.", "Essay chunk beta two.", "Essay chunk gamma three."], seed=5)
    assert "VAR X = 99999" in ess["input"]
    assert "VAR Y = VAR X" in ess["input"]
    assert "VAR Z = VAR Y" in ess["input"]
    assert "Essay chunk" in ess["input"]
    # 1-shot example preserved intact
    assert ess["input"].startswith(shot)
    # No repeating grass noise left in body after the second header
    _, ess_body, _ = mechanisms._split_vt_shot_and_body(ess["input"])
    assert "The grass is green" not in ess_body

    shuf = mechanisms.make_vt_shuffled(sample, seed=9)
    _, shuf_body, _ = mechanisms._split_vt_shot_and_body(shuf["input"])
    var_lines = [ln for ln in shuf_body.split("\n") if "VAR " in ln]
    assert set(var_lines) == {"VAR X = 99999", "VAR Y = VAR X", "VAR Z = VAR Y"}
    assert var_lines != ["VAR X = 99999", "VAR Y = VAR X", "VAR Z = VAR Y"]


def test_end_to_end_forked_and_short_fullkv_on_tiny_cpu():
    from sgf import orbital
    cfg, m = _tiny()

    class DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids)

    tok = DummyTok()
    ids = torch.arange(40, dtype=torch.long) % 100
    sample = {"task": "vt", "outputs": ["1", "2"], "max_new_tokens": 4}
    spans = [orbital.Record(tok_start=8, tok_end=14, text="rec")]

    r_short = mechanisms._run_short_fullkv(m, tok, ids[:16], 4, {1}, "vt", ["1", "2"], "cpu", chunk=4)
    assert r_short["gen_tokens"] <= 4 and "score" in r_short

    arms, wstats = mechanisms._run_forked_field_arms(
        m, tok, sample, None, ids, end=32, spans=spans, anchor=4, sinks=set(), stops={1},
        device="cpu", G=8, run_sgf=True, run_orb_cap4=True, run_orb_recsub=True,
        run_masked=True, run_shuf_wp=True, shuf_seed=11, W=4, B=4, S=32, chunk=4,
    )
    assert set(arms.keys()) == {"sgf", "sgf_orb_cap4", "sgf_orb_recsub", "masked", "shuffled_wp_cap4", "shuffled_wp_sgf"}
    assert wstats["n_wells"] == 8


def test_build_essay_chunks_from_disk(tmp_path):
    import json
    (tmp_path / "PaulGrahamEssays.json").write_text(json.dumps({"text": " ".join(f"w{i}" for i in range(60))}))
    chunks = mechanisms.build_essay_chunks(str(tmp_path), words_per_chunk=18)
    assert len(chunks) == 3 and all(len(c.split()) == 18 for c in chunks)


def test_find_var_token_ranges_and_all_module_attrs():
    import ast
    from sgf import orbital, ruler_gen, run_ruler as rr
    # Static check every attribute accessed on orbital, ruler_gen, rr in mechanisms.py
    tree = ast.parse(open("sgf/mechanisms.py").read())
    mods = {"orbital": orbital, "ruler_gen": ruler_gen, "rr": rr}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            assert hasattr(mods[node.value.id], node.attr), f"missing {node.value.id}.{node.attr}"
    # Runtime check _find_var_token_ranges
    hdr = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    txt = hdr + "The grass is green.\nVAR ABC = 12345\nQuestion: Find all"
    offs = [(i, i + 1) for i in range(len(txt))]
    sp = (txt, list(range(len(txt))), offs, 0, len(txt), txt.index("\nQuestion:"), txt.index("\nQuestion:"))
    ranges = mechanisms._find_var_token_ranges(None, sp)
    assert len(ranges) == 1 and ranges[0][1] > ranges[0][0]


def test_merge_metrics_protect_outliers_on_cpu():
    """Verify inv_ward / l2 / cosine protect a distant mass=1 outlier better than standard Ward."""
    cfg, m = _tiny()
    # Build 4 wells: two close background wells (m=50,50) at dist=0.4, and one distant outlier (m=1) at dist=1.5
    for mm in ("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"):
        c = mechanisms.MechField(cfg, m, anchor_len=4, G=2, W=4, B=4, S=32, chunk=4,
                                 cuda_kernels=False, merge_metric=mm)
        c.n = 3
        for cl in range(cfg.n_cache_layers):
            c.wk[cl][:, :3] = 0.0
            c.wk[cl][:, 0, 0] = 1.0          # bg cluster A (m=50)
            c.wk[cl][:, 1, 0] = 1.4          # bg cluster B (m=50, d=0.4 from A)
            c.wk[cl][:, 2, 1] = 2.0          # distant outlier (m=1, d=2.24 from A)
            c.wm[cl][:, :3] = torch.tensor([[50.0, 50.0, 1.0]])
            c._merge_layer(cl, 1)
        # Under standard Ward: bg-bg cost = 25 * 0.16 = 4.0, outlier-bg cost = 0.98 * 5.0 = 4.9 -> ok, test tighter outlier
        assert c.n == 3 or int(c.wm[0][0, :2].sum().item()) == 101

    # Tighter case: bg-bg d=0.5 (Ward cost = 25*0.25 = 6.25) vs outlier-bg d=1.5 (Ward cost = 0.98*2.25 = 2.205!)
    # Standard Ward DESTROYS the outlier (m=1 merges into m=50 -> masses [51, 50]),
    # whereas l2 and inv_ward merge the two close bg clusters -> masses [100, 1] (outlier SURVIVES pure!)
    def _surviving_masses(metric):
        c = mechanisms.MechField(cfg, m, anchor_len=4, G=2, W=4, B=4, S=32, chunk=4,
                                 cuda_kernels=False, merge_metric=metric)
        c.n = 3
        c.wk[0][:, :3] = 0.0
        c.wk[0][:, 0, 0] = 1.0
        c.wk[0][:, 1, 0] = 1.5     # d = 0.5
        c.wk[0][:, 2, 0] = 1.0
        c.wk[0][:, 2, 1] = 1.5     # d = 1.5 from well 0
        c.wm[0][:, :3] = torch.tensor([[50.0, 50.0, 1.0]])
        c._merge_layer(0, 1)
        return sorted(c.wm[0][0, :2].tolist())

    assert _surviving_masses("ward") == [50.0, 51.0]        # Ward destroys the rare outlier!
    assert _surviving_masses("l2") == [1.0, 100.0]          # L2 preserves the rare outlier!
    assert _surviving_masses("inv_ward") == [1.0, 100.0]    # inv_ward preserves the rare outlier!
    assert _surviving_masses("cosine") == [1.0, 100.0]      # cosine preserves the rare outlier!
    assert _surviving_masses("cosine_inv") == [1.0, 100.0]  # cosine_inv preserves the rare outlier!


def test_exp5_parse_args():
    a = mechanisms.parse_args([
        "--exp", "exp5", "--model", "/tmp/m", "--backend", "hf", "--out", "/tmp/o.jsonl",
        "--lengths", "32768,131072", "--metrics", "cosine_inv",
        "--bias-mode", "sublinear", "--well-mass-cap", "4", "--mass-bias", "0.0",
    ])
    assert a.exp == "exp5" and a.bias_mode == "sublinear" and a.well_mass_cap == 4.0 and a.mass_bias == 0.0
