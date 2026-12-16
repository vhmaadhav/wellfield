"""Ask questions about a document with a reusable GPU model and a compact prompt."""
import argparse
import json
from pathlib import Path
import time

from sgf import run_ruler
from sgf.nb_model import NBModel


class DocumentQA:
    """The model stays loaded. Each call tokenizes and searches the entire document afresh."""

    def __init__(self, model_dir, device="cuda:0", context=0, fast_kernels=False, cuda_graph=False,
                 quant="none", recall_v2=False, R=384, arm="orb_compact", compact_prefix=None,
                 ward_fp16=False, merge_cuda=False, recall_mass_cap=None,
                 merge_metric="ward", bias_mode="default", well_mass_cap=None):
        cli = ["--model", str(model_dir), "--arm", arm,
               "--devices", device, "--compact-context", str(context), "--R", str(R), "--quant", quant,
               "--merge-metric", merge_metric, "--bias-mode", bias_mode]
        if well_mass_cap is not None:
            cli.extend(["--well-mass-cap", str(well_mass_cap)])
        if compact_prefix is not None:
            cli.extend(["--compact-prefix", str(compact_prefix)])
        if fast_kernels:
            cli.append("--fast-kernels")
        if ward_fp16:
            cli.append("--ward-fp16")
        if merge_cuda:
            cli.append("--merge-cuda")
        if cuda_graph:
            cli.append("--cuda-graph")
        if recall_v2:
            cli.append("--recall-v2")
        if recall_mass_cap is not None and arm == "sgf_orb":
            cli.extend(["--recall-mass-cap", str(recall_mass_cap)])
        self.args = run_ruler.parse_args(cli)
        self.tokenizer = run_ruler.load_tokenizer(model_dir)
        self.devices = (device,)
        self.model = NBModel.from_pretrained(model_dir, devices=self.devices)
        self.model.pack_projections()
        if self.args.fast_kernels:
            self.model.use_cuda_ops = True
        if quant != "none":
            self.model.quantize(quant)
        self.anchor = run_ruler.anchor_len(self.tokenizer)
        self.sinks = run_ruler.sink_ids(self.tokenizer) if arm == "sgf_orb" else set()
        self.stops = run_ruler.stop_ids(self.tokenizer)
        run_ruler._sync(self.devices)

    def ask(self, document, question, max_new=128):
        start = time.perf_counter()
        body = "Answer the question using the following document.\n\n" + document
        content = body + "\n\nQuestion: " + question
        result, _ = run_ruler.generate(self.model, self.tokenizer, self.args, self.devices, content, "",
                                       max_new, self.anchor, self.sinks, self.stops, body_end=len(body))
        result["wall_s"] = round(time.perf_counter() - start, 3)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--document", required=True, type=Path)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--arm", choices=("orb_compact", "sgf_orb"), default="orb_compact")
    parser.add_argument("--compact-prefix", type=int, default=None)
    parser.add_argument("--R", type=int, default=384)
    parser.add_argument("--fast-kernels", action="store_true")
    parser.add_argument("--ward-fp16", action="store_true")
    parser.add_argument("--merge-cuda", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--quant", choices=("none", "w4a16", "w4a16_lm8", "w4a16_lm16",
                                            "w4a16_hybrid", "w4a16_hybrid_lm8"), default="none")
    parser.add_argument("--recall-v2", action="store_true")
    parser.add_argument("--recall-mass-cap", type=float, default=None)
    parser.add_argument("--well-mass-cap", type=float, default=None)
    parser.add_argument("--bias-mode", choices=("default", "centered", "sublinear", "recall_sublinear"), default="default")
    parser.add_argument("--merge-metric",
                        choices=("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"),
                        default="ward")
    args = parser.parse_args()
    start = time.perf_counter()
    qa = DocumentQA(args.model, args.device, args.context,
                    fast_kernels=args.fast_kernels, cuda_graph=args.cuda_graph,
                    quant=args.quant, recall_v2=args.recall_v2, R=args.R,
                    arm=args.arm, compact_prefix=args.compact_prefix,
                    ward_fp16=args.ward_fp16, merge_cuda=args.merge_cuda,
                    recall_mass_cap=args.recall_mass_cap,
                    merge_metric=args.merge_metric, bias_mode=args.bias_mode,
                    well_mass_cap=args.well_mass_cap)
    ready = time.perf_counter()
    result = qa.ask(args.document.read_text(encoding="utf-8"), args.question, args.max_new)
    result.update(startup_s=round(ready - start, 3), cold_s=round(time.perf_counter() - start, 3))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
