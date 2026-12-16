"""Render sgf_nb into kaggle/build/<name>/ with its own PLAN and Kaggle slug (lets several SGF jobs run at once).

    python3 kaggle/sgf_nb/make_build.py <name> <slug> '<PLAN json>'
Static only (no torch); safe on the Mac.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def replace_plan(text: str, plan: dict) -> str:
    start = text.index("PLAN = {")
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[:start] + "PLAN = " + json.dumps(plan) + text[j + 1:]
    raise SystemExit("PLAN block not closed")


def main():
    name, slug, plan = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    subprocess.run([sys.executable, os.path.join(ROOT, "kaggle", "render.py"), "sgf_nb"], check=True, cwd=ROOT)
    src = os.path.join(ROOT, "kaggle", "build", "sgf_nb")
    dst = os.path.join(ROOT, "kaggle", "build", name)
    if os.path.abspath(dst) != os.path.abspath(src):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
    code = os.path.join(dst, "sgf_nb.py")
    with open(code) as fh:
        text = fh.read()
    with open(code, "w") as fh:
        fh.write(replace_plan(text, plan))
    meta_p = os.path.join(dst, "kernel-metadata.json")
    with open(meta_p) as fh:
        meta = json.load(fh)
    owner = meta["id"].split("/", 1)[0]
    meta["id"], meta["title"] = f"{owner}/{slug}", slug
    with open(meta_p, "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    print(dst)


if __name__ == "__main__":
    main()
