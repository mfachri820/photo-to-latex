"""
Evaluate an image -> LaTeX model on MathWriting inks (rendered to images).

    python training/evaluate.py --data training/data/mathwriting-2024 --split valid --n 100
    python training/evaluate.py --data ... --model-dir training/runs/mw1      # your fine-tuned model

Uses the same `img2latex` call as the server, so the numbers reflect what the add-on would produce.

Metrics (whitespace is ignored when comparing):
  exact  fraction of samples whose LaTeX matches the dataset's normalizedLabel exactly
  cer    character error rate = edit distance / reference length (lower is better, 0 = perfect)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mathwriting import ink_file_to_array, unwrap  # noqa: E402


def canon(s: str) -> str:
    return "".join(s.split())


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate_model(model, tokenizer, files, device, num_beams: int = 1, batch_size: int = 4, max_tokens: int = 256) -> dict:
    """Run the model over InkML files; return metrics and per-sample results."""
    from texteller import img2latex

    model.eval()
    rows = []
    t0 = time.time()
    for i in range(0, len(files), batch_size):
        chunk = files[i : i + batch_size]
        pairs = [ink_file_to_array(f) for f in chunk]
        preds = img2latex(model, tokenizer, [p[0] for p in pairs], device=device, num_beams=num_beams, max_tokens=max_tokens)
        for f, (_, ref), pred in zip(chunk, pairs, preds):
            ref_c, pred_c = canon(ref), canon(unwrap(pred))
            rows.append({"file": Path(f).name, "reference": ref, "prediction": pred,
                         "exact": ref_c == pred_c, "ed": edit_distance(pred_c, ref_c), "ref_len": max(1, len(ref_c))})
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "exact": sum(r["exact"] for r in rows) / n,
        "cer": sum(r["ed"] for r in rows) / sum(r["ref_len"] for r in rows) if rows else 0.0,
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
    }


def pick_files(data: str | Path, split: str, n: int, seed: int = 0) -> list[Path]:
    files = sorted((Path(data) / split).glob("*.inkml"))
    if not files:
        raise FileNotFoundError(f"No .inkml files in {Path(data) / split}")
    random.Random(seed).shuffle(files)
    return files[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder containing train/ valid/ test/ ...")
    ap.add_argument("--split", default="valid", choices=["valid", "test", "train", "synthetic"])
    ap.add_argument("--n", type=int, default=100, help="how many samples to evaluate")
    ap.add_argument("--model-dir", default=None, help="fine-tuned model folder (default: pretrained TexTeller)")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--dump", default=None, help="write per-sample results to this JSON file")
    ap.add_argument("--show", type=int, default=5, help="print this many example predictions")
    args = ap.parse_args()

    import torch
    from texteller import load_model, load_tokenizer

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.model_dir).to(device)
    tokenizer = load_tokenizer()
    res = evaluate_model(model, tokenizer, pick_files(args.data, args.split, args.n), device, args.beams, args.batch_size)

    for r in res["rows"][: args.show]:
        print(("OK  " if r["exact"] else "DIFF"), "ref :", r["reference"], "\n     pred:", r["prediction"])
    print(f"\n{args.model_dir or 'pretrained TexTeller'} on {args.split}: n={res['n']}  "
          f"exact={res['exact']:.3f}  cer={res['cer']:.3f}  ({res['seconds']}s)")
    if args.dump:
        Path(args.dump).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
