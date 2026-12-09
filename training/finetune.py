"""
Fine-tune TexTeller (ViT encoder + TrOCR-style decoder, 298M parameters) on MathWriting handwriting.

    # quick pipeline check on the 500-ink excerpt (CPU is fine):
    python training/finetune.py --data training/data/mathwriting-2024-excerpt --out training/runs/smoke \
        --max-train 40 --max-steps 5 --batch-size 2 --grad-accum 1 --freeze-encoder --eval-samples 20

    # real run (needs a GPU; e.g. a free Colab/Kaggle T4):
    python training/finetune.py --data training/data/mathwriting-2024 --out training/runs/mw1 \
        --train-splits train synthetic --epochs 1 --batch-size 8 --grad-accum 4 --lr 3e-5

What it does
  1. Evaluates the pretrained model on a held-out sample of `valid/` (baseline).
  2. Trains with teacher forcing on the dataset's `normalizedLabel`, rendering the pen strokes into
     images on the fly (with light augmentation), using the model's own preprocessing.
  3. Keeps the checkpoint with the best validation loss, then re-loads it from disk and evaluates again.
  4. Writes the model to --out (use it in the server with MODEL_DIR=<that folder>) and metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_model, pick_files  # noqa: E402
from mathwriting import MathWritingDataset  # noqa: E402

PAD_ID = 1  # RoBERTa-style tokenizer used by TexTeller: <s>=0, <pad>=1, </s>=2


def collate(batch: list[dict]) -> dict:
    """Teacher forcing: the decoder reads [<s>, t1..tn] and must predict [t1..tn, </s>]."""
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    L = max(len(b["input_ids"]) for b in batch) - 1
    dec_in = torch.full((len(batch), L), PAD_ID, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)  # -100 = ignored by the loss
    for i, b in enumerate(batch):
        ids = torch.tensor(b["input_ids"], dtype=torch.long)
        dec_in[i, : len(ids) - 1] = ids[:-1]
        labels[i, : len(ids) - 1] = ids[1:]
    return {"pixel_values": pixel_values, "decoder_input_ids": dec_in, "labels": labels}


@torch.no_grad()
def validation_loss(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        n = int((batch["labels"] != -100).sum())
        total += loss.item() * n
        count += n
    return total / max(1, count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder with train/ synthetic/ valid/ ...")
    ap.add_argument("--out", required=True, help="where to save the fine-tuned model")
    ap.add_argument("--base", default=None, help="start from this model folder (default: pretrained TexTeller)")
    ap.add_argument("--train-splits", nargs="+", default=["train", "synthetic"])
    ap.add_argument("--valid-split", default="valid")
    ap.add_argument("--max-train", type=int, default=None, help="use only this many training inks")
    ap.add_argument("--max-valid", type=int, default=200, help="inks used for validation loss each epoch")
    ap.add_argument("--eval-samples", type=int, default=100, help="inks for the before/after exact-match/CER eval (0 = skip)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x grad-accum")
    ap.add_argument("--lr", type=float, default=3e-5, help="small: we adapt a pretrained model, not train from scratch")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps spent warming the LR up")
    ap.add_argument("--freeze-encoder", action="store_true", help="train only the decoder (faster, less memory)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=256, help="skip inks whose LaTeX is longer than this")
    ap.add_argument("--workers", type=int, default=0, help="data-loading processes (0 is safest on Windows)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    from texteller import load_model, load_tokenizer

    tokenizer = load_tokenizer()
    model = load_model(args.base).to(device)
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device}  trainable params: {n_train / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    train_ds = MathWritingDataset(args.data, args.train_splits, tokenizer, args.max_train, augment=not args.no_augment, seed=args.seed, max_tokens=args.max_tokens)
    valid_ds = MathWritingDataset(args.data, [args.valid_split], tokenizer, args.max_valid, augment=False, seed=args.seed, max_tokens=args.max_tokens)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=collate, num_workers=args.workers)
    valid_dl = DataLoader(valid_ds, args.batch_size, shuffle=False, collate_fn=collate, num_workers=args.workers)
    print(f"train inks: {len(train_ds)} ({'+'.join(args.train_splits)})   validation inks: {len(valid_ds)}")

    eval_files = pick_files(args.data, args.valid_split, args.eval_samples, seed=123) if args.eval_samples else []
    metrics: dict = {"args": vars(args)}
    if eval_files:
        print(f"\nBaseline eval ({len(eval_files)} {args.valid_split} inks)...")
        base = evaluate_model(model, tokenizer, eval_files, device)
        metrics["before"] = {k: base[k] for k in ("n", "exact", "cer", "seconds")}
        print(f"  before: exact={base['exact']:.3f}  cer={base['cer']:.3f}")
    base_val = validation_loss(model, valid_dl, device)
    print(f"  validation loss before: {base_val:.4f}")

    steps_per_epoch = math.ceil(len(train_dl) / args.grad_accum)
    total_steps = args.max_steps or args.epochs * steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)

    best_val, step, history = base_val, 0, []
    t0 = time.time()
    print(f"\nTraining: {total_steps} optimizer steps (effective batch {args.batch_size * args.grad_accum})")
    done = False
    for epoch in range(math.ceil(total_steps / steps_per_epoch)):
        train_ds.set_epoch(epoch)
        model.train()
        run_loss, run_n = 0.0, 0
        for i, batch in enumerate(train_dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                loss = model(**batch).loss
            scaler.scale(loss / args.grad_accum).backward()
            run_loss += loss.item(); run_n += 1
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0 or step == total_steps:
                    avg = run_loss / run_n
                    history.append({"step": step, "loss": avg})
                    print(f"  step {step}/{total_steps}  loss {avg:.4f}  lr {sched.get_last_lr()[0]:.2e}  {(time.time() - t0) / step:.1f}s/step")
                    run_loss, run_n = 0.0, 0
                if step >= total_steps:
                    done = True
                    break
        val = validation_loss(model, valid_dl, device)
        print(f"epoch {epoch + 1}: validation loss {val:.4f} (best so far {min(best_val, val):.4f})")
        if val < best_val or not (out / "config.json").exists():
            best_val = min(best_val, val)
            model.save_pretrained(out); tokenizer.save_pretrained(out)
            print(f"  saved checkpoint to {out}")
        if done:
            break

    metrics.update({"val_loss_before": base_val, "val_loss_best": best_val, "train_seconds": round(time.time() - t0, 1), "history": history})
    if not (out / "config.json").exists():  # validation never improved: still save something usable
        model.save_pretrained(out); tokenizer.save_pretrained(out)
        metrics["note"] = "validation loss did not improve; saved the last weights"

    if eval_files:
        print(f"\nFinal eval: reloading {out} from disk...")
        tuned = load_model(str(out)).to(device)
        after = evaluate_model(tuned, tokenizer, eval_files, device)
        metrics["after"] = {k: after[k] for k in ("n", "exact", "cer", "seconds")}
        print(f"  before: exact={metrics['before']['exact']:.3f}  cer={metrics['before']['cer']:.3f}")
        print(f"  after : exact={after['exact']:.3f}  cer={after['cer']:.3f}")
        metrics["examples"] = [{"reference": r["reference"], "prediction": r["prediction"]} for r in after["rows"][:10]]

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nDone. Use it in the server:  set MODEL_DIR={out}  (then start backend\\start.ps1)")


if __name__ == "__main__":
    main()
