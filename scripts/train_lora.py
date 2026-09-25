#!/usr/bin/env python3
"""
Stage 2: fine-tune SigLIP 2's attention projections with LoRA on Flickr30k.

    python scripts/train_lora.py --smoke            # 800 images, ~4 min
    python scripts/train_lora.py --epochs 2

HOW THIS DIFFERS FROM STAGE 1, and why it is the experiment worth running:
the adapter in Stage 1 sat on top of FROZEN embeddings. It could only reshape
the space the encoder had already produced - it could not recover information
the encoder discarded. Across ~40 configurations on two datasets it never beat
zero-shot.

LoRA changes the ENCODER. The images run through the vision tower every step,
so the representation itself can move. That costs minutes per epoch instead of
seconds, which is the price of the only thing that could work.

TWO FIXES CARRIED OVER FROM THE STAGE 1 FAILURE:

  1. The loss is initialised from SIGLIP'S OWN trained logit_scale and
     logit_bias, not from the paper's generic (10, -10). Stage 1 started at a
     loss of 7.5 on embeddings that already achieved R@10 = 0.67 - the
     representation was fine and the SCALARS were wrong, so the optimiser
     distorted good embeddings to compensate for a mis-set constant.

  2. Validation is measured BEFORE the first update. Stage 1's curve showed a
     33% "improvement" that was actually recovery from damage done in epoch 0,
     and it was invisible because no zero point had been recorded.

LoRA's zero-initialised B means the adapted model starts numerically identical
to zero-shot, so the epoch -1 number should reproduce the published baseline
exactly. If it does not, something is wrong before training even starts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv_check import require_venv                        # noqa: E402
require_venv()

from contextfuse.hfcompat import load_any                   # noqa: E402
from contextfuse.lora import apply_lora                     # noqa: E402
from contextfuse.losses import SigmoidContrastiveLoss       # noqa: E402

CKPT = "google/siglip2-base-patch16-224"
POOL_REPO = "lmms-lab/flickr30k"
TEST_REPO = "nlphuji/flickr_1k_test_image_text_retrieval"


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else \
           ("cuda" if torch.cuda.is_available() else "cpu")


def pool_out(out):
    """transformers 5.x returns an output object; the embedding is pooler_output."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def encode(model, proc, images, texts, dev):
    """One forward pass through both towers. Gradients flow into the LoRA weights."""
    ii = proc(images=[im.convert("RGB") for im in images], return_tensors="pt").to(dev)
    ti = proc(text=texts, padding="max_length", truncation=True,
              max_length=64, return_tensors="pt").to(dev)
    img = F.normalize(pool_out(model.get_image_features(**ii)), dim=-1)
    txt = F.normalize(pool_out(model.get_text_features(**ti)), dim=-1)
    return img, txt


@torch.no_grad()
def recall(model, proc, ds, dev, batch: int, n_images: int):
    """Text -> image Recall@k over the first n_images of ds."""
    model.eval()
    sub = ds.select(range(min(n_images, len(ds))))
    embs, caps, owner = [], [], []
    for s in range(0, len(sub), batch):
        chunk = sub[s:s + batch]
        ii = proc(images=[im.convert("RGB") for im in chunk["image"]],
                  return_tensors="pt").to(dev)
        embs.append(F.normalize(pool_out(model.get_image_features(**ii)),
                                dim=-1).float().cpu())
        for i, cl in enumerate(chunk["caption"]):
            cl = [cl] if isinstance(cl, str) else cl
            for c in cl:
                caps.append(c)
                owner.append(s + i)
    I = torch.cat(embs)
    T = []
    for s in range(0, len(caps), 256):
        ti = proc(text=caps[s:s + 256], padding="max_length", truncation=True,
                  max_length=64, return_tensors="pt").to(dev)
        T.append(F.normalize(pool_out(model.get_text_features(**ti)),
                             dim=-1).float().cpu())
    T = torch.cat(T)
    gold = torch.tensor(owner)
    order = (T @ I.t()).argsort(dim=1, descending=True)
    rank = (order == gold[:, None]).float().argmax(dim=1)
    return {f"recall@{k}": float((rank < k).float().mean()) for k in (1, 5, 10)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="q_proj,v_proj")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--eval-images", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=400,
                    help="steps between validation checks")
    ap.add_argument("--select-on", default="recall@1",
                    choices=["recall@1", "recall@5", "recall@10"],
                    help="the early-stopping metric. Default R@1 because on "
                         "this data R@10 is ~0.99 on validation and ~0.95 on "
                         "test - saturated, so it cannot resolve an "
                         "improvement. Selecting on a metric with no headroom "
                         "means a model that IS improving never checkpoints.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.max_train, a.eval_images, a.eval_every = 1, 800, 300, 100

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = device()
    print(f"device={dev}")

    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(CKPT).to(dev)
    proc = AutoProcessor.from_pretrained(CKPT)

    # ---- the loss starts at SigLIP's OWN operating point ----------------
    init_scale = float(model.logit_scale.detach().cpu())
    init_bias = float(model.logit_bias.detach().cpu())
    print(f"  SigLIP's trained scalars: logit_scale={init_scale:.4f} "
          f"(temperature {np.exp(init_scale):.2f})  logit_bias={init_bias:.4f}")
    print(f"  (the SigLIP paper's generic init is 2.3026 / -10.0 — Stage 1 used "
          f"those and it cost us an epoch of damage)")
    loss_fn = SigmoidContrastiveLoss(init_logit_scale=init_scale,
                                     init_logit_bias=init_bias).to(dev)

    # ---- LoRA -----------------------------------------------------------
    info = apply_lora(model, tuple(a.targets.split(",")), r=a.rank,
                      alpha=a.alpha, dropout=a.lora_dropout)
    model.to(dev)
    print(f"\n  LoRA r={a.rank} alpha={a.alpha} on {info['targets']}")
    print(f"  layers adapted    : {info['layers_adapted']}")
    print(f"  trainable params  : {info['trainable_parameters']:,} of "
          f"{info['total_parameters']:,}  ({info['trainable_fraction']:.3%})")

    # ---- data -----------------------------------------------------------
    print("\nloading Flickr30k ...")
    test, _ = load_any(TEST_REPO, verbose=False)
    pool, _ = load_any(POOL_REPO, verbose=False)
    key = "filename" if "filename" in test.column_names else "img_id"
    test_keys = set(test[key])
    keep = [i for i, k in enumerate(pool[key]) if k not in test_keys]
    print(f"  removed {len(pool) - len(keep)} test images from the training pool")
    pool = pool.select(keep)
    val = pool.select(range(min(a.eval_images, len(pool))))
    train = pool.select(range(min(a.eval_images, len(pool)), len(pool)))
    if a.max_train:
        train = train.select(range(min(a.max_train, len(train))))
    print(f"  train={len(train):,}  val={len(val):,}  test={len(test):,}")

    params = [p for p in model.parameters() if p.requires_grad] + \
             list(loss_fn.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)

    # ---- baseline BEFORE any update -------------------------------------
    print("\nmeasuring the baseline before any update ...")
    t0 = time.perf_counter()
    base_val = recall(model, proc, val, dev, a.batch_size, a.eval_images)
    base_test = recall(model, proc, test, dev, a.batch_size, len(test))
    print(f"  epoch -1  val {base_val}   ({time.perf_counter()-t0:.0f}s)")
    print(f"  epoch -1  test {base_test}")
    print("  ^ LoRA's zero-init B means this IS zero-shot SigLIP. If the test "
          "row does not match\n    results/flickr30k_zeroshot.json, stop.")

    # ---- train ----------------------------------------------------------
    sel = a.select_on
    history, best, best_state, step = [], base_val[sel], None, 0
    print(f"\ntraining (selecting on val {sel}; baseline to beat = {best:.4f})")
    if base_val["recall@10"] > 0.97:
        print(f"  note: val R@10 is {base_val['recall@10']:.4f} - saturated, "
              f"which is why selection uses {sel}")
    t_start = time.perf_counter()
    for ep in range(a.epochs):
        model.train()
        order = np.random.permutation(len(train))
        losses = []
        bar = tqdm(range(0, len(order) - a.batch_size + 1, a.batch_size),
                   desc=f"epoch {ep}", unit="step")
        for s in bar:
            idx = [int(i) for i in order[s:s + a.batch_size]]
            rows = train.select(idx)
            caps = [c if isinstance(c, str) else c[np.random.randint(len(c))]
                    for c in rows["caption"]]          # one caption per image
            img, txt = encode(model, proc, rows["image"], caps, dev)
            loss = loss_fn(img, txt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1
            bar.set_postfix(loss=f"{np.mean(losses[-50:]):.3f}")

            if step % a.eval_every == 0:
                v = recall(model, proc, val, dev, a.batch_size, a.eval_images)
                model.train()
                flag = ""
                if v[sel] > best:
                    best, flag = v[sel], "  <- best"
                    best_state = {k: p.detach().clone()
                                  for k, p in model.state_dict().items()
                                  if "lora_" in k}
                    torch.save({"lora": best_state, "config": vars(a),
                                "val": v},
                               ROOT / "data" / "lora_best.pt")
                history.append({"step": step, "loss": float(np.mean(losses[-50:])),
                                **{k: float(x) for k, x in v.items()}})
                print(f"\n  step {step:5d}  loss {np.mean(losses[-50:]):.4f}  "
                      f"val R@1 {v['recall@1']:.4f}  R@10 {v['recall@10']:.4f}{flag}")

    print(f"\n  trained in {(time.perf_counter()-t_start)/60:.1f} min")
    if best_state is None:
        print("  !! no checkpoint ever beat the pre-training baseline. "
              "LoRA did not help here.")
    else:
        sd = model.state_dict()
        sd.update(best_state)
        model.load_state_dict(sd)
        print(f"  restored best LoRA weights (val {sel} {best:.4f})")

    final_test = recall(model, proc, test, dev, a.batch_size, len(test))
    print(f"\n  TEST before : {base_test}")
    print(f"  TEST after  : {final_test}")
    for k in ("recall@1", "recall@5", "recall@10"):
        d = final_test[k] - base_test[k]
        print(f"    {k:<10} {base_test[k]:.4f} -> {final_test[k]:.4f}   {d:+.4f}  "
              f"({d/max(base_test[k],1e-9)*100:+.1f}%)")

    out = ROOT / "results" / "lora_flickr30k.json"
    out.write_text(json.dumps({
        "tag": "lora_siglip2_flickr30k",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": vars(a), "device": dev, "lora": info,
        "loss_init": {"logit_scale": init_scale, "logit_bias": init_bias,
                      "note": "taken from the pretrained model, not the paper's generic init"},
        "baseline_val": base_val, "baseline_test": base_test,
        "final_test": final_test, "selection_metric": sel,
        "best_val_selected": float(best),
        "history": history,
    }, indent=2, default=float))
    print(f"\n  saved -> results/{out.name}")
    print("  LoRA weights only: data/lora_best.pt (a few MB, not 1.5 GB)")


if __name__ == "__main__":
    main()
