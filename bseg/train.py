"""Train a U-Net building segmenter on one prepared dataset.

python -m bseg.train --data /mnt/raid/zhengsen/building_seg/data --dataset whu --arch unet_r34 \
    --out /mnt/raid/zhengsen/building_seg/runs

Selects the checkpoint with the highest validation IoU (best.pt) and also keeps last.pt.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bseg.data import TileDataset, worker_init
from bseg.engine import bce_dice_loss, evaluate
from bseg.models import ARCHS, TRANSFORMER_ARCHS, build_model

# Epoch budgets give each dataset roughly 12k-40k iterations at batch 16.
DEFAULT_EPOCHS = {"whu": 50, "mass": 150, "inria": 40}
DEFAULT_VAL_EVERY = {"whu": 1, "mass": 5, "inria": 1}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data root containing tiles/")
    ap.add_argument("--dataset", required=True, choices=list(DEFAULT_EPOCHS))
    ap.add_argument("--arch", default="unet_r34", choices=ARCHS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, help="default 1e-4, 1e-2 for transformers")
    ap.add_argument("--enc-lr-mult", type=float, help="encoder lr factor; default 1, 0.1 for transformers")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-iters", type=int, default=0, help="stop early (smoke tests only)")
    a = ap.parse_args()
    a.epochs = a.epochs or DEFAULT_EPOCHS[a.dataset]
    a.val_every = a.val_every or DEFAULT_VAL_EVERY[a.dataset]
    tf = a.arch in TRANSFORMER_ARCHS  # usual fine-tuning recipe: AdamW wd 0.01, encoder at 0.1x lr
    a.wd = a.wd if a.wd is not None else (1e-2 if tf else 1e-4)
    a.enc_lr_mult = a.enc_lr_mult if a.enc_lr_mult is not None else (0.1 if tf else 1.0)
    return a


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    amp = not a.no_amp

    name = f"{a.dataset}_{a.arch}" + (f"_{a.tag}" if a.tag else "")
    run = Path(a.out) / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(a), indent=2))

    tiles = Path(a.data) / "tiles"
    tr = TileDataset(tiles, a.dataset, "train", train=True)
    va = TileDataset(tiles, a.dataset, "val")
    kw = dict(num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init)
    tr_dl = DataLoader(tr, a.batch, shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(va, a.batch, shuffle=False, **kw)
    print(f"{name}: train {len(tr)} tiles, val {len(va)} tiles, {a.epochs} epochs", flush=True)

    model = build_model(a.arch).to(device).to(memory_format=torch.channels_last)
    enc = set(map(id, model.encoder.parameters())) if a.enc_lr_mult != 1.0 else set()
    groups = [{"params": [p for p in model.parameters() if id(p) not in enc], "lr": a.lr}]
    if enc:
        groups.append({"params": list(model.encoder.parameters()), "lr": a.lr * a.enc_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    total = a.epochs * len(tr_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)

    best, it, log = -1.0, 0, open(run / "log.jsonl", "a")
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for img, mask, _ in tr_dl:
            img = img.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            mask = mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(img)
            loss = bce_dice_loss(logits, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            it += 1
            if a.max_iters and it >= a.max_iters:
                break
        rec = {"epoch": epoch, "iter": it, "loss": float(np.mean(losses)),
               "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
        last_epoch = epoch == a.epochs or (a.max_iters and it >= a.max_iters)
        if epoch % a.val_every == 0 or last_epoch:
            m = evaluate(model, va_dl, device, amp).compute()
            rec.update({f"val_{k}": round(m[k], 5) for k in ("iou", "f1", "precision", "recall")})
            if m["iou"] > best:
                best = m["iou"]
                torch.save({"model": model.state_dict(), "arch": a.arch, "epoch": epoch, "val": m}, run / "best.pt")
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if last_epoch:
            break
    torch.save({"model": model.state_dict(), "arch": a.arch, "epoch": epoch}, run / "last.pt")
    print(f"done, best val IoU {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
