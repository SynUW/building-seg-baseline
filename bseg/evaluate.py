"""Evaluate a trained checkpoint on a split and save metrics and example maps.

python -m bseg.evaluate --data /mnt/raid/zhengsen/building_seg/data --run runs/whu_unet_r34 \
    [--split test] [--ckpt best.pt] [--tta]

Writes <run>/eval_<split>_<ckpt>[_tta].json with dataset-level IoU / F1 / precision / recall / OA,
plus per-scene-group results (city for Inria), and colour-coded maps under <run>/vis_<split>/
(white TP, red FP, blue FN, grey padding).
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bseg.data import MEAN, STD, TileDataset
from bseg.engine import evaluate
from bseg.imio import IGNORE, write_png
from bseg.metrics import BinaryConfusion
from bseg.models import build_model


def group_of(dataset, name):
    if dataset == "inria":
        return re.match(r"[a-z\-]+", name).group(0)  # city
    return "all"


def error_map(mask, pred):
    out = np.zeros(mask.shape + (3,), np.uint8)
    out[(pred == 1) & (mask == 1)] = (255, 255, 255)
    out[(pred == 1) & (mask == 0)] = (230, 50, 50)
    out[(pred == 0) & (mask == 1)] = (40, 110, 240)
    out[mask == IGNORE] = (128, 128, 128)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-vis", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    model = build_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["model"])
    model = model.to(device).to(memory_format=torch.channels_last)

    ds = TileDataset(Path(a.data) / "tiles", cfg["dataset"], a.split)
    dl = DataLoader(ds, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)

    groups = defaultdict(BinaryConfusion)
    vis_dir = run / f"vis_{a.split}"
    # spread the saved examples over the split, skipping tiles without buildings
    vis_every = max(1, len(ds) // max(1, a.n_vis))
    seen = [0]

    def on_batch(img, mask, prob, pred, names):
        m_np, p_np = mask.cpu().numpy(), pred.cpu().numpy()
        for j, name in enumerate(names):
            c = BinaryConfusion()
            c.update(pred[j], mask[j])
            groups[group_of(cfg["dataset"], name)].merge(c)
            idx = seen[0]; seen[0] += 1
            if a.n_vis and idx % vis_every == 0 and (m_np[j] == 1).any():
                rgb = img[j].float().cpu().numpy().transpose(1, 2, 0) * STD + MEAN
                rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                panel = np.concatenate([rgb, error_map(m_np[j], p_np[j])], axis=1)
                write_png(vis_dir / f"{name}.png", panel)

    total = evaluate(model, dl, device, amp=True, tta=a.tta, on_batch=on_batch).compute()
    res = {"dataset": cfg["dataset"], "arch": ck["arch"], "split": a.split, "ckpt": a.ckpt,
           "ckpt_epoch": ck.get("epoch"), "tta": a.tta, "n_tiles": len(ds), "overall": total}
    if len(groups) > 1:
        res["groups"] = {g: c.compute() for g, c in sorted(groups.items())}
    out = run / f"eval_{a.split}_{Path(a.ckpt).stem}{'_tta' if a.tta else ''}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"{cfg['dataset']} {a.split} ({a.ckpt}, tta={a.tta}): "
          + "  ".join(f"{k.upper()} {total[k]*100:.2f}" for k in ("iou", "f1", "precision", "recall", "oa")))
    for g, m in res.get("groups", {}).items():
        print(f"  {g:10s} IoU {m['iou']*100:.2f}  F1 {m['f1']*100:.2f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
