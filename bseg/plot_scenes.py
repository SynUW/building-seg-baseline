"""Stitch test tiles back into scenes and plot image / ground truth / prediction / error map.

python -m bseg.plot_scenes --data <data root> --run <run dir> [--split test] [--ckpt best.pt]

Scenes are ranked by IoU and the best, median and worst are shown, so the figure is
representative of the split rather than hand-picked. Also writes a zoom figure with
crops from the same scenes, and scene_iou_<split>.json with the IoU of every scene.

fig_cases_<split>.png zooms into typical correct and wrong regions. Every window of every scene
is scored and the top windows (from different scenes) are shown for three cases:
    correct          highest local IoU among windows with at least 15% building pixels
    false positives  most predicted building pixels outside the reference
    false negatives  most reference building pixels the model missed
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import torch
from torch.utils.data import DataLoader

from bseg.data import MEAN, STD, TileDataset
from bseg.engine import predict_probs
from bseg.evaluate import error_map
from bseg.imio import IGNORE
from bseg.metrics import BinaryConfusion
from bseg.models import build_model

TILE_RE = re.compile(r"^(.*)_r(\d+)_c(\d+)$")


def stitch(tiles):
    """tiles: {(y, x): array} -> full array, cropped to the scene's valid extent later."""
    size = next(iter(tiles.values())).shape[0]
    H = max(y for y, _ in tiles) + size
    W = max(x for _, x in tiles) + size
    sample = next(iter(tiles.values()))
    out = np.zeros((H, W) + sample.shape[2:], sample.dtype)
    for (y, x), t in tiles.items():
        out[y:y + size, x:x + size] = t
    return out


# case window side in pixels, about 250 m at 1 m GSD and 115 m at 0.3 m GSD
CASE_WIN = {"mass": 256, "whu": 384, "inria": 384}


def window_sums(a, win, stride):
    """Sum of a over every win x win window on a stride grid (integral image)."""
    c = np.pad(a.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys = np.arange(0, a.shape[0] - win + 1, stride)
    xs = np.arange(0, a.shape[1] - win + 1, stride)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return c[Y + win, X + win] - c[Y, X + win] - c[Y + win, X] + c[Y, X], Y, X


def find_cases(scenes, win, per_case):
    cands = []
    for s, d in scenes.items():
        mk, pr = d["mask"], d["pred"]
        w = min(win, *mk.shape)
        maps = {"tp": (pr == 1) & (mk == 1), "fp": (pr == 1) & (mk == 0),
                "fn": (pr == 0) & (mk == 1), "valid": mk != IGNORE}
        sums = {}
        for k, m in maps.items():
            sums[k], Y, X = window_sums(m, w, max(1, w // 2))
        full = sums["valid"] == w * w
        for i, j in zip(*np.nonzero(full)):
            tp, fp, fn = (int(sums[k][i, j]) for k in ("tp", "fp", "fn"))
            cands.append(dict(scene=s, y=int(Y[i, j]), x=int(X[i, j]), w=w, tp=tp, fp=fp, fn=fn,
                              gt=tp + fn, iou=tp / max(1, tp + fp + fn)))
    rules = [("Correct", lambda c: c["iou"], lambda c: c["gt"] >= 0.15 * c["w"] ** 2),
             ("False positives", lambda c: c["fp"], lambda c: True),
             ("False negatives", lambda c: c["fn"], lambda c: True)]
    picks = []
    for name, score, ok in rules:
        used = set()
        for c in sorted(filter(ok, cands), key=score, reverse=True):
            if c["scene"] not in used:
                used.add(c["scene"]); picks.append((name, c))
            if len(used) == per_case:
                break
    return picks


def case_figure(scenes, picks, title, out):
    cols = ["Location in scene", "Image", "Ground truth", "Error map"]
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 3.9 * len(picks)), squeeze=False)
    for r, (name, c) in enumerate(picks):
        d = scenes[c["scene"]]
        sl = (slice(c["y"], c["y"] + c["w"]), slice(c["x"], c["x"] + c["w"]))
        panels = [d["img"], d["img"][sl], d["mask"][sl] == 1, error_map(d["mask"][sl], d["pred"][sl])]
        for k, pnl in enumerate(panels):
            ax = axes[r, k]
            ax.imshow(pnl, cmap="gray" if pnl.ndim == 2 else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[k], fontsize=13)
        axes[r, 0].add_patch(Rectangle((c["x"], c["y"]), c["w"], c["w"], fill=False, ec="yellow", lw=2))
        n = c["w"] ** 2
        axes[r, 0].set_ylabel(f"{name}\n{c['scene']}\nlocal IoU {c['iou']*100:.0f}, "
                              f"FP {c['fp']/n*100:.1f}%, FN {c['fn']/n*100:.1f}%", fontsize=11)
    fig.suptitle(title + "    error map: white TP, red FP, blue FN", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--zoom", type=int, default=400, help="zoom crop size in pixels")
    ap.add_argument("--case-win", type=int, help="case window size in pixels (default per dataset)")
    ap.add_argument("--per-case", type=int, default=2, help="examples per case")
    a = ap.parse_args()
    torch.set_num_threads(4)

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(ck["arch"], pretrained=False); model.load_state_dict(ck["model"]); model = model.to(device).eval()

    ds = TileDataset(Path(a.data) / "tiles", cfg["dataset"], a.split)
    dl = DataLoader(ds, 8, shuffle=False, num_workers=4)
    parts = defaultdict(lambda: {"img": {}, "mask": {}, "pred": {}})
    with torch.no_grad():
        for img, mask, names in dl:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = (predict_probs(model, img.to(device)) > 0.5).cpu().numpy().astype(np.uint8)
            rgb = img.numpy().transpose(0, 2, 3, 1) * STD + MEAN
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            for j, n in enumerate(names):
                m = TILE_RE.match(n)
                scene, key = (m.group(1), (int(m.group(2)), int(m.group(3)))) if m else (n, (0, 0))
                parts[scene]["img"][key] = rgb[j]
                parts[scene]["mask"][key] = mask[j].numpy()
                parts[scene]["pred"][key] = pred[j]

    scenes = {}
    for s, p in parts.items():
        mask = stitch(p["mask"])
        valid = mask != IGNORE
        h, w = valid.any(1).sum(), valid.any(0).sum()
        im, mk, pr = stitch(p["img"])[:h, :w], mask[:h, :w], stitch(p["pred"])[:h, :w]
        c = BinaryConfusion(); c.update(torch.from_numpy(pr).long(), torch.from_numpy(mk).long())
        scenes[s] = dict(img=im, mask=mk, pred=pr, m=c.compute())
    order = sorted(scenes, key=lambda s: scenes[s]["m"]["iou"], reverse=True)
    (run / f"scene_iou_{a.split}.json").write_text(json.dumps(
        {s: {k: scenes[s]["m"][k] for k in ("iou", "f1", "precision", "recall")} for s in order}, indent=2))
    picks = [(order[0], "best"), (order[len(order) // 2], "median"), (order[-1], "worst")]
    if len(order) < 3:
        picks = [(s, "") for s in order]

    title = f"{cfg['dataset']} {a.split}, {ck['arch']} ({a.ckpt})"
    cols = ["Image", "Ground truth", "Prediction", "Error map"]
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 4.1 * len(picks)), squeeze=False)
    for r, (s, tag) in enumerate(picks):
        d = scenes[s]
        panels = [d["img"], d["mask"] == 1, d["pred"] == 1, error_map(d["mask"], d["pred"])]
        for c, pnl in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(pnl, cmap="gray" if pnl.ndim == 2 else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=13)
        m = d["m"]
        axes[r, 0].set_ylabel(f"{s}\n{tag} of {len(order)} scenes\nIoU {m['iou']*100:.1f}  F1 {m['f1']*100:.1f}",
                              fontsize=11)
    fig.suptitle(title + "    error map: white TP, red FP, blue FN", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    out1 = run / f"fig_scenes_{a.split}.png"
    fig.savefig(out1, dpi=110); plt.close(fig)

    # zoom: the crop with the most buildings in each picked scene
    z = a.zoom
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 4.2 * len(picks)), squeeze=False)
    for r, (s, tag) in enumerate(picks):
        d = scenes[s]
        H, W = d["mask"].shape
        best, by, bx = -1, 0, 0
        for y in range(0, H - z + 1, z // 2):
            for x in range(0, W - z + 1, z // 2):
                n = int((d["mask"][y:y + z, x:x + z] == 1).sum())
                if n > best:
                    best, by, bx = n, y, x
        sl = (slice(by, by + z), slice(bx, bx + z))
        for c, pnl in enumerate([d["img"][sl], d["mask"][sl] == 1, error_map(d["mask"][sl], d["pred"][sl])]):
            ax = axes[r, c]
            ax.imshow(pnl, cmap="gray" if pnl.ndim == 2 else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(["Image", "Ground truth", "Error map"][c], fontsize=13)
        axes[r, 0].set_ylabel(f"{s} ({tag})\ncrop y={by} x={bx}, {z}x{z} px", fontsize=11)
    fig.suptitle(title + f"    zoomed {z}x{z} crops", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    out2 = run / f"fig_zoom_{a.split}.png"
    fig.savefig(out2, dpi=110); plt.close(fig)

    win = a.case_win or CASE_WIN.get(cfg["dataset"], 384)
    cases = find_cases(scenes, win, a.per_case)
    out3 = run / f"fig_cases_{a.split}.png"
    case_figure(scenes, cases, title + f"    {win}x{win} px windows", out3)

    shown = order if len(order) <= 12 else order[:5] + order[-5:]
    for s in shown:
        print(f"{s:20s} IoU {scenes[s]['m']['iou']*100:5.1f}  F1 {scenes[s]['m']['f1']*100:5.1f}")
    print(f"saved {out1}\nsaved {out2}\nsaved {out3}")


if __name__ == "__main__":
    main()
