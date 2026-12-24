"""Collect test metrics of all runs into Markdown tables (for the README), averaged over seeds.

python -m bseg.collect --runs runs [--ckpt best]
"""
import argparse
import json
from pathlib import Path

DATASETS = {"mass": "Massachusetts", "whu": "WHU aerial", "inria": "Inria"}
ARCHS = {"unet_r34": "U-Net (ResNet-34)", "unet": "U-Net", "unet_nods": "U-Net, no downsampling (dilated)",
         "unet_flat": "U-Net, no downsampling, no dilation", "segformer_b2": "SegFormer (MiT-B2)",
         "upernet_swin_t": "UPerNet (Swin-T)", "dpt_dinov2_b": "DPT (DINOv2 ViT-B)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ckpt", default="best")
    a = ap.parse_args()
    runs = Path(a.runs)

    # seeds of one model: <ds>_<arch> (seed 42) and <ds>_<arch>_s<seed>
    keys = ("iou", "f1", "precision", "recall", "oa")
    print("| Dataset | Model | IoU per seed | IoU | F1 | Precision | Recall | OA |")
    print("|---|---|---|---|---|---|---|---|")
    cities = {}
    for ds, dname in DATASETS.items():
        for arch, aname in ARCHS.items():
            dirs = [runs / f"{ds}_{arch}"] + sorted(runs.glob(f"{ds}_{arch}_s[0-9]*"))
            files = [f for f in (d / f"eval_test_{a.ckpt}.json" for d in dirs) if f.exists()]
            if not files:
                print(f"| {dname} | {aname} | not run | | | | | |")
                continue
            res = [json.loads(f.read_text()) for f in files]
            mean = [sum(r["overall"][k] for r in res) / len(res) * 100 for k in keys]
            seeds = " / ".join(f"{r['overall']['iou']*100:.2f}" for r in res)
            print(f"| {dname} | {aname} | {seeds} | " + " | ".join(f"{v:.2f}" for v in mean) + " |")
            if "groups" in res[0]:
                cities[aname] = {n: sum(r["groups"][n]["iou"] for r in res) / len(res) for n in res[0]["groups"]}
    if cities:
        names = sorted(next(iter(cities.values())))
        print("\nInria test IoU per city (%, mean over seeds)\n")
        print("| Model | " + " | ".join(n.capitalize() for n in names) + " |")
        print("|---|" + "---|" * len(names))
        for aname, g in cities.items():
            print(f"| {aname} | " + " | ".join(f"{g[n]*100:.2f}" for n in names) + " |")


if __name__ == "__main__":
    main()
