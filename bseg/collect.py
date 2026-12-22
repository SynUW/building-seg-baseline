"""Collect test metrics of all runs into Markdown tables (for the README).

python -m bseg.collect --runs runs [--ckpt best]
"""
import argparse
import json
from pathlib import Path

DATASETS = {"mass": "Massachusetts", "whu": "WHU aerial", "inria": "Inria"}
ARCHS = {"unet_r34": "U-Net (ResNet-34)", "unet": "U-Net", "unet_nods": "U-Net, no downsampling (dilated)",
         "unet_flat": "U-Net, no downsampling, no dilation", "segformer_b2": "SegFormer (MiT-B2)",
         "upernet_swin_t": "UPerNet (Swin-T)", "dpt_dinov2_b": "DPT (DINOv2 ViT-B/14)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ckpt", default="best")
    a = ap.parse_args()
    runs = Path(a.runs)

    print("| Dataset | Model | IoU | F1 | Precision | Recall | OA |")
    print("|---|---|---|---|---|---|---|")
    cities = {}
    for ds, dname in DATASETS.items():
        for arch, aname in ARCHS.items():
            f = runs / f"{ds}_{arch}" / f"eval_test_{a.ckpt}.json"
            if not f.exists():
                print(f"| {dname} | {aname} | not run | | | | |")
                continue
            r = json.loads(f.read_text())
            m = r["overall"]
            print(f"| {dname} | {aname} | " + " | ".join(f"{m[k]*100:.2f}" for k in
                                                          ("iou", "f1", "precision", "recall", "oa")) + " |")
            if "groups" in r:
                cities[aname] = r["groups"]
    if cities:
        names = sorted(next(iter(cities.values())))
        print("\nInria test IoU per city (%)\n")
        print("| Model | " + " | ".join(n.capitalize() for n in names) + " |")
        print("|---|" + "---|" * len(names))
        for aname, g in cities.items():
            print(f"| {aname} | " + " | ".join(f"{g[n]['iou']*100:.2f}" for n in names) + " |")


if __name__ == "__main__":
    main()
