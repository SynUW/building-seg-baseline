"""Convert raw datasets into a common tile layout.

Output layout (all datasets):
    <root>/tiles/<dataset>/<split>/img/<name>.png    RGB uint8
    <root>/tiles/<dataset>/<split>/mask/<name>.png   uint8, 0 background, 1 building, 255 padding

Large scenes are cut into non-overlapping tiles (default 512). Edge tiles are padded and the
padding is marked 255, so per-pixel metrics accumulated over all tiles of a scene equal the
metrics of the full scene.

Splits:
    whu   official train / val / test tiles (4736 / 1036 / 2416), already 512x512.
    mass  official train / valid / test scenes (137 / 4 / 10), 1500x1500.
    inria labelled training scenes only (test labels are withheld by the organisers).
          test = scenes 1-5 of each city (the split used since Maggiori et al. 2017),
          val  = scenes 6-7, train = scenes 8-36.

Usage:
    python -m bseg.prepare --root /mnt/raid/zhengsen/building_seg/data --dataset mass
"""
import argparse
import re
import subprocess
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bseg.imio import IGNORE, read_image, to_binary_mask, write_png

IMG_EXT = (".tif", ".tiff", ".png", ".jpg")


def tile_scene(img, mask, size):
    h, w = mask.shape
    H, W = -(-h // size) * size, -(-w // size) * size
    if (H, W) != (h, w):
        img = np.pad(img, ((0, H - h), (0, W - w), (0, 0)))
        mask = np.pad(mask, ((0, H - h), (0, W - w)), constant_values=IGNORE)
    for y in range(0, H, size):
        for x in range(0, W, size):
            yield y, x, img[y:y + size, x:x + size], mask[y:y + size, x:x + size]


def process_pair(pair, out_dir, size):
    img_path, lbl_path = pair
    img = read_image(img_path)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., :3].astype(np.uint8)
    mask = to_binary_mask(read_image(lbl_path))
    assert img.shape[:2] == mask.shape, (img_path, img.shape, mask.shape)
    stem = Path(img_path).stem
    n = 0
    for y, x, ti, tm in tile_scene(img, mask, size):
        name = stem if mask.shape == (size, size) else f"{stem}_r{y:05d}_c{x:05d}"
        write_png(out_dir / "img" / f"{name}.png", ti)
        write_png(out_dir / "mask" / f"{name}.png", tm)
        n += 1
    return n


def run_pairs(pairs, out_dir, size, workers):
    out_dir.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        counts = pool.map(partial(process_pair, out_dir=out_dir, size=size), pairs, chunksize=1)
    print(f"  {out_dir}: {len(pairs)} scenes -> {sum(counts)} tiles", flush=True)


def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def match_by_stem(img_dir, lbl_dir):
    lbls = {p.stem: p for p in list_images(lbl_dir)}
    pairs = []
    for p in list_images(img_dir):
        # Massachusetts labels drop the trailing 'f' of '.tiff'; stems still match.
        if p.stem not in lbls:
            raise FileNotFoundError(f"no label for {p}")
        pairs.append((p, lbls[p.stem]))
    return pairs


def extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        return
    print(f"extracting {archive} -> {dest}", flush=True)
    cmd = ["ionice", "-c2", "-n7", "nice", "-n", "15"]
    if str(archive).endswith(".zip"):
        cmd += ["unzip", "-q", str(archive), "-d", str(dest)]
    else:
        cmd += ["7z", "x", "-y", f"-o{dest}", str(archive)]
    subprocess.run(cmd, check=True)


def prepare_whu(raw, out, size, workers):
    src = raw / "whu" / "extracted"
    extract(raw / "whu" / "whu_aerial_tiles.zip", src)
    names = {"train": "train", "val": "val", "validation": "val", "test": "test"}
    found = {}
    for d in src.rglob("*"):
        if d.is_dir() and d.name.lower() in names:
            subs = {s.name.lower(): s for s in d.iterdir() if s.is_dir()}
            img = subs.get("image") or subs.get("images")
            lbl = subs.get("label") or subs.get("labels")
            if img and lbl:
                found[names[d.name.lower()]] = (img, lbl)
    assert set(found) == {"train", "val", "test"}, f"unexpected WHU layout: {found}"
    for split, (img, lbl) in found.items():
        run_pairs(match_by_stem(img, lbl), out / "whu" / split, size, workers)


def prepare_mass(raw, out, size, workers):
    for raw_split, split in [("train", "train"), ("valid", "val"), ("test", "test")]:
        d = raw / "mass" / raw_split
        run_pairs(match_by_stem(d / "sat", d / "map"), out / "mass" / split, size, workers)


def prepare_inria(raw, out, size, workers):
    src = raw / "inria" / "extracted"
    extract(raw / "inria" / "aerialimagelabeling.7z.001", src)
    for z in src.glob("*.zip"):  # the 7z volumes wrap a single zip (NEW2-AerialImageDataset.zip)
        extract(z, src / z.stem)
        z.unlink()  # recoverable from the 7z volumes
    img_dir = next(d for d in src.rglob("images") if d.parent.name == "train")
    pairs = match_by_stem(img_dir, img_dir.parent / "gt")
    splits = {"train": [], "val": [], "test": []}
    for p in pairs:
        idx = int(re.search(r"(\d+)$", p[0].stem).group(1))
        splits["test" if idx <= 5 else "val" if idx <= 7 else "train"].append(p)
    for split, ps in splits.items():
        run_pairs(ps, out / "inria" / split, size, workers)


PREPARERS = {"whu": prepare_whu, "mass": prepare_mass, "inria": prepare_inria}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data root holding raw/ (tiles/ is created)")
    ap.add_argument("--dataset", required=True, choices=list(PREPARERS))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root)
    PREPARERS[a.dataset](root / "raw", root / "tiles", a.tile, a.workers)
    (root / "tiles" / a.dataset / ".done").touch()  # completion marker read by scripts/queue.sh


if __name__ == "__main__":
    main()
