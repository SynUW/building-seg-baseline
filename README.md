# Building segmentation baseline

U-Net and transformer baselines for building extraction from aerial imagery, with one pipeline for three public benchmarks: data download and tiling, training, and pixel-level evaluation.

![Massachusetts test scenes](docs/mass_test_scenes.jpg)
*Massachusetts test set, U-Net (ResNet-34). Best, median and worst of the 10 test scenes. Error map: white TP, red FP, blue FN.*

## Datasets

| Key | Dataset | GSD | Split | Tiles 512² (train / val / test) |
|---|---|---|---|---|
| `mass` | [Massachusetts Buildings](https://www.cs.toronto.edu/~vmnih/data/) (Mnih, 2013) | 1.0 m | official 137 / 4 / 10 scenes | 1233 / 36 / 90 |
| `whu` | [WHU Building, aerial](http://gpcv.whu.edu.cn/data/building_dataset.html) (Ji et al., 2019) | 0.3 m | official | 4736 / 1036 / 2416 |
| `inria` | [Inria Aerial Image Labeling](https://project.inria.fr/aerialimagelabeling/) (Maggiori et al., 2017) | 0.3 m | scenes 1-5 of each city = test, 6-7 = val, 8-36 = train | 14500 / 1000 / 2500 |

Inria's official test labels are withheld, so scenes 1-5 per city serve as the test set, the usual convention. Check each dataset's terms of use before redistributing.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/download.sh data mass               # mass | whu | inria | all
python -m bseg.prepare --root data --dataset mass
bash scripts/run.sh mass unet_r34 0              # train, evaluate and plot on GPU 0
# or everything, one job after another:
bash scripts/pipeline.sh 0 mass whu inria
# or split jobs across GPUs, one queue per GPU:
bash scripts/queue.sh 0 whu:unet inria:unet &
bash scripts/queue.sh 1 whu:unet_r34 inria:unet_r34 &
# a second seed (runs/whu_unet_s43), then a summary averaged over seeds:
bash scripts/queue.sh 0 whu:unet:43
python -m bseg.collect --runs runs
```

Results go to `runs/<dataset>_<arch>/`: `best.pt` / `last.pt`, `log.jsonl`, `eval_test_*.json`, `scene_iou_test.json` and figures. Add `--tta` to `bseg.evaluate` for 8-fold flip/rotation test-time augmentation.

## Method

- **Models**
  - `unet_r34`: U-Net with an ImageNet ResNet-34 encoder ([smp](https://github.com/qubvel-org/segmentation_models.pytorch)), 24.4 M parameters.
  - `unet`: the original U-Net (Ronneberger et al., 2015) with BatchNorm, trained from scratch, 31.0 M.
  - `unet_nods`: the same topology without downsampling. All levels run at full resolution with 64 channels, and level *i* uses dilation 2^*i*, so the receptive field matches `unet`'s at about the same compute, 0.8 M.
  - `unet_flat`: no downsampling and no dilation, a 37 px receptive field, 0.8 M.
  - `segformer_b2`: SegFormer (Xie et al., 2021), ImageNet MiT-B2 encoder with the all-MLP decoder, 24.7 M.
  - `upernet_swin_t`: UPerNet (Xiao et al., 2018) on an ImageNet Swin-T (Liu et al., 2021), 36.7 M.
  - `dpt_dinov2_b`: DPT (Ranftl et al., 2021) on a DINOv2 ViT-B with registers (Oquab et al., 2024), self-supervised on 142 M images. The 14 px patch embedding is resampled to 16 px when loading, so a 512 tile gives 32 x 32 tokens. 121.7 M.
- **Training**: BCE + Dice loss, AdamW (lr 3e-4, wd 1e-4), one-cycle cosine schedule, batch 16, bf16, random flips and 90° rotations. 150 / 50 / 40 epochs for mass / whu / inria. Hyperparameters are set per model family, not forced to be identical: the transformers follow the usual fine-tuning recipe (wd 0.01, pretrained encoder at 0.1x the learning rate). The ResNet-34 U-Net keeps the full rate, chosen on validation IoU between two recipes. The other models had one recipe each, so none is claimed to be fully tuned. The checkpoint with the best validation IoU is used for testing.
- **Evaluation**: IoU, F1, precision, recall and overall accuracy of the building class, computed from confusion counts pooled over all test pixels, threshold 0.5. Large scenes are cut into non-overlapping tiles. Edge padding is ignored, so pooled tile metrics equal full-scene metrics.

## Results (test set, %, no TTA)

IoU of the building class, mean of two seeds with the individual runs (seed 42 / 43) in brackets. Two seeds of the same model differ by up to about 1 point on Massachusetts, so small gaps are not conclusive:

| Model | Params | Massachusetts | WHU aerial | Inria |
|---|---|---|---|---|
| U-Net (ResNet-34) | 24.4 M | 71.57 (72.09 / 71.04) | 89.00 (89.18 / 88.81) | 77.99 (78.20 / 77.78) |
| U-Net, from scratch | 31.0 M | **73.40** (73.30 / 73.50) | 89.64 (89.74 / 89.54) | 77.80 (77.87 / 77.73) |
| SegFormer (MiT-B2) | 24.7 M | 70.65 (70.83 / 70.48) | 89.12 (89.00 / 89.24) | 79.65 (79.61 / 79.68) |
| UPerNet (Swin-T) | 36.7 M | 73.13 (72.99 / 73.26) | 90.27 (90.12 / 90.41) | 80.04 (80.09 / 80.00) |
| DPT (DINOv2 ViT-B) | 121.7 M | 72.50 (72.93 / 72.07) | **90.96** (90.92 / 91.00) | **82.40** (82.40 / 82.40) |

Inria per city (IoU, mean of two seeds):

| Model | Austin | Chicago | Kitsap | Tyrol-w | Vienna |
|---|---|---|---|---|---|
| U-Net (ResNet-34) | 80.68 | 71.81 | 69.34 | 79.82 | 82.02 |
| U-Net, from scratch | 81.16 | 71.13 | 69.26 | 79.96 | 81.89 |
| SegFormer (MiT-B2) | 81.02 | 74.28 | 70.12 | 82.52 | 83.36 |
| UPerNet (Swin-T) | 81.34 | 75.02 | 71.28 | 81.99 | 83.69 |
| DPT (DINOv2 ViT-B) | **83.72** | **77.87** | **72.37** | **85.13** | **85.47** |

- **0.3 m imagery (WHU, Inria)**: the self-supervised DINOv2 model is best on both with either seed, by 1.3 IoU over the best U-Net on WHU and 4.4 on Inria, and in every Inria city. Swin-T is second.
- **1 m imagery (Massachusetts)**: no gain from transformers. The from-scratch U-Net has the highest mean, but Swin-T is within 0.3 of it, which is no clear difference. SegFormer is lowest.
- **ImageNet encoder for U-Net**: ResNet-34 is 1.8 below the from-scratch U-Net on Massachusetts and 0.6 below on WHU, and level with it on Inria. The two networks also differ in architecture, so this is not a controlled test of pretraining.

<details><summary>Full metrics (mean of two seeds)</summary>

| Dataset | Model | IoU | F1 | Precision | Recall | OA |
|---|---|---|---|---|---|---|
| Massachusetts | U-Net (ResNet-34) | 71.57 | 83.43 | 83.31 | 83.55 | 93.82 |
| Massachusetts | U-Net, from scratch | 73.40 | 84.66 | 85.19 | 84.14 | 94.33 |
| Massachusetts | SegFormer (MiT-B2) | 70.65 | 82.80 | 83.49 | 82.13 | 93.65 |
| Massachusetts | UPerNet (Swin-T) | 73.13 | 84.48 | 84.57 | 84.39 | 94.23 |
| Massachusetts | DPT (DINOv2 ViT-B) | 72.50 | 84.06 | 84.44 | 83.67 | 94.09 |
| WHU aerial | U-Net (ResNet-34) | 89.00 | 94.18 | 94.17 | 94.18 | 98.70 |
| WHU aerial | U-Net, from scratch | 89.64 | 94.54 | 94.65 | 94.43 | 98.79 |
| WHU aerial | SegFormer (MiT-B2) | 89.12 | 94.25 | 94.51 | 93.99 | 98.72 |
| WHU aerial | UPerNet (Swin-T) | 90.27 | 94.88 | 95.06 | 94.71 | 98.86 |
| WHU aerial | DPT (DINOv2 ViT-B) | 90.96 | 95.27 | 95.09 | 95.44 | 98.94 |
| Inria | U-Net (ResNet-34) | 77.99 | 87.64 | 88.00 | 87.27 | 96.60 |
| Inria | U-Net, from scratch | 77.80 | 87.51 | 87.21 | 87.82 | 96.54 |
| Inria | SegFormer (MiT-B2) | 79.65 | 88.67 | 89.02 | 88.33 | 96.89 |
| Inria | UPerNet (Swin-T) | 80.04 | 88.92 | 89.50 | 88.34 | 96.96 |
| Inria | DPT (DINOv2 ViT-B) | 82.40 | 90.35 | 91.01 | 89.70 | 97.36 |
</details>

### Learning rate of the ResNet-34 encoder

The transformers' fine-tuning recipe (encoder at 0.1x learning rate, wd 0.01) was also tried on the ResNet-34 U-Net. IoU, seed 42 / 43:

| Dataset | Full lr, val | 0.1x, val | Full lr, test | 0.1x, test |
|---|---|---|---|---|
| Massachusetts | 66.08 / 65.67 | 64.90 / 63.29 | 72.09 / 71.04 | 70.10 / 70.05 |
| WHU aerial | 91.81 / 91.72 | 91.06 / 90.84 | 89.18 / 88.81 | 88.85 / 88.94 |
| Inria | 79.44 / 79.72 | 79.14 / 79.22 | 78.20 / 77.78 | 77.80 / 77.73 |

The full-rate recipe (wd 1e-4) is better on validation for both seeds on all three datasets, so it is the one in the main tables. On the test sets the advantage is clear only on Massachusetts (1.5 IoU on average). On WHU and Inria it is 0.1-0.2, within seed variation. Learning rate and weight decay were changed together, so their effects are not separated.

### Does downsampling cost detail?

U-Net without any pooling, at about the same compute (0.8 M parameters). One seed (42) per model:

| Model | Receptive field | Massachusetts IoU | WHU IoU |
|---|---|---|---|
| U-Net | same as `unet_nods` | 73.30 | 89.74 |
| No downsampling, dilated (`unet_nods`) | same as U-Net | 72.43 | 88.57 |
| No downsampling, no dilation (`unet_flat`) | 37 px | 69.80 | 83.55 |

Keeping full resolution did not sharpen outlines: on Massachusetts, errors within 1 m of building outlines are about the same for all three (0.60-0.62 M pixels). U-Net's skip connections already carry full-resolution features to the decoder. The dilated variant does recover more of the smallest buildings there (pixel recall under 50 m2: 45.2 vs 41.4), but loses more through false positives away from buildings. The variants also have about 40x fewer parameters than U-Net (0.8 M vs 31.0 M), so the gap mixes the effect of downsampling with that of model capacity.

## Correct and wrong regions

All figures use the seed 42 run. `bseg.plot_scenes` scores every window of every test scene and zooms into the top windows (two per case, from different scenes): the highest local IoU among windows with at least 15% building, the most false-positive pixels, and the most false-negative pixels. The yellow box marks the window in its scene.

![Massachusetts correct and wrong regions](docs/mass_cases.jpg)
*Massachusetts test set, U-Net (ResNet-34), 256 x 256 px (256 m) windows. Large flat roofs are near perfect. Errors concentrate in the dense downtown, where tall buildings cast long shadows and lean away from their footprints, and on a dark-roofed pier warehouse.*

<details><summary>WHU aerial</summary>

![WHU correct and wrong regions](docs/whu_cases.jpg)
*WHU test set, U-Net (ResNet-34), 384 x 384 px (115 m) windows. False positives come mostly from farmland whose crop rows look like roof texture. False negatives include a glass greenhouse and the inner part of a very large mall roof.*
</details>

<details><summary>Inria</summary>

![Inria correct and wrong regions](docs/inria_cases.jpg)
*Inria test scenes, U-Net (ResNet-34), 384 x 384 px (115 m) windows. False positives are industrial structures (conveyors, plant frames), courtyards and unlabelled carports in Chicago. The worst false-negative window in Kitsap is a label/image mismatch: the labels contain a row of houses, but the image shows a freshly graded subdivision with no buildings yet. The same mismatch makes kitsap4 the worst test scene (IoU 32.7).*
</details>

## Layout

```
bseg/prepare.py      raw data -> tiles/<dataset>/<split>/{img,mask}/*.png (mask 0/1, 255 = padding)
bseg/data.py         tile dataset and augmentation
bseg/models.py       U-Net variants
bseg/engine.py       loss, inference (optional TTA), evaluation loop
bseg/metrics.py      IoU / F1 / precision / recall / OA
bseg/train.py        training
bseg/evaluate.py     test metrics (per city for Inria) and error-map tiles
bseg/plot_scenes.py  stitched full-scene figures
bseg/collect.py      result tables, averaged over seeds
scripts/             download, single run, per-GPU job queue, full pipeline
tests/               unit tests (python -m pytest -q tests)
```
