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
- **Training**: BCE + Dice loss, AdamW (lr 3e-4, wd 1e-4), one-cycle cosine schedule, batch 16, bf16, random flips and 90° rotations. 150 / 50 / 40 epochs for mass / whu / inria. Transformers follow the usual fine-tuning recipe: wd 0.01 and the pretrained encoder at 0.1x the learning rate. The checkpoint with the best validation IoU is used for testing.
- **Evaluation**: IoU, F1, precision, recall and overall accuracy of the building class, computed from confusion counts pooled over all test pixels, threshold 0.5. Large scenes are cut into non-overlapping tiles. Edge padding is ignored, so pooled tile metrics equal full-scene metrics.

## Results (test set, %, no TTA)

IoU of the building class, one seed per run, so gaps of a few tenths are not conclusive:

| Model | Params | Massachusetts | WHU aerial | Inria |
|---|---|---|---|---|
| U-Net (ResNet-34) | 24.4 M | 72.09 | 89.18 | 78.20 |
| U-Net, from scratch | 31.0 M | **73.30** | 89.74 | 77.87 |
| SegFormer (MiT-B2) | 24.7 M | 70.83 | 89.00 | 79.61 |
| UPerNet (Swin-T) | 36.7 M | 72.99 | 90.12 | 80.09 |
| DPT (DINOv2 ViT-B) | 121.7 M | 72.93 | **90.92** | **82.40** |

Inria per city (IoU):

| Model | Austin | Chicago | Kitsap | Tyrol-w | Vienna |
|---|---|---|---|---|---|
| U-Net (ResNet-34) | 80.72 | 71.82 | 69.34 | 80.05 | 82.50 |
| U-Net, from scratch | 81.14 | 71.29 | 69.14 | 80.08 | 81.94 |
| SegFormer (MiT-B2) | 81.02 | 74.20 | 70.01 | 82.44 | 83.38 |
| UPerNet (Swin-T) | 81.38 | 75.03 | 71.42 | 82.26 | 83.71 |
| DPT (DINOv2 ViT-B) | **83.56** | **77.91** | **71.92** | **85.12** | **85.54** |

- **0.3 m imagery (WHU, Inria)**: the self-supervised DINOv2 model is best on both, by 1.2 IoU over the best U-Net on WHU and 4.2 on Inria, and in every Inria city. Swin-T is second.
- **1 m imagery (Massachusetts)**: no gain from transformers. The from-scratch U-Net, Swin-T and DINOv2 are within 0.4 of each other, and SegFormer is lowest.
- **Pretraining**: for U-Net, an ImageNet ResNet-34 encoder does not beat training from scratch on Massachusetts or WHU, and is within 0.4 on Inria. Its encoder was trained at the full learning rate, unlike the transformers' (0.1x), so this is not a controlled test of pretraining.

<details><summary>Full metrics</summary>

| Dataset | Model | IoU | F1 | Precision | Recall | OA |
|---|---|---|---|---|---|---|
| Massachusetts | U-Net (ResNet-34) | 72.09 | 83.78 | 83.97 | 83.60 | 93.98 |
| Massachusetts | U-Net, from scratch | 73.30 | 84.60 | 84.83 | 84.36 | 94.28 |
| Massachusetts | SegFormer (MiT-B2) | 70.83 | 82.92 | 83.54 | 82.31 | 93.69 |
| Massachusetts | UPerNet (Swin-T) | 72.99 | 84.39 | 84.53 | 84.25 | 94.20 |
| Massachusetts | DPT (DINOv2 ViT-B) | 72.93 | 84.34 | 84.91 | 83.79 | 94.21 |
| WHU aerial | U-Net (ResNet-34) | 89.18 | 94.28 | 94.39 | 94.18 | 98.73 |
| WHU aerial | U-Net, from scratch | 89.74 | 94.59 | 94.81 | 94.38 | 98.80 |
| WHU aerial | SegFormer (MiT-B2) | 89.00 | 94.18 | 94.66 | 93.70 | 98.71 |
| WHU aerial | UPerNet (Swin-T) | 90.12 | 94.80 | 94.98 | 94.62 | 98.85 |
| WHU aerial | DPT (DINOv2 ViT-B) | 90.92 | 95.25 | 95.02 | 95.47 | 98.94 |
| Inria | U-Net (ResNet-34) | 78.20 | 87.77 | 87.89 | 87.64 | 96.63 |
| Inria | U-Net, from scratch | 77.87 | 87.56 | 87.26 | 87.85 | 96.56 |
| Inria | SegFormer (MiT-B2) | 79.61 | 88.65 | 89.09 | 88.21 | 96.88 |
| Inria | UPerNet (Swin-T) | 80.09 | 88.95 | 89.43 | 88.46 | 96.97 |
| Inria | DPT (DINOv2 ViT-B) | 82.40 | 90.35 | 90.96 | 89.74 | 97.36 |
</details>

### Does downsampling cost detail?

U-Net without any pooling, at about the same compute (0.8 M parameters):

| Model | Receptive field | Massachusetts IoU | WHU IoU |
|---|---|---|---|
| U-Net | same as `unet_nods` | 73.30 | 89.74 |
| No downsampling, dilated (`unet_nods`) | same as U-Net | 72.43 | 88.57 |
| No downsampling, no dilation (`unet_flat`) | 37 px | 69.80 | 83.55 |

Keeping full resolution did not sharpen outlines: on Massachusetts, errors within 1 m of building outlines are about the same for all three (0.60-0.62 M pixels). U-Net's skip connections already carry full-resolution features to the decoder. The dilated variant does recover more of the smallest buildings there (pixel recall under 50 m2: 45.2 vs 41.4), but loses more through false positives away from buildings. The variants also have about 40x fewer parameters than U-Net (0.8 M vs 31.0 M), so the gap mixes the effect of downsampling with that of model capacity.

## Correct and wrong regions

`bseg.plot_scenes` scores every window of every test scene and zooms into the top windows (two per case, from different scenes): the highest local IoU among windows with at least 15% building, the most false-positive pixels, and the most false-negative pixels. The yellow box marks the window in its scene.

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
scripts/             download, single run, per-GPU job queue, full pipeline
tests/               unit tests (python -m pytest -q tests)
```
