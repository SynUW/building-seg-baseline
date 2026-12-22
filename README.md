# Building segmentation baseline

U-Net baselines for building extraction from aerial imagery, with one pipeline for three public benchmarks: data download and tiling, training, and pixel-level evaluation.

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

| Dataset | Model | IoU | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Massachusetts | U-Net (ResNet-34) | 72.09 | 83.78 | 83.97 | 83.60 |
| Massachusetts | U-Net | **73.30** | **84.60** | **84.83** | 84.36 |
| Massachusetts | U-Net, no downsampling (dilated) | 72.43 | 84.01 | 83.14 | **84.90** |
| Massachusetts | U-Net, no downsampling, no dilation | 69.80 | 82.21 | 81.98 | 82.45 |
| WHU aerial | U-Net (ResNet-34) | 89.18 | 94.28 | 94.39 | 94.18 |
| WHU aerial | U-Net | **89.74** | **94.59** | **94.81** | **94.38** |
| WHU aerial | U-Net, no downsampling (dilated) | 88.57 | 93.94 | 93.68 | 94.20 |
| WHU aerial | U-Net, no downsampling, no dilation | 83.55 | 91.04 | 89.32 | 92.83 |
| Inria | U-Net (ResNet-34) | **78.20** | **87.77** | **87.89** | 87.64 |
| Inria | U-Net | 77.87 | 87.56 | 87.26 | **87.85** |

Inria per city (IoU, %):

| Model | Austin | Chicago | Kitsap | Tyrol-w | Vienna |
|---|---|---|---|---|---|
| U-Net (ResNet-34) | 80.72 | 71.82 | 69.34 | 80.05 | 82.50 |
| U-Net | 81.14 | 71.29 | 69.14 | 80.08 | 81.94 |

- **Pretraining**: the from-scratch U-Net beats the ImageNet ResNet-34 U-Net on Massachusetts (+1.2 IoU) and WHU (+0.6); on Inria, the largest training set, the two are within 0.4.
- **Downsampling**: removing all pooling but keeping the receptive field through dilation (`unet_nods`, 0.8 M parameters, about 40x fewer than `unet`) costs 0.9 IoU on Massachusetts and 1.2 on WHU. Removing the dilation as well (`unet_flat`, 37 px receptive field) costs 3.5 on Massachusetts and 6.2 on WHU. On Massachusetts, errors within 1 m of building outlines are the same for all four models (0.60-0.62 M pixels). The no-downsampling models lose mostly through extra false positives away from buildings, i.e. semantic confusion, which needs wide context and deep, wide features rather than finer detail.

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
