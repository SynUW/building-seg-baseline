#!/usr/bin/env bash
# Download raw building segmentation datasets into $ROOT/raw/<dataset>.
# Usage: bash scripts/download.sh <root> [whu|mass|inria|all]
# Runs at low IO/CPU priority; wget -c makes every step resumable.
set -euo pipefail
ROOT=${1:?root dir}
WHICH=${2:-all}
RAW="$ROOT/raw"
mkdir -p "$RAW"
WGET="ionice -c2 -n7 nice -n 15 wget -c -q --no-check-certificate --tries=20 --timeout=60"

dl_whu() {
  # WHU Building Dataset, aerial imagery subset (0.3 m, 512x512 tiles, train/val/test).
  # Ji, Wei, Lu (2019) IEEE TGRS. http://gpcv.whu.edu.cn/data/building_dataset.html
  mkdir -p "$RAW/whu"
  $WGET -O "$RAW/whu/whu_aerial_tiles.zip" \
    "http://gpcv.whu.edu.cn/data/3.%20The%20cropped%20aerial%20image%20tiles%20and%20raster%20labels.zip"
  echo "[whu] downloaded"
}

dl_mass() {
  # Massachusetts Buildings (1 m, 1500x1500, 137/4/10). Mnih (2013) PhD thesis.
  base="https://www.cs.toronto.edu/~vmnih/data/mass_buildings"
  for split in train valid test; do
    for kind in sat map; do
      d="$RAW/mass/$split/$kind"; mkdir -p "$d"
      curl -sk "$base/$split/$kind/index.html" \
        | grep -oE 'href="[^"]+\.tiff?"' | sed -E 's/href="(.*)"/\1/' \
        | sed -E 's#^http://#https://#; s#//([0-9]+_[0-9]+\.tiff?)$#/\1#' > "$d/urls.txt"
      while read -r u; do
        $WGET -P "$d" "$u"
      done < "$d/urls.txt"
      echo "[mass] $split/$kind $(ls "$d" | grep -c tif) files"
    done
  done
}

dl_inria() {
  # Inria Aerial Image Labeling (0.3 m, 5000x5000, 5 cities x 36 labelled tiles).
  # Maggiori et al. (2017) IGARSS. Academic use, see https://project.inria.fr/aerialimagelabeling/
  mkdir -p "$RAW/inria"
  for i in 1 2 3 4 5; do
    $WGET -P "$RAW/inria" "https://files.inria.fr/aerialimagelabeling/aerialimagelabeling.7z.00$i"
  done
  echo "[inria] downloaded"
}

case "$WHICH" in
  whu) dl_whu ;;
  mass) dl_mass ;;
  inria) dl_inria ;;
  all) dl_mass; dl_whu; dl_inria ;;
  *) echo "unknown dataset $WHICH"; exit 1 ;;
esac
