#!/usr/bin/env bash
# Downloads COCO 2014 train/val images (~19GB) used by the Karpathy caption splits.
# Usage: bash scripts/download_coco.sh /data/coco
set -euo pipefail
root=${1:?usage: download_coco.sh COCO_ROOT}
mkdir -p "$root"
for split in train2014 val2014; do
  if [ -d "$root/$split" ]; then echo "$split already present"; continue; fi
  wget -c -O "$root/$split.zip" "http://images.cocodataset.org/zips/$split.zip"
  unzip -q "$root/$split.zip" -d "$root"
  rm "$root/$split.zip"
done
ls "$root"
