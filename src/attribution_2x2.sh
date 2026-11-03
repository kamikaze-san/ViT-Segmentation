#!/bin/bash
# E35: what the pseudo-label gain is built on. ViT-S LoRA r16 all-6, the exact recipe of vits_lora_r16 (C, 12,068 real,
# Kaggle 0.90063) and its round-1 pseudo student (D, + 3,402 teacher-labelled test images, 0.90380; pseudo_swaps.sh).
# Three new runs, one at a time:
#   A  train8666 (stratified random 8,666 of train12k, make_subset_split.py), no pseudo, seed 0
#   B  train8666 + the 3,402 round-1 pseudo labels = 12,068 strips, seed 0
#   C' train12k, seed 1 - C rerun with another seed: the Kaggle noise floor, never measured
# Readings: C-A = +3,402 real train images; B-A = +3,402 teacher-labelled test images (same count added);
# B vs C = test images replacing train images at equal count; D-B vs C-A = whether the two add up; |C'-C| = noise.
# All judged as Kaggle solo submissions at the solo config (as C, D and the E22 self-trained model).
# Usage: attribution_2x2.sh
set -u
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
ALL6="q_proj k_proj v_proj o_proj up_proj down_proj"
[ -f ../data/processed/train8666_ids.csv ] || { echo "REFUSING TO RUN: train8666_ids.csv missing (make_subset_split.py)"; exit 1; }
# the recipe's default --init-head (stage-1 frozen-feature conv head, holdout 0.7135, as C and D's logs show) now lives in _backup/
HEAD=_backup/spatial_conv_up4_h1024_wp0.3_dice1.0_ep30.pt
[ -f "../outputs/checkpoints/$HEAD" ] || { echo "REFUSING TO RUN: $HEAD missing"; exit 1; }

run() {   # run <tag> <seed> <split> [extra flags...]
  local TAG=$1 SEED=$2 SPLIT=$3; shift 3
  local L=../outputs/logs/attribution${TAG}.log
  if ls ../outputs/checkpoints/fullft_lr0.0001_g0.85_h1024${TAG}*.pt >/dev/null 2>&1; then
    echo "SKIP: a checkpoint tagged $TAG already exists"; return 0
  fi
  if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 1500 ]; then
    echo "REFUSING TO RUN $TAG: the GPU is busy"; exit 3
  fi
  : > "$L"
  echo "=== attribution $TAG START $(date '+%m-%d %H:%M:%S') | seed $SEED split $SPLIT extra: $* ===" >> "$L"
  python -u train_full_ft.py --bb-lr 1e-4 --gamma 0.85 --hidden 1024 --bs 4 --seed "$SEED" --epochs 10 \
    --save-epochs 10 --augment --aug-strength blackout \
    --train-split "$SPLIT" --val-split holdout \
    --lora-r 16 --lora-alpha 32 --lora-targets $ALL6 \
    --init-head "$HEAD" "$@" --tag "$TAG" >> "$L" 2>&1
  local rc=$?
  echo "=== exit $rc $(date '+%m-%d %H:%M:%S') ===" >> "$L"
  echo "$TAG exit $rc"
}

run _vits_lora_r16_sub8666 0 train8666
run _vits_lora_r16_sub8666_pseudo01 0 train8666 --pseudo-ids ../data/processed/pseudo_ids.csv
run _vits_lora_r16_seed1 1 train12k
echo "=== all three done $(date '+%m-%d %H:%M:%S') ==="
