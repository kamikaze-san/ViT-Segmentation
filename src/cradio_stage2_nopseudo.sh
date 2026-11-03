#!/bin/bash
# E34: C-RADIO stage 2 WITHOUT the round-1 pseudo labels. Identical to cradio_stage2_posfix.sh (run 2, Kaggle solo
# 0.90766, 6th member of the best ensemble 0.90911) except that --pseudo-ids is dropped: train12k only (12,068 strips
# vs 15,470), so ~17.4 h instead of run 2's 22.3 h. Question: is a C-RADIO trained only on the real labels a better
# 6th member than the pseudo-label one? E32: the three students of the round-1 teacher are the most alike trio on the
# test set (1.5-1.8% of pairs differ vs 2.3-3.8%), swapping the student slot is undetectable, and E21's losses came
# from losing real-label members. Test: replace C-RADIO in the 6-member with this model, rate-matched to V79, same
# ~42 min on Kaggle. Judge at epoch 10, not mid-run (run 2 dipped 0.69 -> 0.56 at epoch 1 and recovered to 0.717).
# The stage-1 head was trained on train12k only, so no pseudo label reaches this model.
# Usage: cradio_stage2_nopseudo.sh [--grad-checkpoint]
set -u
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=../outputs/logs/cradio_stage2_nopseudo.log
TAG=_cradio_so_lora_warm_soft_posfix_nopseudo
HEAD=fullft_lr0.0001_g0.85_h1024_cradio_so_fh10_ep10.pt
[ -f "../outputs/checkpoints/$HEAD" ] || { echo "REFUSING TO RUN: $HEAD missing"; exit 1; }
grep -q "ADAPTER.train_mode_fix()" train_full_ft.py || { echo "REFUSING TO RUN: train_full_ft.py lacks the fix"; exit 1; }
if ls ../outputs/checkpoints/fullft_lr0.0001_g0.85_h1024${TAG}*.pt >/dev/null 2>&1; then
  echo "REFUSING TO RUN: a checkpoint tagged $TAG already exists"; exit 1
fi
if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 1500 ]; then
  echo "REFUSING TO RUN: the GPU is busy"; exit 3
fi
: > "$L"
echo "=== cradio stage 2 nopseudo START $(date '+%m-%d %H:%M:%S') | extra flags: $* ===" >> "$L"
python -u train_full_ft.py --backbone cradio \
  --backbone-path "C:/Users/NewGr/Downloads/ViT Project severstal/severstal/external/C-RADIOv4-SO400M" \
  --lora-r 16 --lora-alpha 32 "$@" --head-arch conv --hidden 1024 --init-head $HEAD \
  --bb-lr 1e-4 --gamma 0.85 --bs 4 --seed 0 --epochs 10 --save-epochs 10 \
  --augment --aug-strength blackout --train-split train12k --val-split holdout \
  --weight-power 0 --target soft --tag $TAG >> "$L" 2>&1
echo "=== exit $? $(date '+%m-%d %H:%M:%S') ===" >> "$L"
