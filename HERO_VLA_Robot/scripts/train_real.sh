#!/usr/bin/env bash
# Real SO-101 SmolVLA training (robot data only = baseline for later human-video co-training).
# Usage: scripts/train_real.sh <dataset name under data/local> <gpus, e.g. 1,2,3> [steps]
#   scripts/train_real.sh real_viewB_v1 1,2,3 30000
# Same recipe as the best sim run (run_i.sh): SmolVLA base, 16 per GPU, lr 1e-4,
# 1000 warmup, cosine decay to 2.5e-6 over all steps. Checkpoint every 5000 steps.
# Log: logs/train_real_<name>_<steps>st.log
set -euo pipefail
DS=$1; GPUS=$2; STEPS=${3:-30000}; BPG=${BS_PER_GPU:-16}  # env BS_PER_GPU overrides per-GPU batch
P=$(cd "$(dirname "$0")/.." && pwd)
source "$P/env.sh"
# 12-04: NCCL barrier hung with GPU P2P on (both 0,3 and 1,2); P2P off fixes it
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
SUF=""; ENTRY=$(which lerobot-train)
if [ "${AUG:-0}" = 1 ]; then SUF=_aug; ENTRY=$P/scripts/train_aug.py; fi  # env AUG=1: instruction augmentation
NAME=real_${DS}_${STEPS}st_bs$((BPG * NGPU))$SUF
OUT=$P/outputs/real/$NAME
LOG=$P/logs/train_$NAME.log
mkdir -p "$P/outputs/real"

if [ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]; then
  ARGS=(--resume=true --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json")
else
  rm -rf "$OUT"
  ARGS=(--policy.path=lerobot/smolvla_base --dataset.repo_id=local/$DS --dataset.root="$P/data/local/$DS"
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
    --batch_size=$BPG --steps=$STEPS --save_freq=${SAVE_FREQ:-5000} --log_freq=100 --num_workers=6 --seed=1000
    --output_dir="$OUT" --job_name=$NAME
    --policy.optimizer_lr=1e-4 --policy.scheduler_warmup_steps=1000
    --policy.scheduler_decay_steps=$STEPS --policy.scheduler_decay_lr=2.5e-6
    --policy.device=cuda --policy.push_to_hub=false)
fi
echo "[$(date '+%m-%d %H:%M')] start $NAME on GPU $GPUS" >> "$LOG"
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch --main_process_port "${PORT:-29500}" --multi_gpu --num_processes "$NGPU" --num_machines 1 \
  --mixed_precision no --dynamo_backend no "$ENTRY" "${ARGS[@]}" >> "$LOG" 2>&1
echo "[$(date '+%m-%d %H:%M')] exit $NAME" >> "$LOG"
