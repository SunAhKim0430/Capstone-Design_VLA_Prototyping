#!/bin/bash
# Train one policy (one GPU). The paper trains every config with seeds 42, 43 and 44 (30,000 steps, batch 8).
#   bash scripts/train.sh configs/first7.yaml 43
# Output: ${RUNS_ROOT}/<config>_s<seed>/final_model/pytorch_model.pt
set -eo pipefail
cfg=$1; seed=${2:-42}; shift 2 || true
[ -f "$cfg" ] || { echo "usage: bash scripts/train.sh <configs/*.yaml> [seed] [extra overrides]"; exit 1; }
source scripts/env.sh
run_id=$(basename "$cfg" .yaml)_s${seed}
mkdir -p ${RUNS_ROOT}/${run_id}
accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 \
    starVLA/training/train_starvla.py --config_yaml "$cfg" \
    --seed ${seed} --run_id ${run_id} --run_root_dir ${RUNS_ROOT} \
    --framework.qwenvl.base_vlm ${MODELS_DIR}/Qwen3-VL-2B-Instruct \
    --framework.vj2_model.base_encoder ${MODELS_DIR}/vjepa2-vitl-fpc64-256 \
    --datasets.vla_data.data_root_dir ${LIBERO_DATA} \
    --trainer.pretrained_checkpoint ${VLA_JEPA_PRETRAIN} \
    --trainer.save_interval 1000000 \
    "$@" 2>&1 | tee ${RUNS_ROOT}/${run_id}/train.log
