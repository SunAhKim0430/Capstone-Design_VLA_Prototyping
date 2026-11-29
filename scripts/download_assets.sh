#!/bin/bash
# Download the public assets used by training and evaluation (needs the `hf` CLI: pip install -U huggingface_hub).
#   bash scripts/download_assets.sh [models] [data] [policies] [rollouts]
set -eo pipefail
source scripts/env.sh
items=${*:-models data}
for item in ${items}; do
    case ${item} in
        models)
            hf download Qwen/Qwen3-VL-2B-Instruct --local-dir ${MODELS_DIR}/Qwen3-VL-2B-Instruct
            hf download facebook/vjepa2-vitl-fpc64-256 --exclude "original/*" --local-dir ${MODELS_DIR}/vjepa2-vitl-fpc64-256
            hf download ginwind/VLA-JEPA --include "Pretrain/*" --local-dir ${MODELS_DIR}/VLA-JEPA
            ln -sf ${MODELS_DIR}/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt ${VLA_JEPA_PRETRAIN} ;;
        data)   # LeRobot-format LIBERO demonstrations used for fine-tuning
            for s in libero_spatial libero_object libero_goal libero_10; do
                hf download --repo-type dataset IPEC-COMMUNITY/${s}_no_noops_1.0.0_lerobot \
                    --local-dir ${LIBERO_DATA}/${s}_no_noops_1.0.0_lerobot
                cp examples/LIBERO/modality.json ${LIBERO_DATA}/${s}_no_noops_1.0.0_lerobot/meta/
            done ;;
        policies)  # the 18 fine-tuned policies of the paper
            hf download ${HF_POLICY_REPO:-Kong27/KSC2026_VLA_position_tracking} --local-dir ${REPO_ROOT}/checkpoints ;;
        rollouts)  # all rollout logs of the paper (5 GB)
            hf download Kong27/KSC2026_VLA_position_tracking_rollouts --repo-type dataset --local-dir ${REPO_ROOT}/rollouts ;;
        *) echo "unknown item ${item}"; exit 1 ;;
    esac
done
