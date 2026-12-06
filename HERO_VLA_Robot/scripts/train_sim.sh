#!/usr/bin/env bash
# 시뮬레이션 비교 실험용 SmolVLA 학습.
# 사용: scripts/train_sim.sh <조건이름> <GPU번호> <에피소드수> [steps] [seed] [peak_lr]
#   예: scripts/train_sim.sh r50  0 50
#       scripts/train_sim.sh r150 1 150
# 같은 데이터셋(local/sim_bottles_r150)의 앞 N개 에피소드만 사용하므로
# R50 ⊂ R150 이 보장되고, 다른 학습 설정은 모두 동일하다.
# 인간 영상 조건(R50+H…)은 DS 환경변수로 합친 데이터셋을 주고 에피소드 수를 all로 둔다:
#   DS=local/sim_cotrain_r50_h250 scripts/train_sim.sh r50h250 1 all
# 추가 학습 인자는 EXTRA 환경변수로 넘긴다 (예: EXTRA="--policy.train_expert_only=false")
set -euo pipefail
NAME=$1; GPU=$2; N=$3; STEPS=${4:-20000}; SEED=${5:-1000}; LR=${6:-1e-4}
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT_DIR/env.sh"

DS=${DS:-local/sim_bottles_r150}
if [ "$N" = all ]; then EP_ARG=(); else EP_ARG=(--dataset.episodes="[$(seq -s, 0 $((N - 1)))]"); fi
OUT="$ROOT_DIR/outputs/sim/${NAME}_${STEPS}st_lr${LR}_s${SEED}"

CUDA_VISIBLE_DEVICES=$GPU lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$DS" \
  --dataset.root="$ROOT_DIR/data/$DS" "${EP_ARG[@]}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps="$STEPS" --save_freq="$STEPS" --log_freq=100 \
  --num_workers=8 --seed="$SEED" \
  --output_dir="$OUT" --job_name="sim_${NAME}_${STEPS}st_lr${LR}_s${SEED}" \
  --policy.optimizer_lr="$LR" --policy.scheduler_decay_steps="$STEPS" \
  --policy.device=cuda --policy.push_to_hub=false ${EXTRA:-}
