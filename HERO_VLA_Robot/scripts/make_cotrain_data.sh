#!/usr/bin/env bash
# 로봇 시연 N개 + 사람 시연 데이터셋을 하나의 co-training 데이터셋으로 합친다.
# 사용: scripts/make_cotrain_data.sh <로봇 에피소드 수> <사람 데이터셋 repo_id> <출력 repo_id>
#   예: scripts/make_cotrain_data.sh 50 local/sim_human_h250 local/sim_cotrain_r50_h250
# 로봇 데이터는 ROBOT_BASE(기본 local/sim_bottles_r150)의 앞 N개 에피소드를 쓴다 (R50 기준선과 같은 에피소드).
set -euo pipefail
P=$(cd "$(dirname "$0")/.." && pwd); source "$P/env.sh"
N=$1; HUMAN=$2; OUT=$3
ROBOT_BASE=${ROBOT_BASE:-local/sim_bottles_r150}
ROBOT_SUB="${ROBOT_BASE%_r*}_r${N}"   # 예: local/sim_pos_r500 → local/sim_pos_r100
if [ ! -d "$P/data/$ROBOT_SUB" ]; then
  TOTAL=$(python -c "import json;print(json.load(open('$P/data/$ROBOT_BASE/meta/info.json'))['total_episodes'])")
  DEL="[$(seq -s, "$N" $((TOTAL - 1)))]"
  lerobot-edit-dataset --repo_id "$ROBOT_BASE" --root "$P/data/$ROBOT_BASE" \
    --new_repo_id "$ROBOT_SUB" --new_root "$P/data/$ROBOT_SUB" \
    --operation.type delete_episodes --operation.episode_indices "$DEL"
fi
rm -rf "$P/data/$OUT"
lerobot-edit-dataset --new_repo_id "$OUT" --new_root "$P/data/$OUT" \
  --operation.type merge --operation.concatenate_videos false \
  --operation.repo_ids "['$ROBOT_SUB', '$HUMAN']" \
  --operation.roots "['$P/data/$ROBOT_SUB', '$P/data/$HUMAN']"
python - <<PY
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
m = LeRobotDatasetMetadata("$OUT", root="$P/data/$OUT")
print("merged:", m.total_episodes, "episodes,", m.total_frames, "frames,", len(m.tasks), "tasks")
PY
