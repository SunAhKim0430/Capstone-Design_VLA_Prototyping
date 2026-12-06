#!/usr/bin/env bash
# [tmux paper:f] 실패 진단(§6d)에 따른 교정 시연 추가. E2와 같은 설정 (150k, 배치 64, VLM 고정, fp32).
#   F: 로봇 500 + 닫기 전 교정 250 + 다시 잡기 250 + 사람 1500, 150k  → E2(86.5%)와 비교
#   교정 시연: sim/gen_regrasp.py (--mode correct / regrasp). 빗나가는 구간은 기록하지 않고 바로잡는 구간만 기록.
# 끊겨도 이어서: 5k마다 저장, 자동 재개, `bash scripts/run_f.sh` 다시 실행하면 끝난 단계는 건너뜀.
set -uo pipefail
P=$(cd "$(dirname "$0")/.." && pwd); source "$P/env.sh"; export SIM_TASK=position
source "$P/scripts/paper_common.sh"
D=$P/data/local
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$P/logs/run_f.log"; }

check_ds() {  # check_ds <repo> <expected episodes>
  python - <<PY
import json, pandas as pd
i = json.load(open("$P/data/$1/meta/info.json")); t = pd.read_parquet("$P/data/$1/meta/tasks.parquet")
tasks = list(t.index if "task" not in t.columns else t["task"])
assert i["total_episodes"] == $2, f"episodes {i['total_episodes']} != $2"
assert not any(c in x for x in tasks for c in ["red", "green", "blue"]), f"color instruction: {tasks}"
print("$1 OK:", i["total_episodes"], "episodes", i["total_frames"], "frames", len(tasks), "tasks")
PY
}

eval400() {  # eval400 <ckpt dir> <out dir> <label> <nas...>: 에피소드 0-399, nas마다 4조각, GPU 4장에 고르게
  local ck=$1 out=$2 label=$3; shift 3; local g=0
  for nas in "$@"; do
    for r in "0 100" "100 200" "200 300" "300 400"; do set -- $r
      [ -f "$out/eval400_nas${nas}_part$1/summary.json" ] && continue
      (cd "$P/sim" && CUDA_VISIBLE_DEVICES=$g python eval_policy.py --n_action_steps $nas --policy_path "$ck" \
        --n_episodes 400 --ep_start $1 --ep_end $2 --n_videos 3 --label "$label nas$nas" \
        --out "$out/eval400_nas${nas}_part$1") > "$P/logs/eval_${label}_nas${nas}_part$1.log" 2>&1 &
      g=$(( (g + 1) % 4 ))
    done
  done
  wait
}
report400() {  # report400 <out dir> <label> <nas...>
  local out=$1 label=$2; shift 2
  for nas in "$@"; do
    log "$label 400 nas$nas: $(python "$P/scripts/merge_eval.py" "$out/eval400_nas$nas" "$out"/eval400_nas${nas}_part{0,100,200,300} 2>&1 | tail -1 | python -c "import sys,json;d=json.loads(sys.stdin.read());print(d['success_rate'],'wrong',d['wrong_pick_rate'])" 2>&1)"
  done
}

# 저장 도중 끊긴 체크포인트(파일 누락)는 지우고, last를 온전한 직전 체크포인트로 돌린다
ck_ok() { local c=$1; for f in pretrained_model/model.safetensors pretrained_model/train_config.json \
  training_state/optimizer_state.safetensors training_state/scheduler_state.json training_state/training_step.json; do
  [ -s "$c/$f" ] || return 1; done; }
fix_last() {  # fix_last <out dir>
  local cks=$1/checkpoints; [ -d "$cks" ] || return 0
  for c in $(ls -d "$cks"/[0-9]* 2>/dev/null | sort -r); do
    if ck_ok "$c"; then
      [ "$(readlink "$cks/last")" = "$(basename "$c")" ] || { ln -sfn "$(basename "$c")" "$cks/last"; log "last -> $(basename "$c") (fixed)"; }
      return 0
    fi
    log "broken checkpoint removed: $c"; rm -rf "$c"
  done
  rm -f "$cks/last"   # 온전한 체크포인트 없음 → 처음부터
}

train() {  # train <name> <ds> <steps>
  local name=$1 ds=$2 steps=$3 out=$P/outputs/sim/$1
  local final="$out/checkpoints/$(printf %06d $steps)/pretrained_model/model.safetensors"
  [ -f "$final" ] && { log "$name already trained"; return 0; }
  for try in 1 2 3 4 5 6; do
    [ $try -gt 1 ] && wait_free_gpus
    fix_last "$out"
    if [ -f "$out/checkpoints/last/pretrained_model/train_config.json" ]; then
      log "$name resume (try $try) from $(readlink "$out/checkpoints/last")"
      ARGS=(--resume=true --config_path="$out/checkpoints/last/pretrained_model/train_config.json")
    else
      log "$name train start (try $try, $ds, $steps steps)"; rm -rf "$out"
      ARGS=(--policy.path=lerobot/smolvla_base --dataset.repo_id=$ds --dataset.root="$P/data/$ds"
        --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
        --batch_size=16 --steps=$steps --save_freq=5000 --log_freq=200 --num_workers=6 --seed=1000
        --output_dir="$out" --job_name=sim_$name
        --policy.optimizer_lr=1e-4 --policy.scheduler_warmup_steps=1000
        --policy.scheduler_decay_steps=$steps --policy.scheduler_decay_lr=2.5e-6
        --policy.device=cuda --policy.push_to_hub=false)
    fi
    accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision no --dynamo_backend no \
      "$(which lerobot-train)" "${ARGS[@]}" >> "$P/logs/train_$name.log" 2>&1
    # 디스크 정리: 20k 배수와 마지막 것만 남김
    local last; last=$(basename "$(readlink -f "$out/checkpoints/last")" 2>/dev/null)
    for d in "$out"/checkpoints/[0-9]*; do local b; b=$(basename "$d")
      [ "$b" = "$last" ] || [ $((10#$b % 20000)) -eq 0 ] || rm -rf "$d"; done
    [ -f "$final" ] && { log "$name train DONE"; return 0; }
    log "$name train exited before finishing; retry in 2 min"; sleep 120
  done
  log "$name train FAILED"; return 1
}

midcheck() {  # midcheck <name> <steps> <ck...>: 학습 중 체크포인트가 생기면 10 step 재관측 50회 (GPU 3, 백그라운드)
  local name=$1 steps=$2 out=$P/outputs/sim/$1; shift 2
  local final="$out/checkpoints/$(printf %06d $steps)/pretrained_model/model.safetensors"
  for ck in "$@"; do
    while [ ! -f "$out/checkpoints/$ck/pretrained_model/model.safetensors" ]; do
      [ -f "$final" ] && return; sleep 120; done
    [ -f "$out/eval_${ck}_nas10/summary.json" ] && continue
    sleep 60
    (cd "$P/sim" && CUDA_VISIBLE_DEVICES=3 python eval_policy.py --n_action_steps 10 \
      --policy_path "$out/checkpoints/$ck/pretrained_model" --n_episodes 50 --n_videos 0 \
      --label "$name $ck nas10" --out "$out/eval_${ck}_nas10") > "$P/logs/eval_${name}_${ck}.log" 2>&1
    log "$name $ck nas10 (50회): $(python -c "import json;d=json.load(open('$out/eval_${ck}_nas10/summary.json'));print(d['success_rate'], 'wrong', d['wrong_pick_rate'])" 2>&1)"
  done
}

log "=== F start"
cd "$P/sim"
GEN=()
gen() {  # gen <mode> <n> <repo> <seed>
  check_ds local/$3 $2 > /dev/null 2>&1 && return
  python gen_regrasp.py --mode $1 --n_episodes $2 --repo_id local/$3 --seed $4 --overwrite > "$P/logs/gen_$3.log" 2>&1 &
  GEN+=($!)
}
gen correct 250 sim_pos_correct250 3000000
gen regrasp 125 sim_pos_regrasp125a 2000000
gen regrasp 125 sim_pos_regrasp125b 2100000
cd "$P"
for pid in "${GEN[@]}"; do wait $pid; done
for r in "sim_pos_correct250 250" "sim_pos_regrasp125a 125" "sim_pos_regrasp125b 125"; do set -- $r
  check_ds local/$1 $2 >> "$P/logs/run_f.log" 2>&1 || { log "data check FAILED: $1"; exit 1; }
  log "$1: $(tr -d '\n ' < "$D/$1_stats.json" | cut -c1-200)"
done
DSF=local/sim_pos_cotrain_r500c250g250_h1500
if ! check_ds $DSF 2500 >> "$P/logs/run_f.log" 2>&1; then
  ids=""; roots=""
  for h in sim_pos_r500 sim_pos_correct250 sim_pos_regrasp125a sim_pos_regrasp125b sim_pos_h500 sim_pos_h500_s600000 sim_pos_h500_s700000; do
    ids="$ids${ids:+, }'local/$h'"; roots="$roots${roots:+, }'$D/$h'"; done
  rm -rf "$P/data/$DSF"
  lerobot-edit-dataset --new_repo_id $DSF --new_root "$P/data/$DSF" \
    --operation.type merge --operation.concatenate_videos false \
    --operation.repo_ids "[$ids]" --operation.roots "[$roots]" > "$P/logs/prep_f.log" 2>&1
  check_ds $DSF 2500 >> "$P/logs/run_f.log" 2>&1 || { log "merge FAILED: $DSF"; exit 1; }
fi
log "F data ready: $(tail -1 "$P/logs/run_f.log")"

F=f_r500c250g250h1500_150000st_bs64
wait_free_gpus
midcheck $F 150000 060000 120000 &
train $F $DSF 150000 || exit 1
wait
grep -q "$F 400 nas10" "$P/logs/run_f.log" || eval400 "$P/outputs/sim/$F/checkpoints/150000/pretrained_model" "$P/outputs/sim/$F" $F 50 20 10
report400 "$P/outputs/sim/$F" $F 50 20 10

# 실패 진단 (50 step, --diag)
S=$P/outputs/sim; g=0
for r in "0 100" "100 200" "200 300" "300 400"; do set -- $r
  o=$S/$F/diag_nas50_part$1; [ -f "$o/summary.json" ] && continue
  (cd "$P/sim" && CUDA_VISIBLE_DEVICES=$g python eval_policy.py --n_action_steps 50 \
    --policy_path "$S/$F/checkpoints/150000/pretrained_model" --n_episodes 400 --ep_start $1 --ep_end $2 \
    --n_videos 0 --fail_videos 4 --diag --label "$F nas50" --out "$o") > "$P/logs/diag_${F}_$1.log" 2>&1 &
  g=$((g + 1))
done
wait
python "$P/scripts/analyze_fail.py" "$S/$F/diag_nas50_part" > "$S/fail_analysis_f.txt" 2>&1
log "=== F ALL DONE"
