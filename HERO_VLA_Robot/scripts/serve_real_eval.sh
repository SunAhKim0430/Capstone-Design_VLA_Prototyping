#!/usr/bin/env bash
# Serve the two real-robot checkpoints for a blind A/B success-rate test on the SO-101.
#   scripts/serve_real_eval.sh start [gpuA] [gpuB]   # default GPUs 1 2
#   scripts/serve_real_eval.sh status
#   scripts/serve_real_eval.sh stop
#   scripts/serve_real_eval.sh reveal                # prints which model is A / B (after the test!)
#   scripts/serve_real_eval.sh serve <ckptA> [ckptB] [gpuA] [gpuB]
#                                                    # not blind: serve the given checkpoints as A / B
#   CAM_WARP[_model_a|_model_b]=<json> ...                          # warp camera images to the demo viewpoint (policy_server_warp.py)
#   GRIP_LATCH=1 CAM_WARP_model_b=<json> ...          # + keep gripper closed on a held bottle until over the box
#   WROLL_FIX=1 ...                                  # + set wrist_roll state to the target's training mean
#                                                    # (a checkpoint dir or its pretrained_model dir)
#
# model_a listens on 127.0.0.1:7447, model_b on 127.0.0.1:7448 (localhost only; the laptop
# reaches them through an SSH tunnel, see scripts/eval_robot.ps1). Cameras are declared with the
# checkpoint names camera1 (front) / camera2 (wrist); the laptop client renames front/wrist. Which checkpoint is A and
# which is B is drawn at random once and stored in outputs/real/robot_eval/blind_map.json.
set -euo pipefail
P=$(cd "$(dirname "$0")/.." && pwd)
D=$P/outputs/real/robot_eval
MAP=$D/blind_map.json
mkdir -p "$D"
CKPTS=("$P/outputs/real/real_real_viewB_v1_30000st_bs48/checkpoints/last/pretrained_model"
       "$P/outputs/real/real_real_viewB_h1124_v1_30000st_bs48/checkpoints/last/pretrained_model")
NAMES=(robot_only robot_plus_human)

if [ "${1:-}" = serve ]; then
  pm() { [ -d "$1/pretrained_model" ] && echo "$(cd "$1/pretrained_model" && pwd)" || echo "$(cd "$1" && pwd)"; }
  A=$(pm "$2"); B=${3:+$(pm "$3")}
  for m in model_a model_b; do   # running servers keep the old checkpoint: stop them first
    pid=$(cat "$D/$m.pid" 2>/dev/null || true)
    [ -n "$pid" ] && kill "$pid" 2>/dev/null && echo "stopped $m ($pid)"; rm -f "$D/$m.pid"
  done
  sleep 3
  [ -f "$MAP" ] && [ ! -f "$D/blind_map_ab_1130.json" ] && mv "$MAP" "$D/blind_map_ab_1130.json"
  printf '{"model_a": {"name": "A", "path": "%s"},\n "model_b": {"name": "B", "path": "%s"}}\n' "$A" "${B:-}" > "$MAP"
  set -- start "${4:-1}" "${5:-2}"
  [ -n "$B" ] || ONLY_A=1
fi
if [ ! -f "$MAP" ]; then
  if (( RANDOM % 2 )); then a=0; b=1; else a=1; b=0; fi
  printf '{"model_a": {"name": "%s", "path": "%s"},\n "model_b": {"name": "%s", "path": "%s"}}\n' \
    "${NAMES[$a]}" "${CKPTS[$a]}" "${NAMES[$b]}" "${CKPTS[$b]}" > "$MAP"
fi
path_of() { python3 -c "import json,sys;print(json.load(open('$MAP'))[sys.argv[1]]['path'])" "$1"; }

write_yaml() {  # <deployment> <checkpoint> <port> <out>
  cat > "$4" <<EOF
deployment: $1
model:
  repo_or_path: $2
  device: cuda
execution:
  supported_modes: [chunk, rtc_guided]   # rtc_guided: smooth joins between action chunks
  action_fps: 30.0
  action_deadline_s: 5.0
  idle_timeout_s: 10.0
  warmup_calls: 2
language:
  enabled: false
zenoh:
  mode: peer
  listen_endpoints: [tcp/127.0.0.1:$3]
semantics: so101-degrees-gripper-percent-v1
robot_type: so101_follower
features:
  - name: observation.state
    shape: [6]
    dtype: float32
    names: [shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos, gripper.pos]
    semantics: so101-degrees-gripper-percent-v1
  - name: observation.images.camera1
    shape: [480, 640, 3]
    dtype: uint8
    kind: rgb
    semantics: rgb-front-table-v1
  - name: observation.images.camera2
    shape: [480, 640, 3]
    dtype: uint8
    kind: rgb
    semantics: rgb-wrist-v1
action_feature:
  name: action
  shape: [6]
  dtype: float32
  names: [shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos, gripper.pos]
  semantics: so101-degrees-gripper-percent-v1
EOF
}

case "${1:-}" in
  start)
    source "$P/env.sh"
    GA=${2:-1}; GB=${3:-2}
    for spec in "model_a 7447 $GA" "model_b 7448 $GB"; do
      set -- $spec
      [ -n "${ONLY_A:-}" ] && [ "$1" = model_b ] && continue
      if [ -f "$D/$1.pid" ] && kill -0 "$(cat "$D/$1.pid")" 2>/dev/null; then echo "$1 already running"; continue; fi
      write_yaml "$1" "$(path_of "$1")" "$2" "$D/$1.yaml"
      W=CAM_WARP_$1; W=${!W:-${CAM_WARP:-}}   # CAM_WARP (both) or CAM_WARP_model_a / CAM_WARP_model_b
      if [ -n "$W${GRIP_LATCH:-}${WROLL_FIX:-}" ]; then SRV=(python "$P/scripts/policy_server_warp.py"); else SRV=(lerobot-policy-server); fi
      CAM_WARP=$W CUDA_VISIBLE_DEVICES=$3 setsid nohup "${SRV[@]}" --config_path="$D/$1.yaml" \
        > "$D/$1.log" 2>&1 < /dev/null &
      echo $! > "$D/$1.pid"
      echo "$1: port $2, GPU $3, pid $!, log $D/$1.log"
    done ;;
  status)
    for m in model_a model_b; do
      pid=$(cat "$D/$m.pid" 2>/dev/null || true)
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then st=running; else st=stopped; fi
      echo "$m: $st | $(grep -aE 'ready|admitted|session|ERROR|Error' "$D/$m.log" 2>/dev/null | tail -1 | cut -c1-150)"
    done ;;
  stop)
    for m in model_a model_b; do
      pid=$(cat "$D/$m.pid" 2>/dev/null || true)
      [ -n "$pid" ] && kill "$pid" 2>/dev/null && echo "stopped $m ($pid)"
      rm -f "$D/$m.pid"
    done ;;
  reveal) cat "$MAP" ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac
