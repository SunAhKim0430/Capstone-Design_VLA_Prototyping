#!/bin/bash
# Evaluate one checkpoint on one LIBERO suite: policy server + logging simulator client on one GPU.
#   bash scripts/eval/run_eval.sh <checkpoint.pt> <suite> <out_dir> [trials_per_task] [-- extra client args]
# Examples (Section 3 of the paper):
#   standard evaluation (10 trials per task):
#     bash scripts/eval/run_eval.sh ckpt.pt libero_object runs/eval/first7_s42/standard/libero_object 10
#   target shift by 3 / 6 / 10 cm (5 initial states per task):
#     bash scripts/eval/run_eval.sh ckpt.pt libero_object runs/eval/first7_s42/shift6/libero_object 5 -- --args.shift-cm 6
#     bash scripts/eval/run_eval.sh ckpt.pt libero_spatial runs/eval/first7_s42/shift6/libero_spatial 5 -- --args.shift-cm 6 --args.shift-relation true
#   controls: distractor shift (Object, 6 / 10 cm) and same-shape bowl shift (Spatial, 6 cm):
#     ... libero_object  <out> 5 -- --args.shift-cm 10 --args.shift-object distractor
#     ... libero_spatial <out> 5 -- --args.shift-cm 6 --args.shift-object twin
#   noise baseline: repeat the standard Object evaluation with the same command into another <out_dir>.
# Slim checkpoints (HuggingFace release) are expanded with ${VLA_JEPA_PRETRAIN}.
set -eo pipefail
ckpt=$1; suite=$2; out=$3; n=${4:-10}
[ -n "$out" ] || { echo "usage: run_eval.sh <checkpoint.pt> <suite> <out_dir> [trials_per_task] [-- extra client args]"; exit 1; }
extra=(); if [ $# -gt 4 ]; then shift 4; [ "$1" = "--" ] && shift; extra=("$@"); fi
source scripts/env.sh
PORT=${PORT:-10093}
mkdir -p "$out"
python deployment/model_server/server_policy.py --ckpt_path "$ckpt" --port ${PORT} --use_bf16 --cuda 0 > "$out/server.log" 2>&1 &
server=$!
trap 'kill ${server} 2>/dev/null || true' EXIT
until grep -q "server running" "$out/server.log"; do
    kill -0 ${server} 2>/dev/null || { tail -n 30 "$out/server.log"; exit 1; }
    sleep 5
done
python scripts/eval/eval_rollout.py --args.pretrained-path "$ckpt" --args.host 127.0.0.1 --args.port ${PORT} \
    --args.task-suite-name ${suite} --args.num-trials-per-task ${n} --args.log-dir "$out" \
    --args.model-tag "$(basename "$(dirname "$(dirname "$out")")")" --args.with_state true "${extra[@]}" 2>&1 | tee -a "$out/eval.log"
