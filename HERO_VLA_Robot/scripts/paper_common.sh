# paper_train.sh / paper_eval.sh 공통 설정
DS=local/sim_pos_r500; N_EP=500; STEPS=100000; SAVE=5000; EVAL_EVERY=20000
NAME=paper_pos_r500_100000st_bs64; OUT=$P/outputs/sim/$NAME
n_eps() { python -c "import json;print(json.load(open('$P/data/$DS/meta/info.json'))['total_episodes'])" 2>/dev/null || echo 0; }
# 다른 사용자 작업과 겹치지 않도록, 우리 것이 아닌 GPU 프로세스가 하나도 없을 때까지 기다린다 (uid로 비교)
others_on_gpu() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r pid; do
    u=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -n "$u" ] && [ "$u" != "$(id -u)" ] && echo x; done | grep -q x
}
# 막 시작한 프로세스가 아직 안 보일 수 있으므로 1분 간격 두 번 연속 비어 있어야 통과
wait_free_gpus() {
  while true; do
    wait_free_gpus_once; sleep 60; others_on_gpu || return 0
  done
}
wait_free_gpus_once() {
  local first=1
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r pid; do
          u=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -n "$u" ] && [ "$u" != "$(id -u)" ] && echo x; done | grep -q x; do
    [ $first = 1 ] && echo "[$(date '+%m-%d %H:%M')] waiting for other users' GPU jobs to finish" | tee -a "$P/logs/paper_train.log"
    first=0; sleep 120
  done
}
