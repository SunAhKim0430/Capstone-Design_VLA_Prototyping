# [경진대회]HERO_VLA_Robot

**HERO = Human Experience to Robot Operation**

사람이 손으로 한 시연 영상(Human Experience)을 로봇 행동 데이터로 바꿔, 로봇 시연과 함께 VLA를 학습시키고
실제 로봇 동작(Robot Operation)으로 이어지게 하는 프로젝트입니다.

- **과제:** 테이블 위 병 3개 중 지시문으로 지정한 병(`put the leftmost / middle / rightmost bottle in the box`)을
  집어 트레이에 넣는다. 복약 보조 시나리오를 가정했다.
- **모델:** [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (`lerobot/smolvla_base`에서 fine-tune), [LeRobot](https://github.com/huggingface/lerobot) 0.7.1
- **로봇:** LeRobot SO-101 (실물) / MuJoCo SO-101 (시뮬레이션)
- **카메라:** 고정 전면 카메라(RealSense) + 손목 카메라

<p align="center"><img src="docs/figures/setup_illustration/setup.png" width="420"></p>

## 핵심 아이디어: 사람 영상 → 로봇 행동

```
사람 손 시연 영상 (RGB-D, 로봇과 같은 고정 카메라 시점)
  → 손 관절 21개 추적 (MediaPipe) + depth로 3D 복원
  → ChArUco 보드로 카메라 → 로봇 좌표 변환
  → 엄지·검지 사이 "쥐는 점" → SO-101 IK → 관절 각도, 손 벌림 → 그리퍼
  → 로봇 데이터와 같은 피처/단위의 LeRobot 데이터셋 (지시문 앞에 [human] 태그)
  → 로봇 시연과 함께 SmolVLA co-training
```

## 시뮬레이션 결과

학습에 쓰지 않은 장면 400개에서 측정한 성공률입니다. 회색은 로봇 시연만, 초록은 사람 시연을 추가한 경우입니다
(교정 = 빗나간 뒤 바로잡는 동작을 담은 로봇 시연). 사람 데이터는 모든 설정에서 성공률을 올렸고, 로봇 데이터가 적을수록 효과가 컸습니다.

<p align="center"><img src="docs/figures/human_effect/human_all.png" width="560"></p>

| 시뮬레이션 환경 | 병을 옮기는 로봇 | 위에서 본 장면 |
|---|---|---|
| <img src="docs/figures/sim_env_overview.png" width="260"> | <img src="docs/figures/sim_robot_carrying_bottle.png" width="260"> | <img src="docs/figures/sim_top_down.png" width="260"> |

## 폴더 구성

```
sim/                    MuJoCo 시뮬레이션
  bottle_env.py           SO-101 병 옮기기 환경 + 스크립트 전문가 (행동 단위는 실물과 같음: degree, gripper 0~100)
  gen_dataset.py          전문가 시연 → LeRobot 데이터셋
  gen_regrasp.py          교정 시연 (닫기 전 위치 교정 / 다시 잡기)
  human_demo.py           시뮬레이터 속 "사람 손" 시연 → 손 pose(잡음 포함) → 리타게팅
  gen_human_dataset.py    사람 손 시연 → LeRobot 데이터셋
  eval_policy.py          학습된 정책의 폐루프 평가 (평가 시드 고정), diag_rollout.py: 실패 유형 진단
  live_view.py            브라우저로 시뮬레이션 실시간 보기 (MJPEG)
  so101_model/            SO-101 MJCF (MuJoCo Menagerie 기반, Apache-2.0) + 병/트레이/사람 손 장면
scripts/
  [로봇 노트북, Windows]  laptop_setup.ps1, prep_shoot.ps1, record_robot.ps1 (로봇 시연 녹화), record_human.py (사람 시연 녹화),
                          place_bottles.py, align_cameras.py, wrist_align.py (카메라·병 배치 맞추기), make_charuco.py (보정 보드),
                          eval_robot.ps1 (실물 블라인드 A/B 평가)
  [서버: 데이터]          check_session.py, review_robot_session.py (세션 점검), build_real_dataset.py (로봇 시연),
                          human_hand_track.py + build_human_dataset.py (사람 영상 → 로봇 행동), trim_idle.py, wroll_fix.py,
                          merge_local.py, split_heldout.py, make_cotrain_data.sh
  [서버: 학습·추론]       train_sim.sh, train_real.sh, instr_aug.py + train_aug.py (지시문 바꿔 쓰기 증강), run_f.sh (최종 시뮬 모델 레시피),
                          serve_real_eval.sh, policy_server_warp.py (원격 추론 서버)
  [평가·분석]             compare.py (Wilson CI, Fisher 검정), merge_eval.py, analyze_fail.py, compare_demos.py, eval_heldout.py, eval_language.py
demo/                   데모 사이트 (녹화본 재생 / 실시간 시뮬레이션 / 문장 입력) — demo/README.md
configs/policy_server.yaml  lerobot-policy-server 설정 예시
calib/                  ChArUco 보드 규격(charuco_board.json)과 인쇄용 PDF
docs/figures/           그림
```

## 설치

모든 도구와 패키지를 이 폴더 안에만 설치합니다 (`env.sh`가 `.tools/`, `.cache/`, `lerobot/.venv`를 씀).

```bash
git clone https://github.com/huggingface/lerobot && cd lerobot && git checkout 45a0756   # LeRobot 0.7.1
uv sync --extra smolvla --extra feetech --extra intelrealsense && cd ..
source env.sh
mkdir -p models && curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

서버 GPU 드라이버가 CUDA 12.x이면 PyTorch를 CUDA 12 빌드로 바꿔 설치합니다.
`uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1" "torchvision==0.29.1+cu126"`

## 사용법

**시뮬레이션**

```bash
source env.sh
python sim/gen_dataset.py --n_episodes 150 --repo_id local/sim_bottles_r150 --seed 0
(cd sim && python gen_human_dataset.py --n_episodes 250 --repo_id local/sim_human_h250)
scripts/make_cotrain_data.sh 50 local/sim_human_h250 local/sim_cotrain_r50_h250   # 로봇 50 + 사람 250
scripts/train_sim.sh r50 0 50                                                       # <이름> <GPU> <에피소드 수>
(cd sim && python eval_policy.py --policy_path ../outputs/sim/<run>/checkpoints/last/pretrained_model \
    --n_episodes 50 --out ../outputs/sim/<run>/eval)
python scripts/compare.py outputs/sim/<runA>/eval outputs/sim/<runB>/eval
python sim/live_view.py --policy_path ...   # → http://localhost:8765
```

**실물 로봇**

1. 로봇 노트북: `laptop_setup.ps1` → `lerobot-calibrate` → `record_robot.ps1`(로봇 시연), `record_human.py`(같은 카메라 시점의 사람 시연, ChArUco 보드 포함)
2. 서버: `build_real_dataset.py` → `human_hand_track.py` → `build_human_dataset.py` → `trim_idle.py`, `wroll_fix.py` → `merge_local.py`
3. 학습: `scripts/train_real.sh` (`AUG=1`이면 지시문 증강)
4. 추론: 서버에서 `serve_real_eval.sh start`, 노트북에서 SSH 터널 후 `eval_robot.ps1 -Follower COM3`

**데모 사이트:** `python demo/server.py` (녹화본) 또는 `python demo/server.py --live` (실시간) → `http://localhost:8790`

## 라이선스

`sim/so101_model/`은 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)의 SO-101 모델(Apache-2.0, `sim/so101_model/LICENSE`)을 바탕으로 장면을 추가한 것입니다.
나머지 코드는 Apache-2.0으로 공개합니다.
