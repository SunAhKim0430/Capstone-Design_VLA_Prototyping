# 복약 보조 로봇 데모 사이트

약 버튼 → 위치 지시문(`put the leftmost bottle in the box`) → SmolVLA가 병을 집어 트레이에 놓는 장면을
전체 뷰 / 손목 뷰 영상, 궤적, 실행 로그와 함께 보여 준다.

```bash
source env.sh
python demo/server.py                                   # 녹화본 재생 (GPU 불필요)
CUDA_VISIBLE_DEVICES=0 python demo/server.py --live     # + 실시간 시뮬레이션 (정책을 서버에서 바로 실행)
```
→ 브라우저에서 `http://localhost:8790` (VS Code 원격 SSH면 포트 자동 포워딩)

- `--live`로 켜면 페이지가 실시간 모드로 열린다. 약을 누르면 서버 GPU에서 정책이 바로 돌고 화면·로그가 스트리밍된다.
  "약 배치 바꾸기"로 학습·평가에 쓰지 않은 새 병 배치(seed 100000~)를 뽑아 바로 시험할 수 있다. 누적 성공 횟수도 표시한다.
- **문장 입력 탭** (실시간 모드 전용): 기본은 입력한 문장을 **그대로** 정책에 넣는다. `?norm=1`이면 문장에서 위치·색·약 이름(`config.json`의 `name`, `aliases`)을 찾아
  `put the {leftmost|middle|rightmost} bottle in the box`로 바꿔 정책에 넣는다 (`sim_runner.normalize_instruction`). 한국어도 된다.
  단어를 못 찾거나 서로 다른 병을 가리키는 단어가 섞이면 ("왼쪽 말고 오른쪽") 실행하지 않는다.
  (변환 모드에서는 언어 이해를 규칙이 담당한다.)
  - 예시 목록 옆 숫자는 **VLA 자체 정답률** (원문 그대로 넣었을 때, `media/instr_probe.json`).
    80% 미만은 연하게 "학습 중"(바꿔 쓴 문장으로 재학습 예정), 학습해도 VLA 혼자 못 풀 문장은 "불가능 예상"(`app.js`의 `EXAMPLES` 4번째 칸에 이유)으로 표시한다.
  - API: `POST /api/parse {"instruction"}` (변환만), `POST /api/run {"instruction", "normalize": true}`
- `?play=left|middle|right` : 열자마자 재생 (발표용 링크) · `?say=문장` : 문장 입력으로 바로 실행 (`&norm=1`이면 학습 문장으로 변환) · `?mode=replay` : 녹화본으로 시작 · `?tab=human`

## 지시문 변형 실험

```bash
CUDA_VISIBLE_DEVICES=1 python demo/instruction_probe.py --variants exact,tray --n 60 --out outputs/sim/instr_probe
python demo/instruction_probe.py --summarize outputs/sim/instr_probe   # summary.json + 표 출력
cp outputs/sim/instr_probe/summary.json demo/web/media/instr_probe.json  # 사이트에 반영
```
같은 평가 장면(seed 10000)에서 문장만 바꿔 실행한다. 중간에 멈춰도 다시 실행하면 이어서 한다.
- 약 이름·용량·복용 시간: `web/config.json`

## 녹화본 다시 만들기

```bash
CUDA_VISIBLE_DEVICES=0 python demo/record_demo.py      # 같은 장면에서 왼/가운데/오른쪽 모두 성공하는 seed를 찾아 저장
```
- 기본 모델: F (`outputs/sim/f_r500c250g250h1500_150000st_bs64`, 10 step 재관측 93.8%)
- 출력: `web/media/robot/{slot}_{front,wrist}.mp4`, `{slot}.json`(텔레메트리), `web/media/manifest.json`
- 사람 시연: `session_20261124_192319`의 실제 영상(위치별 2개) + 시뮬레이션 손 시연 3개를 복사

## 사람 시연 추출 과정 (사람 시연 영상 탭)

```bash
python demo/extract_human.py    # record_demo.py 다음에 실행 (manifest의 human.real을 다시 씀)
```
- `scripts/build_human_dataset.py`와 같은 계산을 다시 하며 프레임별 중간값을 `web/media/human/real_*.json`에 저장한다
  (손 관절 21개, 쥐는 점 깊이, 로봇 좌표, 잡기/놓기 시점, IK 관절 각도, 튀는 값/IK 실패 표시). 잡기·놓기 시점이 학습 로그와 같은지 확인함.
- 그 관절 각도로 시뮬레이션 로봇을 움직인 영상 `real_*_robot.mp4`도 만든다 (병 하나만, 트레이는 손을 놓은 자리로 옮김).
- 학습에 쓴 에피소드를 위치별 2개, 학습에서 빠진 에피소드(잡기/놓기 근처 IK 실패) 1개를 고른다.

## 파일

| 파일 | 내용 |
|---|---|
| `sim_runner.py` | 에피소드를 step 단위로 진행하며 화면(640x480)과 텔레메트리를 만든다. 녹화·실시간 공용 |
| `record_demo.py` | 녹화본 생성 |
| `server.py` | 정적 파일 + 실시간 API (MJPEG 영상, SSE 텔레메트리) |
| `web/` | 사이트 (index.html, style.css, app.js, config.json) |

텔레메트리 한 프레임: `t, ee[xyz], grip(0~100), joints[5], bottle[xyz], phase, infer_ms?, chunk?[50×xyz], events?`.
실물 로봇으로 바꿀 때도 `server.py`의 API와 이 형식을 지키면 프런트엔드는 그대로 쓸 수 있다.
