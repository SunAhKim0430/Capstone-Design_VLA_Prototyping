# Capstone-Design_VLA_Prototyping

서강대학교 캡스톤디자인 2조 프로젝트입니다. VLA(Vision-Language-Action) 모델을 주제로
**KSC 2026 연구 두 편**에서 출발해, 그 결과를 **실제 로봇 프로젝트(HERO_VLA_Robot)** 로 확장했습니다.

| 폴더 | 내용 |
|---|---|
| [`KSC2026_VLA_position_tracking/`](KSC2026_VLA_position_tracking) | 연구 1: VLA의 물체 위치 추종 성능과 LoRA 적용 위치 (KSC 2026) |
| [`KSC2026_VLA_hand_vs_object_labels/`](KSC2026_VLA_hand_vs_object_labels) | 연구 2: 사람 영상 기반 로봇 학습에서 손 중심 vs 물체 중심 행동 라벨 (KSC 2026) |
| [`HERO_VLA_Robot/`](HERO_VLA_Robot) | [경진대회] HERO = **H**uman **E**xperience to **R**obot **O**peration: 사람 손 시연 영상으로 SO-101 로봇을 학습시키는 VLA |

두 KSC 폴더는 원본 레포([kkyongmn/KSC2026_VLA_position_tracking](https://github.com/kkyongmn/KSC2026_VLA_position_tracking),
[najungyeon/KSC2026_VLA_hand_vs_object_labels](https://github.com/najungyeon/KSC2026_VLA_hand_vs_object_labels))를 커밋 이력과 함께 가져온 것입니다.
자세한 내용, 재현 방법, 체크포인트는 각 폴더의 README에 있습니다.

## 전체 흐름

```
연구 1. VLA는 지시한 물체의 "위치"를 따라가는가?              연구 2. 사람 영상의 동작을 어떤 라벨로 로봇에 넘길까?
  (VLA-JEPA, LIBERO, LoRA 위치 비교)                          (LAPA, HOT3D 사람 영상, SIMPLER)
            │                                                           │
            └───────────────────────┬───────────────────────────────────┘
                                    ▼
          HERO_VLA_Robot: 위치로 지정한 병을 집는 실물 SO-101 + 사람 손 시연 co-training
```

## 연구 1. 물체 위치 추종과 LoRA 적용 위치

**시각 언어 행동 모델의 물체 위치 추종 성능 분석: LoRA 적용 위치에 따른 추종률 비교**
(Object-Position Tracking in a VLA: Effects of LoRA Placement)

- VLA-JEPA(Qwen3-VL-2B)를 LIBERO에서 LoRA로 fine-tune하며 LoRA를 넣는 층(앞/중간/뒤 7개 층, 전체 층)을 바꿨다.
- 목표 물체만 3·6·10 cm 옮겼을 때 첫 파지 위치가 얼마나 따라 움직이는지를 **위치 추종률 τ**로 정의했다
  (τ = 1: 물체를 완전히 따라감, τ = 0: 움직이지 않음).
- 앞·중간 층 LoRA가 뒤 층 LoRA보다 τ가 높았고(Object τ: First-7 0.61, Middle-7 0.55, Last-7 0.30),
  τ는 물체를 옮긴 뒤의 성공률과 강하게 상관했다(r = 0.82).
  방해 물체를 옮기면 τ ≈ 0이므로 τ는 지시한 물체에 대한 반응이다.

## 연구 2. 손 중심 vs 물체 중심 행동 라벨

**사람 영상 기반 로봇 학습을 위한 손 중심 및 물체 중심 행동 라벨의 실증적 비교**
(An Empirical Comparison of Hand-Centric and Object-Centric Action Labels for Robot Learning from Human Videos)

- 같은 HOT3D 1인칭 영상에서 **손목의 6-DoF 움직임(손 중심, H)** 과 **조작 물체의 6-DoF 움직임(물체 중심, O)** 을 라벨로 뽑아
  LAPA의 중간 학습 단계로 쓰고, 이후 로봇 데이터로 학습해 SIMPLER(WidowX, 4개 과제)에서 평가했다.
- 어느 라벨도 일관된 우위를 보이지 않았고(평균 성공률 H 50.3%, O 49.1%), 두 조건 모두 로봇 데이터만 쓴 기준선(53.4%)보다 낮았다.
- 사람 영상을 그대로 붙이는 것만으로는 부족하며, **로봇과 사람 데이터 사이의 차이(시점, 행동 공간)를 줄이는 것**이 중요하다는 점을 확인했다.

## HERO_VLA_Robot: 두 연구의 확장

두 연구에서 얻은 질문을 실제 로봇 과제로 옮겼습니다.

- **연구 1 → 과제 설계:** VLA가 지시한 물체의 위치를 따라가는 능력을 실물에서 직접 시험하도록,
  병 3개 중 **위치로 지정한 병**(`put the leftmost / middle / rightmost bottle in the box`)을 집어 트레이에 넣는 과제를 정했다.
- **연구 2 → 사람 데이터 활용:** 1인칭 영상의 추상적 라벨 대신, **로봇과 같은 고정 카메라 시점**에서 사람 손 시연을 찍고
  손 관절(MediaPipe) + depth → 쥐는 점 → SO-101 IK로 **로봇 관절 공간의 행동**을 직접 만들어 로봇 시연과 함께 학습(co-training)했다.
- **모델/로봇:** SmolVLA, LeRobot SO-101(실물) + MuJoCo SO-101(시뮬레이션)
- **시뮬레이션 결과:** 사람 시연을 추가하면 모든 설정에서 성공률이 올랐다
  (로봇 100개: 41.3% → 52.8%, 로봇 500개: 70.5% → 82.3%, 400회 평가, p < 0.001).
  로봇 데이터가 적을수록 효과가 컸다.
- 실물 데이터 수집·변환·학습·원격 추론·평가 파이프라인과 데모 사이트를 포함한다.

자세한 내용은 [`HERO_VLA_Robot/README.md`](HERO_VLA_Robot/README.md)를 참고하세요.

## 참여

Sogang University — SunAh Kim, Kyongmin Kong, Hojeong Kim, Jungyeon Na, Taeho Song, ChaeWon Lee, Du-Seong Chang

This work was supported by the AI-centered University program (RS-2026-0-00036) and the AI Innovation Talent
program (RS-2026-25547954) of the Ministry of Science and ICT and IITP, Korea.

## 라이선스

Apache-2.0 (`LICENSE`). 각 하위 폴더의 `LICENSE`, `THIRD_PARTY_NOTICES.md`, 데이터 라이선스(HOT3D 등)를 따릅니다.
