# Object-Position Tracking in a VLA: Effects of LoRA Placement

**시각 언어 행동 모델의 물체 위치 추종 성능 분석: LoRA 적용 위치에 따른 추종률 비교**

SunAh Kim, Kyongmin Kong, Hojeong Kim, Jungyeon Na, Taeho Song, ChaeWon Lee, Du-Seong Chang (Sogang University)
— Korea Software Congress (KSC) 2026

Code, per-episode data and fine-tuned checkpoints for the paper. We fine-tune [VLA-JEPA](https://github.com/ginwind/VLA-JEPA)
(Qwen3-VL-2B, 28 language-model layers, flow-matching action generator) on LIBERO with LoRA placed in different
layers, and measure how much the policy's first grasp moves when only the target object is moved.

## Position-tracking ratio τ

Move the target object by *d* ∈ {3, 6, 10} cm in an initial state and compare the end-effector position at the
first gripper close with the unshifted run of the same initial state:

$$\tau = \frac{(\mathbf{g}_\delta - \mathbf{g}_0)^\top \mathbf{u}}{d}$$

τ = 1: the first close moved with the object; τ = 0: it did not move in that direction.
τ is computed whether or not the grasp succeeds.

## Main results (from `results/paper_tables.md`)

Six fine-tuning conditions × three training seeds = 18 policies. Same LoRA parameter count (1.61M) for First-, Middle- and Last-7.

| Condition | LoRA layers | Params | Success Object / Spatial / Goal / Long (%) | τ Object | τ Spatial |
|---|---|---|---|---|---|
| Frozen | – | 0 | 56.3 / 53.7 / 57.0 / 8.0 | 0.28 | 0.47 |
| First-7 | 1-7, r16 | 1.61M | 73.7 / 84.0 / 69.3 / 31.7 | 0.61 | 0.64 |
| Middle-7 | 11-17, r16 | 1.61M | 80.0 / 85.7 / 77.0 / 42.0 | 0.55 | 0.64 |
| Last-7 | 22-28, r16 | 1.61M | 69.7 / 76.0 / 64.0 / 12.3 | 0.30 | 0.45 |
| All layers r2 | 1-28, r2 | 0.80M | 70.3 / 84.0 / 73.0 / 26.7 | 0.57 | 0.65 |
| All layers r16 | 1-28, r16 | 6.42M | 90.3 / 89.7 / 83.3 / 52.0 | 0.66 | 0.71 |

- Object τ: First-7 − Last-7 = +0.32 [0.19, 0.44], Middle-7 − Last-7 = +0.26 [0.11, 0.39] (hierarchical bootstrap 95%).
- τ responds to the instructed object: τ − τ_noise > 0 in every condition, |τ_distractor| ≤ 0.02, τ_twin ≈ 0.
- Across the 18 policies τ correlates with success after a 10 cm shift (r = 0.82; partial r = 0.79 controlling for unshifted success).

## Repository layout

```
configs/             training configs of the six conditions (seed given on the command line)
starVLA/             VLA-JEPA training code + layer-restricted LoRA, slim checkpoints, inference-time LoRA switch-off
deployment/          policy server (upstream)
examples/            upstream LIBERO client and model interface
scripts/
  env.sh             paths (models, data, LIBERO) used by every script
  download_assets.sh base models, VLA-JEPA pretrain checkpoint, LIBERO data, released policies and rollouts
  train.sh           train one policy
  eval/              logging LIBERO client (eval_rollout.py) and run_eval.sh (server + client)
  tracking/          target / distractor / same-shape-bowl shifts, spatial-relation rule, compute_tau.py,
                     demonstration target positions
  probe/             position probe: render shifted scenes, extract features, ridge probe
  analysis/          paper_tables.py (all numbers of the paper), make_fig1.py, exclusions.py, demo_placement.py
protocols/           experimental rules, fixed before the rollouts
data/                per-episode records behind every number (see data/README.md)
results/             reproduced tables, Figure 1, exclusions; supplementary/ (demonstration placement, training cost)
```

## Reproduce the paper's numbers (CPU, about one minute)

```bash
pip install -r requirements-analysis.txt
python scripts/analysis/paper_tables.py   # Tables 1-3, Sections 4.2-4.4 -> results/paper_tables.md, paper_numbers.json
python scripts/analysis/make_fig1.py      # Figure 1 -> results/figures/fig1.{pdf,png}  (--lang en for English labels)
python scripts/analysis/exclusions.py     # footnote 1: discarded scenes and episodes without a gripper close
python scripts/analysis/demo_placement.py # Section 3.3: target placement variation in the demonstrations
```

| Paper | Output | Data |
|---|---|---|
| Section 3.3 (why Object) | `supplementary/demo_placement.md` | `demo_target_positions.csv` |
| Footnote 1 (exclusions) | `exclusions.md` | `shift_discarded.csv`, shift CSVs |
| Table 1 (controls) | `paper_tables.md` § Table 1 | `object_shift.csv`, `noise_baseline.csv`, `distractor_shift.csv`, `twin_bowl_shift.csv` |
| Table 2 (success, τ) | § Table 2 | `standard_eval.csv`, `object_shift.csv`, `spatial_shift.csv` |
| Section 4.2 (differences) | § Section 4.2 | `object_shift.csv`, `spatial_shift.csv` |
| Table 3, Section 4.3 | § Table 3, § Section 4.3 | `object_shift.csv`, `standard_eval.csv` |
| Figure 1, Section 4.4 | `figures/fig1.*`, § Section 4.4 | `position_probe.csv`, `lora_off_standard.csv`, `lora_off_shift.csv`, `lora_off.json` |

The rollout CSVs are derived from the released rollout logs (below) and are rebuilt from them exactly.

## Checkpoints

The 18 policies are on HuggingFace: **[`Kong27/KSC2026_VLA_position_tracking`](https://huggingface.co/Kong27/KSC2026_VLA_position_tracking)**, one folder per
policy (`first7_s42/`, …) with `config.yaml`, `dataset_statistics.json` and `final_model/pytorch_model.pt`.
The checkpoints are *slim*: they store only the tensors that differ from the public VLA-JEPA pretrain checkpoint
(action generator and LoRA, about 310 MB each) and are expanded at load time with `${VLA_JEPA_PRETRAIN}`;
base-model paths are taken from `${MODELS_DIR}` (both set in `scripts/env.sh`).
`all_r16_s42_replicate/` is a second, separate training run of `all_r16` with the same configuration and seed, used only
for the LoRA switch-off check of Section 4.4.

## Rollout logs

All 17,018 simulator episodes behind the paper are on HuggingFace: **[`Kong27/KSC2026_VLA_position_tracking_rollouts`](https://huggingface.co/datasets/Kong27/KSC2026_VLA_position_tracking_rollouts)**
(5 GB; per step end-effector pose, gripper, actions, object poses and full MuJoCo state, plus a video per episode).
They rebuild every per-episode CSV in `data/`:

```bash
hf download Kong27/KSC2026_VLA_position_tracking_rollouts --repo-type dataset --local-dir rollouts
python -m scripts.tracking.compute_tau --runs rollouts --out data_rebuilt   # identical to the CSVs in data/
```

`position_probe.csv` comes from the probe pipeline (`scripts/probe/`) and `demo_target_positions.csv` from the LIBERO
demonstrations (`scripts/tracking/extract_demo_states.py`, `demo_target_positions.py`).

## Full pipeline

**Environment.** Training and the policy server use the VLA-JEPA environment (Python 3.10, PyTorch 2.6.0 + CUDA 12.4,
transformers 4.57.0, peft 0.17.1, DeepSpeed, flash-attn; `requirements.txt`). The simulator client uses a separate
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) environment (commit `8f1084e`) plus the packages imported by
`scripts/eval/eval_rollout.py` and `examples/LIBERO/` (`tyro`, `imageio`, `opencv-python`, `websockets`, `msgpack`). Every policy was trained and evaluated on a single NVIDIA RTX 3090 (24 GB); one training run
(30,000 steps, batch size 8) takes about 6 hours.

```bash
source scripts/env.sh                         # edit paths or export them first
bash scripts/download_assets.sh models data   # Qwen3-VL-2B, V-JEPA 2, VLA-JEPA pretrain, LIBERO (LeRobot format)

# 1. train (or download the released policies: HF_POLICY_REPO=Kong27/KSC2026_VLA_position_tracking bash scripts/download_assets.sh policies)
for c in frozen first7 middle7 last7 all_r2 all_r16; do for s in 42 43 44; do
  bash scripts/train.sh configs/$c.yaml $s
done; done

# 2. evaluate one policy (P = runs/eval/<policy>, CKPT = .../final_model/pytorch_model.pt)
for suite in libero_spatial libero_object libero_goal libero_10; do
  bash scripts/eval/run_eval.sh $CKPT $suite $P/standard/$suite 10; done
for d in 3 6 10; do
  bash scripts/eval/run_eval.sh $CKPT libero_object  $P/shift$d/libero_object  5 -- --args.shift-cm $d
  bash scripts/eval/run_eval.sh $CKPT libero_spatial $P/shift$d/libero_spatial 5 -- --args.shift-cm $d --args.shift-relation true
done
# controls (Section 3.4)
for d in 6 10; do bash scripts/eval/run_eval.sh $CKPT libero_object $P/distractor$d/libero_object 5 -- --args.shift-cm $d --args.shift-object distractor; done
bash scripts/eval/run_eval.sh $CKPT libero_spatial $P/twin6/libero_spatial 5 -- --args.shift-cm 6 --args.shift-object twin
for k in 1 2 3; do bash scripts/eval/run_eval.sh $CKPT libero_object $P/repeat$k/libero_object 10; done

# 3. per-episode records -> data/, then the tables
python -m scripts.tracking.compute_tau --runs runs/eval --out data
python scripts/analysis/paper_tables.py

# 4. position probe (Section 3.5)
python -m scripts.probe.render_shifted --suite libero_object --out runs/probe/frames --per-init 4
python -m scripts.probe.extract_features --ckpt $CKPT --tag <policy> --frames runs/probe/frames --out runs/probe/features --suites libero_object
python -m scripts.probe.probe --frames runs/probe/frames --features runs/probe/features --out runs/probe --models <policies> --suites libero_object

# LoRA switched off at inference (Section 4.4): layers are 0-indexed here (paper 21-28 = 20-27)
VJ_LORA_OFF_LAYERS=20-27 bash scripts/eval/run_eval.sh $CKPT libero_object <out> 10
```

Rollouts use the policy server's action sampling, so repeated runs differ slightly (this is what the noise
baseline measures); re-running the evaluation gives numbers close to, but not identical with, `data/`.

## Acknowledgements and license

Built on [VLA-JEPA](https://github.com/ginwind/VLA-JEPA) (Apache-2.0), which includes portions of starVLA (MIT),
and evaluated in [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Our changes to the upstream code are
layer-restricted LoRA (`lora_layers`, `lora_last_n_layers`), slim checkpoints, the inference-time LoRA switch
(`VJ_LORA_OFF_LAYERS`) and the logging client. Licensed under Apache-2.0 (see `LICENSE` and `THIRD_PARTY_NOTICES.md`).

This work was supported by the AI-centered University program (RS-2026-0-00036) and the AI Innovation Talent
program (RS-2026-25547954) of the Ministry of Science and ICT and IITP, Korea.

## Citation

```bibtex
@inproceedings{kim2026vlatracking,
  title     = {Object-Position Tracking in a VLA: Effects of LoRA Placement},
  author    = {Kim, SunAh and Kong, Kyongmin and Kim, Hojeong and Na, Jungyeon and Song, Taeho and Lee, ChaeWon and Chang, Du-Seong},
  booktitle = {Korea Software Congress (KSC)},
  year      = {2026}
}
```
