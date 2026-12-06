# An Empirical Comparison of Hand-Centric and Object-Centric Action Labels for Robot Learning from Human Videos

**사람 영상 기반 로봇 학습을 위한 손 중심 및 물체 중심 행동 라벨의 실증적 비교**

Jungyeon Na, Kyongmin Kong, Sunah Kim, Hojeong Kim, Taeho Song, Chaewon Lee, Du-Seong Chang (Sogang University)
— Korea Software Congress (KSC) 2026

Code and data for the paper. From the **same HOT3D egocentric clips** we extract two kinds of explicit action labels,
the 6-DoF motion of the wrist (**hand-centric, H**) and of the manipulated object (**object-centric, O**), and use them as
an intermediate fine-tuning stage for [LAPA](https://github.com/LatentActionPretraining/LAPA) before fine-tuning on
robot data. Policies are evaluated in [SIMPLER](https://github.com/simpler-env/SimplerEnv) (WidowX, 4 tasks).

## Setup

```
LAPA-7B-openx (latent-action pretrained, public)
  ├─ E0  baseline : ─────────────────────────────► Stage B (robot)  ─► SIMPLER
  ├─ E1  object   : Stage A (HOT3D, O labels) ───► Stage B (robot)  ─► SIMPLER
  └─ E2  hand     : Stage A (HOT3D, H labels) ───► Stage B (robot)  ─► SIMPLER
```

- **Stage A (human data):** 340 HOT3D-Clips (Aria), 6,043 steps. E1 and E2 share clips, segments, frames and
  instructions; only the 6-D action label differs.
- **Stage B (robot data):** SIMPLER WidowX demonstrations, 4 tasks × 25 trajectories, 2,482 steps (7-D incl. gripper).
- **Training (both stages):** 500 iterations, batch size 128, AdamW (lr 2e-5, constant), bf16;
  images 256×256 → 256 VQGAN tokens; Stage A uses random crop (90%) and brightness/colour jitter.
  2× NVIDIA A100 80GB, about 3 h per experiment (Stage A + B).
- **Action tokens:** each dimension is discretised into 244 quantile bins per dataset (245 action tokens).
- **Evaluation:** 4 tasks × 24 predefined initial configurations × 7 evaluation seeds = 672 episodes per policy
  (NVIDIA RTX 5090). Metrics follow LAPA: success, grasp and moved (moved counts pushes without a grasp).

## Main results

Mean ± standard deviation over training seeds 1, 2, 4, 5 (%). Training seed 1 denotes the first run of each condition, which used the scripts' default `--seed=42`; seeds 2–5 were set with `SEED=2` … `SEED=5`.

| Task | E0 success | E0 grasp | E0 moved | E1 (object) success | E1 grasp | E1 moved | E2 (hand) success | E2 grasp | E2 moved |
|---|---|---|---|---|---|---|---|---|---|
| StackGreenCube | 45.6 ± 3.6 | 63.1 ± 1.6 | 72.3 ± 7.0 | 39.7 ± 9.3 | 59.6 ± 4.8 | 66.4 ± 12.0 | 41.2 ± 9.7 | 60.6 ± 5.5 | 67.6 ± 10.4 |
| PutCarrot | 43.2 ± 4.7 | 44.5 ± 4.2 | 89.9 ± 2.7 | 40.6 ± 4.9 | 45.1 ± 5.1 | 84.3 ± 2.2 | 41.7 ± 3.4 | 45.1 ± 0.9 | 87.2 ± 7.6 |
| PutSpoon | 62.7 ± 3.1 | 72.3 ± 1.2 | 84.0 ± 4.2 | 55.8 ± 4.8 | 63.4 ± 4.0 | 85.7 ± 3.0 | 58.5 ± 4.1 | 64.0 ± 7.1 | 89.9 ± 4.6 |
| PutEggplant | 62.1 ± 2.9 | 73.8 ± 3.4 | 83.7 ± 1.3 | 60.2 ± 11.9 | 75.3 ± 9.9 | 78.7 ± 7.8 | 60.0 ± 3.5 | 76.5 ± 1.8 | 78.2 ± 3.1 |
| **Average** | **53.4 ± 1.1** | 63.4 ± 0.9 | 82.5 ± 1.2 | **49.1 ± 6.5** | 60.8 ± 5.5 | 78.8 ± 5.2 | **50.3 ± 2.7** | 61.5 ± 3.0 | 80.7 ± 4.3 |

- Neither label gives a consistent advantage: E2 − E1 ranges from −3.0 to +9.8 %p across training seeds.
- Both human-data conditions are below the robot-only baseline E0 (−4.3 %p and −3.0 %p) and increase seed variance.

### Section 4.5: segment and discretisation checks (training seed 1)

| Experiment | What changes in Stage A | E1 (object) | E2 (hand) |
|---|---|---|---|
| **L** (approach-extended segments) | front margin of each segment extended from 2 to 10 steps where the clip allows it (128 of 340 clips, +764 steps, 6,807 in total) | 46.6 | 54.9 |
| **C** (common bins) | H and O changes pooled per dimension (12,086 values) to set one set of 244 quantile bins used by both labels | 55.4 | 54.7 |

Average success rate (%), one training seed each. Stage B and evaluation are unchanged.

- **L.** Segments start when the object starts moving, so hand-centric labels may miss the approach. In 67% of clips the
  wrist is already within the nearest range (minimum distance + 5 cm) at the first step, approach steps make up 7% of a
  segment on average, and 212 clips (62%) cannot be extended because the object moves from the start of the clip.
  In the added steps the wrist moves (about 64 mm) while the object stays still (about 0.2 mm). The E2 − E1 gap
  (+8.3 %p) lies within the seed-to-seed range of the main experiment (−3.0 to +9.8 %p).
- **C.** Separates the effect of the representation from that of per-dataset discretisation. With common bins the two
  labels differ by 0.7 %p, below the seed standard deviation of the main experiment (E1 6.5 %p, E2 2.7 %p).

**Excluded seed.** Training seed 3 of the hand-centric condition showed an abnormal Stage A run (final token accuracy
about 0.82 versus about 0.91 for the other seeds). For a fair comparison seed 3 is excluded from **all** conditions.

## Repository layout

```
scripts/
  stage_a.sh        Stage A: fine-tune LAPA-7B-openx on HOT3D labels (6-D)
  stage_b.sh        Stage B: fine-tune on SIMPLER robot data (7-D), starting from a given checkpoint
  e0.sh             baseline E0: Stage B only, starting from LAPA-7B-openx
preprocess/
  finetune_preprocess_6d.py   continuous labels (.json) -> quantile bins (.csv) + tokenised training file (.jsonl)
  apply_instructions.py       write per-clip instructions from a CSV into the label .json files
  sample_clips.py, download_clips.py, export_clips.py, build_actions_v2.py, undistort_images.py, undistort_incremental.py
                              HOT3D label extraction: clip sampling, download, export, H/O label construction (30 Hz Gaussian smoothing, 5 Hz), image undistortion
lapa_patch/
  lapa_changes.patch          our change to LAPA (see below)
scripts/eval/                 SIMPLER evaluation: LAPA/SimplerEnv commit, patches, runner, CSV builder (see scripts/eval/README.md)
data/                         HOT3D-derived labels and instructions (hot3d_instructions.csv: 340 clips; hot3d_L/: approach-extended labels, images on HF); simpler_episodes.csv = per-episode evaluation results (see data/README.md)
```

To be added by co-authors: SIMPLER evaluation code and per-episode results (T. Song).

## Experiment names

Logs and checkpoints use the server names below.

| Server name | Stage A data | Paper |
|---|---|---|
| `e0` | – | E0 (baseline) |
| `e2_340` | `hot3d340_O.jsonl` | E1 (object-centric) |
| `e3_340` | `hot3d340_Hnogrip.jsonl` | E2 (hand-centric) |
| `e2-cb` | `hot3d340_O_cb.jsonl` | E1-C (object, common bins) |
| `e3-cb` | `hot3d340_Hnogrip_cb.jsonl` | E2-C (hand, common bins) |
| `e2-L`, `e3-L` | approach-extended O / H labels | E1-L, E2-L |

## Usage

**1. LAPA.** Clone LAPA at commit `46aca51`, apply our patch and download the LAPA-7B-openx checkpoint,
tokenizer and VQGAN into `lapa_checkpoints/` as described in the LAPA README.

```bash
git clone https://github.com/LatentActionPretraining/LAPA && cd LAPA
git checkout 46aca51
git apply /path/to/this/repo/lapa_patch/lapa_changes.patch
cp /path/to/this/repo/scripts/*.sh scripts/
cp /path/to/this/repo/data/hot3d340_*.jsonl data/
```

The patch updates the `RandomResizedCrop` call in `latent_pretraining/data.py` to the current albumentations API
(`size=(256, 256)`); training fails with recent albumentations versions without it.

**2. Images.** Download HOT3D-Clips from the [HOT3D website](https://facebookresearch.github.io/hot3d/).
The label files refer to images as `data/hot3d/<clip>/step_XXX.jpg` (undistorted, upright RGB frames of camera 214-1,
sampled at 5 Hz); the extraction code is in `preprocess/` (`export_clips.py`, `build_actions_v2.py`, `undistort_images.py`). Images for the approach-extended (L) labels (`data/hot3d_L/<clip>/step_XXX.jpg`) are in a private HF repo; labels and details: [`capstone-vlavla2/hot3d_L`](https://huggingface.co/datasets/capstone-vlavla2/hot3d_L).

**3. Train** (example: hand-centric, training seed 1, two GPUs).

```bash
# Stage A
CUDA_VISIBLE_DEVICES=0,1 SEED=1 EXP=e3_340_s1_stageA DATA=hot3d340_Hnogrip.jsonl bash scripts/stage_a.sh
# Stage B, starting from the Stage A checkpoint (500 steps) saved under outputs/
CUDA_VISIBLE_DEVICES=0,1 SEED=1 EXP=e3_340_s1 INIT=<path under LAPA/ to the Stage A params> bash scripts/stage_b.sh
# Baseline E0 (Stage B only)
CUDA_VISIBLE_DEVICES=0,1 SEED=1 bash scripts/e0.sh
```

`DATA=hot3d340_O.jsonl` gives the object-centric condition; `DATA=hot3d340_O_cb.jsonl` / `hot3d340_Hnogrip_cb.jsonl`
give the common-bin experiment (C). Variables: `SEED` (default 42), `STEPS` (500),
`N_ACT` (6, Stage A), `N_GPU` (2).

**4. Rebuild the training files** from the continuous labels (optional):

```bash
python preprocess/finetune_preprocess_6d.py --input_path data/hot3d340_O.json \
    --output_filename hot3d340_O.jsonl --csv_filename hot3d340_O.csv --discretize_bins 244
```

## Checkpoints

All fine-tuned policies (Stage B, 500 steps) and the failure videos are collected on HuggingFace:
**[KSC2026: Hand- vs Object-Centric Action Labels](https://huggingface.co/collections/najungyeon/ksc2026-hand-vs-object-centric-action-labels)**.

| Paper | Training seeds | HuggingFace |
|---|---|---|
| E0 (baseline) | 1, 2, 4, 5 (+3) | [`capstone-vlavla2/E0-baseline`](https://huggingface.co/capstone-vlavla2/E0-baseline) |
| E1 (object-centric) | 1 | [`capstone-vlavla/E1-E2-seed1`](https://huggingface.co/capstone-vlavla/E1-E2-seed1) (`e2_340/`) |
| | 2 | [`capstone-vlavla/E1-object-seed2`](https://huggingface.co/capstone-vlavla/E1-object-seed2) |
| | 4, 5 | [`capstone-vlavla2/E1-object-seed4`](https://huggingface.co/capstone-vlavla2/E1-object-seed4), [`capstone-vlavla2/E1-object-seed5`](https://huggingface.co/capstone-vlavla2/E1-object-seed5) |
| E2 (hand-centric) | 1 | [`capstone-vlavla/E1-E2-seed1`](https://huggingface.co/capstone-vlavla/E1-E2-seed1) (`e3_340/`) |
| | 2 | [`capstone-vlavla/E2-hand-seed2`](https://huggingface.co/capstone-vlavla/E2-hand-seed2) |
| | 4, 5 | [`capstone-vlavla2/E2-hand-seed4`](https://huggingface.co/capstone-vlavla2/E2-hand-seed4), [`capstone-vlavla2/E2-hand-seed5`](https://huggingface.co/capstone-vlavla2/E2-hand-seed5) |
| Sec. 4.5 C (common bins) | 1 | [`capstone-vlavla/E1-object-C`](https://huggingface.co/capstone-vlavla/E1-object-C), [`capstone-vlavla/E2-hand-C`](https://huggingface.co/capstone-vlavla/E2-hand-C) |
| Sec. 4.5 L (approach-extended) | 1 | [`capstone-vlavla2/E1-object-L`](https://huggingface.co/capstone-vlavla2/E1-object-L), [`capstone-vlavla2/E2-hand-L`](https://huggingface.co/capstone-vlavla2/E2-hand-L) |
| Failure videos (Sec. 4.4) | – | [`capstone-vlavla/vlavla-bench-failures`](https://huggingface.co/datasets/capstone-vlavla/vlavla-bench-failures) |

Each checkpoint folder holds `streaming_params` (LAPA/EasyLM format, load with `params::<path>`).
Actions are decoded with the Stage B bin edges in `common/simpler.csv`.

## Acknowledgements and license

Built on [LAPA](https://github.com/LatentActionPretraining/LAPA) (MIT) and evaluated in
[SimplerEnv](https://github.com/simpler-env/SimplerEnv) (MIT). Code in this repository is licensed under Apache-2.0
(see `LICENSE` and `THIRD_PARTY_NOTICES.md`). The files in `data/` are derived from the
[HOT3D dataset](https://projectaria.com/datasets/hot3D/license) and are distributed under its license terms
(see `data/README.md`).

This work was supported by the AI-centered University program (RS-2026-0-00036) and the AI Innovation Talent
program (RS-2026-25547954) of the Ministry of Science and ICT and IITP, Korea.

## Citation

```bibtex
@inproceedings{na2026handobject,
  title     = {An Empirical Comparison of Hand-Centric and Object-Centric Action Labels for Robot Learning from Human Videos},
  author    = {Na, Jungyeon and Kong, Kyongmin and Kim, Sunah and Kim, Hojeong and Song, Taeho and Lee, Chaewon and Chang, Du-Seong},
  booktitle = {Korea Software Congress (KSC)},
  year      = {2026}
}
```
