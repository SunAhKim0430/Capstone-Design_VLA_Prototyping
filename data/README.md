# Data

Action labels extracted from **HOT3D-Clips** (Aria, 340 clips) for Stage A of the paper.
The object-centric (O) and hand-centric (H) files share the same clips, segments, frames and instructions;
only the 6-D action differs.

| File | Rows | What |
|---|---|---|
| `hot3d340_O.json` | 6,043 | object-centric labels: continuous 6-D change of the manipulated object per step |
| `hot3d340_Hnogrip.json` | 6,043 | hand-centric labels: continuous 6-D change of the manipulating wrist per step (no gripper dimension) |
| `hot3d340_O.csv`, `hot3d340_Hnogrip.csv` | 7 | 244 quantile-bin edges per action dimension (one row per dimension, after the header) |
| `hot3d340_O.jsonl`, `hot3d340_Hnogrip.jsonl` | 6,043 | tokenised training files read by `scripts/stage_a.sh` |
| `hot3d_instructions.csv` | – | per-clip instructions (`clip, instruction, note`), written by hand after watching each clip |

**Action.** `[Δx, Δy, Δz, Δroll, Δpitch, Δyaw]` (m, rad) between consecutive 5 Hz samples, in the camera frame of
the first frame of each clip. Poses are smoothed over all 30 Hz frames with a Gaussian (σ = 2.0) before sampling;
rotation changes are the relative rotation as fixed-axis Euler angles.

**Segments.** The manipulated object is the one with the longest path among objects that moved at least 5 mm in two or
more steps and at least 5 cm in total. A segment runs from the object's first to last moving step, plus 2 steps before
and 1 step after. The manipulating hand is the one whose motion is most similar in direction to the object's
position and rotation changes within the segment.

**Format.** Each `.json` entry: `id` (`data/hot3d/<clip>/step_XXX`), `image` (path of the RGB frame),
`conversations` (instruction prompt and `raw_actions`). Each `.jsonl` line adds the discretised `action` tokens.
Images are not included; see the main README.

**Note.** `hot3d_instructions.csv` currently holds the instructions of an earlier 50-clip pilot; the 340-clip file
will replace it. The instructions used in the paper are already contained in the `.json` / `.jsonl` files.

## License

These files are derived from the HOT3D dataset (Meta). Under the
[HOT3D Dataset License Agreement](https://projectaria.com/datasets/hot3D/license), sequence data and object
annotations are licensed under CC BY-SA and hand annotations under CC BY-NC-SA. Accordingly, the object-centric
files are shared under CC BY-SA 4.0 and the hand-centric files under CC BY-NC-SA 4.0 (non-commercial use only),
with attribution to "HOT3D dataset, Meta Reality Labs Research".

## SIMPLER evaluation results

`simpler_episodes.csv`: one row per evaluation episode, **12,768 rows** = 19 policies × 4 tasks × 24 initial
configurations × 7 evaluation seeds. Produced by `scripts/eval/make_episode_csv.py` (evaluation code in `scripts/eval/`).

| Column | Meaning |
|---|---|
| `model` | `E0` (robot data only), `E1` (object-centric Stage A), `E2` (hand-centric Stage A), `E1-L` / `E2-L` (approach-extended segments, Section 4.5), `E1-C` / `E2-C` (common bins, Section 4.5) |
| `train_seed` | 1–5 for E0/E1/E2 (1 = first run with the scripts' default `--seed=42`, 2–5 = `SEED=2…5`); 1 for the L and C runs |
| `task` | `StackGreenCube`, `PutCarrot`, `PutSpoon`, `PutEggplant`; `env_name` gives the SIMPLER environment |
| `eval_seed` | 1234–1240 (policy sampling seed; reset per initial configuration) |
| `episode` | index of SIMPLER's predefined initial configuration, 0–23 (same configuration across models) |
| `success` | 1 if the evaluator judged the episode successful |
| `grasp` | 1 if both fingers held the object for ≥ 5 consecutive steps |
| `moved` | for grasped episodes: 1 if the object is on the target at the end of the episode; empty if `grasp` = 0 (the column mean is the moved rate among grasped episodes) |
| `failure_type` | `success`; `no_grasp` (no grasp, object not displaced); `pushed` (no grasp, object displaced > 3 cm); `grasped_not_placed` (grasped, not on the target at the end) |
| `steps` | episode length (stops at the first success; 60, eggplant 120, if not successful) |
| `lapa_grasp`, `lapa_moved` | LAPA's original flags for reference: any two-finger contact; object > 3 cm from its start at the last step (pushes included) |

Training seed 3 of E2 is excluded from the main results (see the main README); its rows, and those of seed 3 of E0 and
E1, are kept here.
