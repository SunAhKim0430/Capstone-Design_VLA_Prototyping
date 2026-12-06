# Per-episode records

Every number in the paper is computed from these files by `scripts/analysis/paper_tables.py`.
They are rebuilt exactly from the released rollout logs
(HuggingFace dataset `Kong27/KSC2026_VLA_position_tracking_rollouts`) with `scripts/tracking/compute_tau.py`.

**Policies.** `<condition>_s<seed>` with condition ∈ {`frozen`, `first7`, `middle7`, `last7`, `all_r2`, `all_r16`}
and training seed ∈ {42, 43, 44} (18 policies; checkpoints on HuggingFace, see the main README).
Layer numbers follow the paper (1-28, input to output). **Tasks** are LIBERO task ids 0-9 of a suite;
**trial** is the index of the LIBERO initial state (shifted scenes use initial states 0-4).

| File | Rows | What | Columns |
|---|---|---|---|
| `standard_eval.csv` | 7,200 | standard evaluation, 4 suites × 10 tasks × 10 trials per policy | `policy, suite, task_id, trial, success` |
| `object_shift.csv` | 2,700 | target object moved by `d_cm` ∈ {3, 6, 10} on LIBERO-Object (Tables 2, 3) | `policy, d_cm, task_id, trial, success, shift_cm, along_cm, perp_cm` |
| `spatial_shift.csv` | 1,998 | same on LIBERO-Spatial, scenes in which the instruction's spatial relation still holds (Table 2) | same as above |
| `noise_baseline.csv` | 2,700 | repeated unshifted Object runs (seed-42 policies), displacement projected as in a shift episode (Table 1) | `policy, d_cm, task_id, trial, repeat, tau_noise` |
| `distractor_shift.csv` | 1,800 | nearest non-target object moved by 6 / 10 cm, target fixed (Table 1) | `policy, d_cm, task_id, trial, success, tau_distractor` |
| `twin_bowl_shift.csv` | 270 | LIBERO-Spatial, the non-instructed black bowl moved by 6 cm (seed-42 policies, Table 1) | `policy, d_cm, task_id, trial, success, tau_twin, first_lifted` |
| `position_probe.csv` | 133 | held-out R² of the linear probe of the object shift per language-model layer (Figure 1a) | `model, layer, r2` |
| `lora_off_standard.csv` | 600 | Section 4.4: standard Object evaluation of `all_r16_s42`, its replicate run, and both with LoRA switched off in layers 21-28 or 1-20 | as `standard_eval.csv`; policy `..._lora_off_<layers>` |
| `lora_off_shift.csv` | 900 | Section 4.4: target shift (Object, 3 / 6 / 10 cm) of the same six variants | as `object_shift.csv` |
| `lora_off.json` | 6 | Section 4.4: probe R² (layer 28) of the six variants, with their success and τ summary | see file |
| `shift_discarded.csv` | 732 | footnote 1: initial states discarded because no shift direction was valid, with the rejection reasons | `policy, kind, suite, d_cm, task_id, trial, reasons` |
| `demo_target_positions.csv` | 2,000 | Section 3.3: target-object position (step 10) in every LIBERO training demonstration | `suite, task_id, demo, target, x_m, y_m` |

Column notes
- `shift_cm`: settled displacement of the moved object (can differ slightly from `d_cm` when the object slid while settling).
- `along_cm`, `perp_cm`: change of the end-effector position at the first gripper close relative to the unshifted run
  of the same task and trial, along and orthogonal to the object's displacement. τ = `along_cm / shift_cm`.
  Empty when either run never closed the gripper (excluded from τ, still counted for success).
- `first_lifted`: which bowl rose ≥ 2 cm first (`target` / `other`, empty if neither).
- The three `frozen_*` policies share the same (frozen) language model, so `position_probe.csv` lists the probe once
  as `frozen_s42`. `qwen3_vl_2b_original` is the original Qwen3-VL-2B before VLA-JEPA pretraining (reference).
- `lora_off.json`: `all_r16_s42_replicate` is a second training run with the same configuration and seed
  (only the LoRA switch-off experiment uses it). Switching off layers 1-20 collapses the policy (0% success), so τ is
  not interpreted there.
