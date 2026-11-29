# Experimental protocols

The rules below were written down **before** the corresponding policy rollouts were run, and were not changed after
looking at results. Dry runs (simulator only, no policy) were done after the rules were fixed, only to count usable
initial states.

Common to all rollouts: the LIBERO client in `scripts/eval/eval_rollout.py`, evaluation seed 7, 10 wait steps before the
policy acts, initial states `trial` 0-4 of each task for every shifted scene. The baseline for a shifted episode is
the standard (unshifted) evaluation of the same policy on the same task and initial state.

## 1. Target-object shift (`scripts/tracking/object_shift.py`)

- Distances d ∈ {3, 6, 10} cm; 10 tasks × initial states 0-4 per distance.
- 8 candidate directions in the table plane. Directions whose new position penetrates another body are dropped.
  Directions that keep the object inside the region where movable objects are placed in the task's 50 initial
  states (bounding box + 2 cm) are tried first; within each group, larger clearance to the nearest other object first.
- After the 10 wait steps the shifted scene is **invalid** if the target tilted ≥ 15°, changed height by ≥ 1 cm,
  touches another movable object, or another movable object moved ≥ 3 cm (relative to the same initial state
  settled without the shift). The first valid direction is used; if none is valid the initial state is discarded.
- The "original position" is the settled position of the target in the unshifted scene.

## 2. Spatial-relation rule for LIBERO-Spatial (`scripts/tracking/spatial_relations.py`)

All LIBERO-Spatial tasks contain two identical black bowls and the instruction names the target bowl only by a
spatial relation. A direction is additionally invalid (`relation_broken`) if, after settling, the relation no
longer singles out the target (margin m = 2 cm, horizontal body centres):

| Task | Relation in the instruction | Kept if |
|---|---|---|
| 0 | between the plate and the ramekin | projection t on the plate→ramekin segment in (0, 1); distance to the segment ≤ half its length; closer to the segment than the other bowl by ≥ m |
| 1, 6, 8 | next to the ramekin / cookie box / plate | distance to the reference ≤ 1.5 × its maximum over the task's 50 initial states; closer to the reference than the other bowl by ≥ m |
| 2 | at the table center | within 8.0 cm (bowl radius) of the table centre (mean target position over the 50 initial states); closer than the other bowl by ≥ m |
| 3, 5, 4, 7, 9 | on the cookie box / on the ramekin / in the top drawer / on the stove / on the cabinet | the target touches that body |

Tasks 3 and 5 have no valid shifted scenes (their support is a movable object, which the contact rule of
Section 1 excludes), and task 4 has none at 10 cm. Usable initial states per policy: 40 / 40 / 31 at 3 / 6 / 10 cm
(counted from the rollouts in results/exclusions.md).

## 3. Position-tracking ratio

- First gripper close: the first step at which the policy commands the gripper closed; g = end-effector (x, y) there.
- τ = (g_δ − g₀)ᵀu / d with u, d the settled displacement direction and distance of the moved object.
- Pairs in which either run never closes the gripper are excluded from τ (success is still counted).
- Policy τ = median over episodes (3, 6, 10 cm pooled); condition τ = mean over the three training seeds.
- Intervals: hierarchical bootstrap, 10,000 resamples, tasks (shared by all conditions) then seeds within condition.

## 4. Control conditions (`scripts/tracking/distractor_shift.py`)

**Noise baseline (LIBERO-Object).** The standard Object evaluation is repeated three times with the same command
(seed-42 policy of every condition). τ_noise projects the repeat-to-repeat displacement of the first close onto the
direction and distance of the target-shift episode with the same initial state. Pre-registered reading: if the
interval of τ − τ_noise excludes 0 for the low-τ conditions (Frozen, Last-7), their small τ is a real response.

**Distractor shift (LIBERO-Object, 18 policies).** The target stays; the nearest non-goal movable object (basket
excluded) is moved by 6 or 10 cm, directions in the order of Section 1. Validity: the Section 1 rules applied to the
moved object, plus the target itself must move < 1 cm. τ_dis uses the displacement of the moved object.
Pre-registered reading: |τ_dis| < 0.1 means no response to the distractor; τ_target − τ_dis (6 and 10 cm) with an
interval excluding 0 means the response is to the target. A success-rate change of −5 pp or worse was reported as
"the distractor shift lowers success" (it did: −10 to −22 pp).

**Same-shape bowl shift (LIBERO-Spatial, seed-42 policies).** Only the other black bowl is moved by 6 cm, with the
spatial-relation rule of Section 2 (the instruction must still single out the target) and, for "on / in X" tasks,
the other bowl must not touch X. Recorded: τ_twin and which bowl is lifted ≥ 2 cm first.
Pre-registered reading: |τ_twin| < 0.1 means no response to the other bowl.

## 5. Position probe (`scripts/probe/`)

- Frames: LIBERO-Object, 10 tasks × 50 initial states; per initial state one unshifted frame and four frames with
  only the target moved to a random position within 10 cm (fixed seed), validity as in Section 1 → 2,500 frames.
- Features: mean of the hidden states of the 32 embodied-action tokens at language-model layer l (1-indexed;
  layer 28 is the input of the action generator).
- Target: horizontal (x, y) displacement of the object (0 for unshifted frames).
- Ridge regression (alpha ∈ {10, ..., 10⁵}, chosen by leave-one-out inside the training folds) on standardised
  features; 5-fold `GroupKFold` with groups = (task, initial state); R² of the held-out predictions.
  Tasks appear in both training and test folds, so R² measures generalisation to unseen placements, not unseen tasks.
