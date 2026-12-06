# SIMPLER evaluation

The policies were evaluated with the **official LAPA SIMPLER evaluation**, unchanged except for the two patches below.

| Component | Version |
|---|---|
| LAPA (evaluation code) | [`LatentActionPretraining/LAPA` @ `46aca51`](https://github.com/LatentActionPretraining/LAPA/tree/46aca51) |
| SimplerEnv | the copy vendored in LAPA under `SimplerEnv/` (last changed in LAPA commit `00a94bf`), including `ManiSkill2_real2sim` |
| Entry point | `SimplerEnv/main_inference_lapa.py`, arguments of `SimplerEnv/scripts/lapa_bridge.sh` |
| Full evaluation harness | [`twotootwo/VLAVLA-bench` @ `4df90a3`](https://github.com/twotootwo/VLAVLA-bench/tree/4df90a3) (runners, environment, all episode videos) |

## Files

| File | What |
|---|---|
| `patches/0001-reseed-per-placement-and-episode-log.diff` | modifies `simpler_env/evaluation/argparse.py` and `simpler_env/evaluation/maniskill2_evaluator.py`: before each of the 24 initial configurations the policy's sampling RNG is reset to `eval_seed * 1000 + configuration`, and one JSON record per episode is written (`success`, `grasped`, `moved`, `steps`, all `episode_stats`) |
| `patches/0002-save-episode-videos.diff` | modifies `simpler_env/utils/visualization.py` (re-enables episode video writing, which the LAPA fork had commented out, via imageio) and `simpler_env/policies/lapa/lapa_model.py` (closes the action-plot figure after each episode to avoid memory growth); no effect on actions or scores |
| `apply_patches.sh` | applies both patches to a LAPA checkout: `bash scripts/eval/apply_patches.sh /path/to/LAPA` |
| `bridge.yaml` | task / scene / model arguments, copied from `lapa_bridge.sh` (+ `delta_vocab_size=8`, see below) |
| `eval.py`, `common.py` | the runner used to call `main_inference_lapa.py` per model × task × evaluation seed (reference copy; it expects the `VLAVLA-bench` layout) |
| `make_episode_csv.py` | builds `data/simpler_episodes.csv` from the per-episode logs |
| `requirements-5090.txt`, `freeze-vast-5090.txt` | Python environment (exact versions used) |

## Protocol

- 4 WidowX tasks (`StackGreenCubeOnYellowCubeBakedTexInScene-v0`, `PutCarrotOnPlateInScene-v0`,
  `PutSpoonOnTableClothInScene-v0`, `PutEggplantInBasketScene-v0`), all 24 predefined initial configurations,
  evaluation seeds 1234–1240 → 168 episodes per task and policy. Max. 60 steps (eggplant 120).
- Because of the per-configuration reseed, the same (configuration, evaluation seed) starts from the same state and
  random stream for every policy, so policies can be compared episode by episode.
- Hardware: NVIDIA RTX 5090 (Vast.ai). Required changes for this GPU: `jax 0.4.33` (0.4.23 cannot compile for sm_120),
  `flax 0.8.5`, `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`, and `delta_vocab_size=8` in the model config
  (the checkpoints are trained with 8; `lapa_bridge.sh` leaves the default).
- Reproducibility: re-running the same policy and seed on servers with the same driver family gave identical outcomes
  for every episode; one early server (different host) agreed on about 92% of episodes.

## Metrics (as computed by the evaluator)

- **success**: checked every step, the episode ends at the first success. The object's position is within half the
  target's horizontal bounding-box diagonal (+3 mm) and at most 2 cm above the target (eggplant: 6 cm); for the block
  and carrot tasks the object must also touch nothing but the target and the robot. Releasing the gripper is not required.
- **grasp** (paper): both fingers hold the object for at least 5 consecutive steps (`consecutive_grasp`).
- **moved** (paper): among grasped episodes, the object is on the target when the episode ends.
- LAPA's original flags are kept for reference: `lapa_grasp` = any two-finger contact during the episode,
  `lapa_moved` = at the last step the object is more than 3 cm from its start (pushes included).
