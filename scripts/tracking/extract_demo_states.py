"""Extract per-step EE / object positions from the original LIBERO demonstrations (hdf5 with MuJoCo states).

For every demo step the stored simulator state is restored (no stepping, no rendering) and the same
quantities as in scripts/eval/eval_rollout.py are read out. Output: one npz per task with keys
"<demo>/<array>" plus a meta json, so the large hdf5 files can be deleted afterwards.

    python -m scripts.tracking.extract_demo_states --suite libero_object --out <demo_states_dir>
"""
import argparse
import json
import pathlib

import h5py
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from scripts.eval.eval_rollout import _entity_pos, _goal_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-ids", default="")
    args = ap.parse_args()

    suite = benchmark.get_benchmark_dict()[args.suite]()
    out_dir = pathlib.Path(args.out) / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids = [int(t) for t in args.task_ids.split(",")] if args.task_ids else range(suite.n_tasks)

    for tid in task_ids:
        task = suite.get_task(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        demo_path = pathlib.Path(get_libero_path("datasets")) / suite.get_task_demonstration(tid)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=64, camera_widths=64)
        env.seed(0)
        env.reset()
        inner = env.env
        sim = inner.sim
        info = _goal_info(inner)
        obj_ids = [inner.obj_body_id[o] for o in info["objects"]]
        robot = inner.robots[0]
        eef_site = robot.eef_site_id
        grip_idx = robot._ref_gripper_joint_pos_indexes

        arrays, n_steps, max_err = {}, [], 0.0
        with h5py.File(demo_path, "r") as f:
            demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
            for name in demos:
                g = f["data"][name]
                states, actions = g["states"][()], g["actions"][()]
                rows = {k: [] for k in ("eef_pos", "gripper_qpos", "obj_pos", "obj_quat", "entity_pos", "goal_pred")}
                for s in states:
                    sim.set_state_from_flattened(s)
                    sim.forward()
                    rows["eef_pos"].append(np.array(sim.data.site_xpos[eef_site]))
                    rows["gripper_qpos"].append(np.array(sim.data.qpos[grip_idx]))
                    rows["obj_pos"].append(np.array(sim.data.body_xpos[obj_ids]))
                    rows["obj_quat"].append(np.array(sim.data.body_xquat[obj_ids]))
                    rows["entity_pos"].append(np.stack([_entity_pos(inner, e) for e in info["entities"]]))
                    rows["goal_pred"].append(np.array([bool(inner._eval_predicate(p)) for p in info["goal"]]))
                for k, v in rows.items():
                    arrays[f"{name}/{k}"] = np.stack(v)
                arrays[f"{name}/action"] = actions
                arrays[f"{name}/states"] = states
                # consistency check against the EE position stored at collection time.
                # In the hdf5, states[t] is the state BEFORE actions[t] and obs[t] the observation AFTER it.
                err = np.abs(arrays[f"{name}/eef_pos"][1:] - g["obs/ee_pos"][:-1]).max()
                max_err = max(max_err, float(err))
                n_steps.append(len(states))
        env.close()

        stem = f"t{tid:02d}"
        np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
        meta = dict(suite=args.suite, task_id=tid, language=task.language, bddl_file=str(task.bddl_file),
                    demo_file=str(demo_path.name), demos=demos, n_steps=n_steps,
                    max_eef_pos_err_vs_hdf5=max_err, **info)
        (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        print(f"{args.suite} t{tid}: {len(demos)} demos, {sum(n_steps)} steps, max |eef[t+1] - hdf5 ee_pos[t]| = {max_err:.2e}",
              flush=True)


if __name__ == "__main__":
    main()
