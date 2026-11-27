"""Position probe, step 1: first-frame observations with the target object moved to random places (no policy).

For every grasp task of a suite and every initial state, the target is moved by a random offset (uniform in a disc of
radius MAX_SHIFT) before the usual 10 wait steps; states that fail the target-shift validity check (object_shift.py) (tipped, changed height,
touching / displacing other objects) are dropped. The robot is in its start pose in every frame, so the target
position is the only thing that varies beyond the small differences between initial states.

Saved per sample: both camera images exactly as the evaluation client feeds them (rotated 180 deg, 256x256),
the 8-d state, the instruction, the settled target position with and without the shift.

    source scripts/env.sh   # LIBERO on PYTHONPATH, MUJOCO_GL=egl
    python -m scripts.probe.render_shifted --suite libero_object --out <frames_dir> --per-init 4
"""
import argparse
import json
import pathlib

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from examples.LIBERO.eval_libero import _quat2axisangle
from scripts.tracking.object_shift import (DUMMY_ACTION, MAX_DZ, MAX_OTHER_DISP, MAX_TILT_DEG, _body_tree, _quat_angle_deg,
                                       _touching_bodies)

MAX_SHIFT = 0.10


def settle(env, init_state, target=None, delta=None, n_wait=10):
    env.reset()
    obs = env.set_init_state(init_state)
    inner = env.env
    if delta is not None:
        qadr = inner.sim.model.get_joint_qpos_addr(inner.objects_dict[target].joints[0])[0]
        inner.sim.data.qpos[qadr : qadr + 2] += delta
        inner.sim.forward()
    for _ in range(n_wait):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-init", type=int, default=4, help="random shifts per initial state (plus one unshifted frame)")
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--thresholds", default="scripts/tracking/thresholds.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    th = json.load(open(args.thresholds))
    rng = np.random.default_rng(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {k: [] for k in ("img", "wrist", "state", "task_id", "init", "delta", "tgt_pos", "orig_pos", "shifted")}
    langs, n_drop = {}, 0
    tids = [int(t) for t in args.task_ids.split(",")] if args.task_ids else range(suite.n_tasks)
    for tid in tids:
        pt = th["per_task"][f"{args.suite}/{tid}"]
        if not pt["grasp_task"]:
            continue
        task = suite.get_task(tid)
        langs[tid] = task.language
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(7)
        init_states = suite.get_task_init_states(tid)
        target = pt["target"]
        env.reset()
        objects = list(env.env.objects_dict.keys())
        others = [o for o in objects if o != target]
        n_ok = 0
        for i in range(min(args.n_init, len(init_states))):
            obs = settle(env, init_states[i])
            inner = env.env
            sim = inner.sim
            tb = inner.obj_body_id[target]
            orig = np.array(sim.data.body_xpos[tb])
            oq = np.array(sim.data.body_xquat[tb])
            o_ref = np.array([sim.data.body_xpos[inner.obj_body_id[o]] for o in others])

            def add(obs, delta, shifted):
                state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                rec["img"].append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                rec["wrist"].append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
                rec["state"].append(state.astype(np.float32))
                rec["task_id"].append(tid); rec["init"].append(i); rec["delta"].append(delta)
                rec["tgt_pos"].append(np.array(env.env.sim.data.body_xpos[env.env.obj_body_id[target]]))
                rec["orig_pos"].append(orig); rec["shifted"].append(shifted)

            add(obs, np.zeros(2), False)
            got, tries = 0, 0
            while got < args.per_init and tries < 6 * args.per_init:
                tries += 1
                r, a = MAX_SHIFT * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
                delta = np.array([r * np.cos(a), r * np.sin(a)])
                obs = settle(env, init_states[i], target, delta)
                inner = env.env
                sim = inner.sim
                tb = inner.obj_body_id[target]
                pos = np.array(sim.data.body_xpos[tb])
                tilt = _quat_angle_deg(oq, np.array(sim.data.body_xquat[tb]))
                o_disp = float(np.linalg.norm(np.array([sim.data.body_xpos[inner.obj_body_id[o]] for o in others]) - o_ref, axis=1).max()) if others else 0.0
                touch = _touching_bodies(sim, _body_tree(sim.model, tb),
                                         set().union(*[_body_tree(sim.model, inner.obj_body_id[o]) for o in others]) if others else set())
                if tilt >= MAX_TILT_DEG or abs(pos[2] - orig[2]) >= MAX_DZ or touch or o_disp >= MAX_OTHER_DISP:
                    n_drop += 1
                    continue
                add(obs, pos[:2] - orig[:2], True)
                got += 1
            n_ok += got
        env.close()
        print(f"{args.suite}/{tid} {target}: {n_ok} shifted frames kept, dropped so far {n_drop}", flush=True)
    np.savez_compressed(out / f"{args.suite}.npz", **{k: np.array(v) for k, v in rec.items()})
    (out / f"{args.suite}.json").write_text(json.dumps(dict(languages=langs, max_shift=MAX_SHIFT, n_dropped=n_drop,
                                                            n_frames=len(rec["img"])), indent=1))
    print(f"RENDER_DONE {args.suite}: {len(rec['img'])} frames, {n_drop} invalid shifts dropped", flush=True)


if __name__ == "__main__":
    main()
