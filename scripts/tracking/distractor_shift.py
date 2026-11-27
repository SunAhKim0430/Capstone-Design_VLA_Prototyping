"""Control conditions: move an object that is NOT the target (Section 3.4 of the paper).

Rules: protocols/README.md (fixed before any rollout). The target shift (object_shift.py) is not changed; this module
reuses its candidate ranking and contact checks.

  distractor (libero_object): the non-goal movable objects (info["other_objects"]) are tried nearest-to-target first
              (horizontal distance in the settled unshifted scene); for each, the 8 directions in object_shift's order.
  twin       (libero_spatial): the other black bowl (akita_black_bowl_2) only.
Validity after the usual wait steps, relative to the unshifted settled scene (object_shift rules applied to the MOVED object):
  moved object: tilt < 15 deg, |dz| < 1 cm, touches no other movable object (the target included);
  every other movable object moved < 3 cm (MAX_OTHER_DISP of object_shift);
  added here: the target itself moved < 1 cm (TARGET_STILL), so that the target position is the unshifted one;
  twin only: the instruction still names the target (spatial_relations.check, unchanged), and for the "on / in X"
             tasks the other bowl touches no body of X (otherwise two bowls would be "on the stove").
The first valid (object, direction) is used; if none, the initial state is discarded.

    # dry run without a policy (CPU, no rendering)
    python -m scripts.tracking.distractor_shift --suite libero_object --mode distractor --trials 5 --dists 6,10 --out <json>
    python -m scripts.tracking.distractor_shift --suite libero_spatial --mode twin --trials 5 --dists 6 --out <json>
"""
import argparse
import json
import pathlib

import numpy as np

from scripts.tracking.object_shift import (DUMMY_ACTION, MAX_DZ, MAX_OTHER_DISP, MAX_TILT_DEG, _body_tree, _quat_angle_deg,
                                       _touching_bodies, candidates, placement_bbox)

TARGET_STILL = 0.01
TWIN = "akita_black_bowl_2"


def _settle(env, init_state, num_steps_wait, mover=None, delta=None):
    env.reset()
    obs = env.set_init_state(init_state)
    inner = env.env
    if mover is not None:
        sim = inner.sim
        qadr = sim.model.get_joint_qpos_addr(inner.objects_dict[mover].joints[0])[0]
        sim.data.qpos[qadr : qadr + 2] += np.array(delta)
        sim.forward()
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return obs, inner


def movers_for(mode, inner, target, other_objects):
    if mode == "twin":
        return [TWIN] if TWIN in other_objects else []
    p = np.array(inner.sim.data.body_xpos[inner.obj_body_id[target]][:2])
    return sorted(other_objects, key=lambda o: float(np.linalg.norm(np.array(inner.sim.data.body_xpos[inner.obj_body_id[o]][:2]) - p)))


def twin_support_ok(inner, ref):
    """for 'on / in X' tasks: the other bowl must not touch X."""
    if ref is None or ref["kind"] != "support":
        return True, None
    sim = inner.sim
    bid = inner.obj_body_id[TWIN]
    names = set()
    for c in sim.data.contact[: sim.data.ncon]:
        b1, b2 = sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2]
        if bid in (b1, b2):
            names.add(sim.model.body_id2name(b2 if b1 == bid else b1))
    bad = sorted(n for n in names if n.startswith(ref["refs"][0]))
    return not bad, dict(other_bowl_on_support=bad)


def shift_other_and_settle(env, init_state, target, objects, other_objects, dist_m, mode, num_steps_wait=10, bbox=None,
                           relation=None, rel_ref=None):
    """Like object_shift.shift_and_settle, but moves a non-target object. Returns (obs, info)."""
    obs, inner = _settle(env, init_state, num_steps_wait)
    pos_ref = {o: np.array(inner.sim.data.body_xpos[inner.obj_body_id[o]]) for o in objects}
    quat_ref = {o: np.array(inner.sim.data.body_xquat[inner.obj_body_id[o]]) for o in objects}
    order = movers_for(mode, inner, target, other_objects)
    tried = []
    for mover in order:
        env.reset()
        env.set_init_state(init_state)
        cands = candidates(env.env, mover, objects, dist_m, bbox)
        for cand in cands:
            if cand["penetrations"] > 0:
                tried.append(dict(cand, moved_object=mover, valid=False, reason="penetration"))
                continue
            obs, inner = _settle(env, init_state, num_steps_wait, mover, cand["delta"])
            sim = inner.sim
            mid = inner.obj_body_id[mover]
            pos = np.array(sim.data.body_xpos[mid])
            tilt = _quat_angle_deg(quat_ref[mover], np.array(sim.data.body_xquat[mid]))
            dz = float(pos[2] - pos_ref[mover][2])
            rest = [o for o in objects if o != mover]
            disp = {o: float(np.linalg.norm(np.array(sim.data.body_xpos[inner.obj_body_id[o]]) - pos_ref[o])) for o in rest}
            o_disp = max(v for o, v in disp.items() if o != target) if len(rest) > 1 else 0.0
            t_disp = disp[target]
            mb = _body_tree(sim.model, mid)
            ob = set().union(*[_body_tree(sim.model, inner.obj_body_id[o]) for o in rest]) if rest else set()
            touch = _touching_bodies(sim, mb, ob)
            reason = ("tipped" if tilt >= MAX_TILT_DEG else "height_changed" if abs(dz) >= MAX_DZ else "touches_other" if touch
                      else "target_moved" if t_disp >= TARGET_STILL else "moved_other" if o_disp >= MAX_OTHER_DISP else None)
            rel = None
            if relation is not None:
                holds, rel = relation(inner)
                if reason is None and not holds:
                    reason = "relation_broken"
            if mode == "twin":
                ok, sup = twin_support_ok(inner, rel_ref)
                if reason is None and not ok:
                    reason = "other_bowl_on_support"
                if sup is not None:
                    rel = dict(rel or {}, **sup)
            res = dict(cand, moved_object=mover, valid=reason is None, reason=reason, tilt_deg=tilt, dz=dz, other_disp=o_disp,
                       target_disp=t_disp, actual_shift=float(np.linalg.norm(pos[:2] - pos_ref[mover][:2])), new_pos=pos.tolist(),
                       mover_orig_pos=pos_ref[mover].tolist())
            if rel is not None:
                res["relation"] = rel
            tried.append(res)
            if reason is None:
                return obs, dict(valid=True, mode=mode, target=target, moved_object=mover, dist_m=dist_m,
                                 orig_pos=pos_ref[mover].tolist(), target_pos=pos_ref[target].tolist(), chosen=res,
                                 n_tried=len(tried), tried=tried)
    return None, dict(valid=False, mode=mode, target=target, moved_object=None, dist_m=dist_m, orig_pos=None,
                      target_pos=pos_ref[target].tolist(), chosen=None, n_tried=len(tried), tried=tried)


def main():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    from examples.LIBERO.eval_libero_logged import _goal_info

    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--mode", choices=["distractor", "twin"], required=True)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--dists", default="6,10")
    ap.add_argument("--thresholds", default="scripts/tracking/thresholds.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-ids", default="")
    args = ap.parse_args()
    th = json.load(open(args.thresholds))
    suite = benchmark.get_benchmark_dict()[args.suite]()
    report = {}
    for tid in ([int(t) for t in args.task_ids.split(",")] if args.task_ids else range(suite.n_tasks)):
        pt = th["per_task"][f"{args.suite}/{tid}"]
        if not pt["grasp_task"]:
            continue
        task = suite.get_task(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        env.seed(7)
        init = suite.get_task_init_states(tid)
        env.reset()
        info = _goal_info(env.env)
        objects = info["objects"]
        bbox = placement_bbox(env, init, objects)
        relation, ref = None, None
        if args.mode == "twin":
            from scripts.tracking import spatial_relations as rel

            ref = rel.task_reference(env, init, tid)
            relation = lambda inner, ref=ref: rel.check(inner, ref)
        for dist in [float(x) for x in args.dists.split(",")]:
            rows = []
            for trial in range(args.trials):
                _, inf = shift_other_and_settle(env, init[trial], pt["target"], objects, info["other_objects"], dist / 100.0, args.mode,
                                                bbox=bbox, relation=relation, rel_ref=ref)
                c = inf["chosen"] or {}
                rows.append(dict(trial=trial, valid=inf["valid"], n_tried=inf["n_tried"], moved_object=inf["moved_object"],
                                 direction_deg=c.get("direction_deg"), actual_shift=c.get("actual_shift"), target_disp=c.get("target_disp"),
                                 dist_moved_to_target=(float(np.linalg.norm(np.array(c["new_pos"])[:2] - np.array(inf["target_pos"])[:2]))
                                                       if inf["valid"] else None),
                                 reasons=[t["reason"] for t in inf["tried"] if not t["valid"]]))
            report[f"{args.suite}/{tid}/{dist:g}cm"] = rows
            fmt = lambda v, k=100: None if v is None else round(k * v, 1)
            print(f"{args.suite}/{tid} {pt['target']:22s} {dist:4g} cm: valid {sum(r['valid'] for r in rows)}/{len(rows)} "
                  f"moved {[r['moved_object'] for r in rows]} dirs {[r['direction_deg'] for r in rows]} tried {[r['n_tried'] for r in rows]} "
                  f"shift {[fmt(r['actual_shift']) for r in rows]} target_disp_mm {[fmt(r['target_disp'], 1000) for r in rows]} "
                  f"moved-to-target cm {[fmt(r['dist_moved_to_target']) for r in rows]}", flush=True)
        env.close()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
