"""Target-object shift: move the target object in the initial state by a given distance on the table.

Procedure (deterministic for a given task / initial state / distance):
  1. candidate directions: N_DIR equally spaced angles in the world x-y plane;
  2. candidates whose new position penetrates another body are dropped; candidates that stay inside the region
     where movable objects are placed in this task's 50 initial states (x-y bounding box + BBOX_MARGIN) come first,
     so the object stays in view and in reach; within each group they are ranked by clearance (distance from the
     new position to the nearest other movable object, centre to centre);
  3. the best candidate is applied (free-joint x, y of the object), then the usual wait steps let it settle;
  4. validity after settling: the object did not tip (rotation < MAX_TILT_DEG), stayed on the same support
     (|dz| < MAX_DZ), touches no other movable object, and no other movable object moved more than MAX_OTHER_DISP;
     all relative to the same initial state settled WITHOUT the shift (that settled position is the "original
     position" of the target in the analysis).
     If invalid, the next candidate is tried; if none is valid the initial state is discarded.

    # dry run without a policy (CPU, no rendering): how many initial states are usable, which directions are chosen
    python -m scripts.tracking.object_shift --suite libero_object --trials 5 --dists 3,6,10 --out <json>
"""
import argparse
import json
import pathlib

import numpy as np

N_DIR = 8
MAX_TILT_DEG = 15.0
MAX_DZ = 0.01
# Other objects may end up a little differently than in the unshifted scene even when the shift does not disturb
# them: in some layouts ("bowl next to the plate") the target nudges its neighbour by 15-19 mm while settling in the
# ORIGINAL scene, and that nudge disappears once the target is moved away. Only a change as large as the
# wrong-object threshold of the failure classification (3 cm) invalidates the state; the actual value is logged as `other_disp`.
MAX_OTHER_DISP = 0.03
BBOX_MARGIN = 0.02
DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _quat_angle_deg(q0, q1):
    """Rotation angle between two (w, x, y, z) quaternions."""
    d = abs(float(np.dot(q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1))))
    return float(np.degrees(2 * np.arccos(min(1.0, d))))


def _body_tree(model, body_id):
    """Ids of body_id and all its descendants."""
    ids = {body_id}
    for b in range(model.nbody):
        p = b
        while p != 0:
            p = model.body_parentid[p]
            if p == body_id:
                ids.add(b)
                break
    return ids


def _touching_bodies(sim, bodies_a, bodies_b, penetration_only=False):
    n = 0
    for c in sim.data.contact[: sim.data.ncon]:
        b1, b2 = sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2]
        if (b1 in bodies_a and b2 in bodies_b) or (b2 in bodies_a and b1 in bodies_b):
            if not penetration_only or c.dist < -1e-3:
                n += 1
    return n


def placement_bbox(env, init_states, objects):
    """x-y bounding box (xmin, ymin, xmax, ymax) of all movable objects over the task's initial states."""
    env.reset()
    xy = []
    for s in init_states:
        env.env.sim.set_state_from_flattened(s)
        env.env.sim.forward()
        xy.append([env.env.sim.data.body_xpos[env.env.obj_body_id[o]][:2] for o in objects])
    xy = np.array(xy).reshape(-1, 2)
    return [float(v) for v in (*xy.min(0), *xy.max(0))]


def candidates(inner, target, objects, dist_m, bbox=None):
    """Rank shift directions for `target`; returns a list of dicts (best first) without changing the state."""
    sim = inner.sim
    qadr = sim.model.get_joint_qpos_addr(inner.objects_dict[target].joints[0])[0]
    state0 = np.array(sim.get_state().flatten())
    pos0 = np.array(sim.data.body_xpos[inner.obj_body_id[target]])
    tgt_bodies = _body_tree(sim.model, inner.obj_body_id[target])
    other_names = [o for o in objects if o != target]
    other_bodies = set().union(*[_body_tree(sim.model, inner.obj_body_id[o]) for o in other_names]) if other_names else set()
    other_xy = np.array([sim.data.body_xpos[inner.obj_body_id[o]][:2] for o in other_names]).reshape(-1, 2)
    out = []
    for k in range(N_DIR):
        ang = 2 * np.pi * k / N_DIR
        delta = dist_m * np.array([np.cos(ang), np.sin(ang)])
        sim.data.qpos[qadr : qadr + 2] += delta
        sim.forward()
        pen = _touching_bodies(sim, tgt_bodies, other_bodies, penetration_only=True)
        clear = float(np.linalg.norm(other_xy - (pos0[:2] + delta), axis=1).min()) if len(other_xy) else float("inf")
        new_xy = pos0[:2] + delta
        inside = bbox is None or bool(bbox[0] - BBOX_MARGIN <= new_xy[0] <= bbox[2] + BBOX_MARGIN
                                      and bbox[1] - BBOX_MARGIN <= new_xy[1] <= bbox[3] + BBOX_MARGIN)
        out.append(dict(direction_deg=float(np.degrees(ang)), delta=delta.tolist(), penetrations=int(pen),
                        clearance=clear, in_bbox=inside))
        sim.set_state_from_flattened(state0)
        sim.forward()
    out.sort(key=lambda c: (c["penetrations"] > 0, not c["in_bbox"], -c["clearance"]))
    return out


def shift_and_settle(env, init_state, target, objects, dist_m, num_steps_wait=10, bbox=None, relation=None):
    """Returns (obs, info). info["valid"] is False when no candidate direction gave a valid initial state.

    relation: optional callable(inner_env) -> (holds, details), evaluated after settling; a direction whose result
    breaks it is invalid ("relation_broken"). Used for libero_spatial (spatial_relations.py); None = no relation check (libero_object).

    env: LIBERO ControlEnv / OffScreenRenderEnv. The env is left in the settled, shifted state (after the wait steps),
    i.e. at the point where the policy takes over in the normal evaluation loop.
    """
    others = [o for o in objects if o != target]
    # reference: the unshifted initial state after the same wait steps (objects settle ~2 cm in these steps).
    # Its target position is the "original position" used in the analysis.
    env.reset()
    env.set_init_state(init_state)
    for _ in range(num_steps_wait):
        env.step(DUMMY_ACTION)
    inner = env.env
    orig_pos = np.array(inner.sim.data.body_xpos[inner.obj_body_id[target]])
    orig_quat = np.array(inner.sim.data.body_xquat[inner.obj_body_id[target]])
    o_ref = np.array([inner.sim.data.body_xpos[inner.obj_body_id[o]] for o in others])
    env.reset()
    env.set_init_state(init_state)
    inner = env.env
    cands = candidates(inner, target, objects, dist_m, bbox)
    tried = []
    for cand in cands:
        if cand["penetrations"] > 0:
            tried.append(dict(cand, valid=False, reason="penetration"))
            continue
        env.reset()
        obs = env.set_init_state(init_state)
        inner = env.env
        sim = inner.sim
        tid = inner.obj_body_id[target]
        qadr = sim.model.get_joint_qpos_addr(inner.objects_dict[target].joints[0])[0]
        sim.data.qpos[qadr : qadr + 2] += np.array(cand["delta"])
        sim.forward()
        for _ in range(num_steps_wait):
            obs, _, _, _ = env.step(DUMMY_ACTION)
        pos = np.array(sim.data.body_xpos[tid])
        tilt = _quat_angle_deg(orig_quat, np.array(sim.data.body_xquat[tid]))
        dz = float(pos[2] - orig_pos[2])
        o_disp = float(np.linalg.norm(np.array([sim.data.body_xpos[inner.obj_body_id[o]] for o in others]) - o_ref, axis=1).max()) if others else 0.0
        tgt_bodies = _body_tree(sim.model, tid)
        other_bodies = set().union(*[_body_tree(sim.model, inner.obj_body_id[o]) for o in others]) if others else set()
        touch = _touching_bodies(sim, tgt_bodies, other_bodies)
        reason = ("tipped" if tilt >= MAX_TILT_DEG else "height_changed" if abs(dz) >= MAX_DZ
                  else "touches_other" if touch else "moved_other" if o_disp >= MAX_OTHER_DISP else None)
        rel = None
        if relation is not None:
            holds, rel = relation(inner)
            if reason is None and not holds:
                reason = "relation_broken"
        res = dict(cand, valid=reason is None, reason=reason, tilt_deg=tilt, dz=dz, other_disp=o_disp,
                   actual_shift=float(np.linalg.norm(pos[:2] - orig_pos[:2])), new_pos=pos.tolist())
        if rel is not None:
            res["relation"] = rel
        tried.append(res)
        if reason is None:
            return obs, dict(valid=True, target=target, dist_m=dist_m, orig_pos=orig_pos.tolist(), chosen=res,
                             n_tried=len(tried), tried=tried)
    return None, dict(valid=False, target=target, dist_m=dist_m, orig_pos=orig_pos.tolist(), chosen=None,
                      n_tried=len(tried), tried=tried)


def main():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--dists", default="3,6,10")
    ap.add_argument("--thresholds", default="scripts/tracking/thresholds.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--relation", action="store_true", help="libero_spatial: also require the instruction's spatial relation")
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
        objects = list(env.env.objects_dict.keys())
        bbox = placement_bbox(env, init, objects)
        relation = None
        if args.relation:
            from scripts.tracking import spatial_relations as rel

            ref = rel.task_reference(env, init, tid)
            relation = lambda inner, ref=ref: rel.check(inner, ref)
        for dist in [float(x) for x in args.dists.split(",")]:
            rows = []
            for trial in range(args.trials):
                _, info = shift_and_settle(env, init[trial], pt["target"], objects, dist / 100.0, bbox=bbox, relation=relation)
                rows.append(dict(trial=trial, valid=info["valid"], n_tried=info["n_tried"],
                                 direction_deg=info["chosen"]["direction_deg"] if info["valid"] else None,
                                 actual_shift=info["chosen"]["actual_shift"] if info["valid"] else None,
                                 clearance=info["chosen"]["clearance"] if info["valid"] else None,
                                 in_bbox=info["chosen"]["in_bbox"] if info["valid"] else None,
                                 reasons=[t["reason"] for t in info["tried"] if not t["valid"]]))
            report[f"{args.suite}/{tid}/{dist:g}cm"] = rows
            print(f"{args.suite}/{tid} {pt['target']:22s} {dist:4g} cm: valid {sum(r['valid'] for r in rows)}/{len(rows)} "
                  f"dirs {[r['direction_deg'] for r in rows]} tried {[r['n_tried'] for r in rows]} "
                  f"shift {[None if r['actual_shift'] is None else round(100 * r['actual_shift'], 1) for r in rows]} "
                  f"in_bbox {[r['in_bbox'] for r in rows]} clearance {[None if r['clearance'] is None else round(100 * r['clearance']) for r in rows]}", flush=True)
        env.close()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
