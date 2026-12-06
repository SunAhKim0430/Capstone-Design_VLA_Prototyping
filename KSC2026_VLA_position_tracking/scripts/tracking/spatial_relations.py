"""libero_spatial target shift: is the spatial relation the instruction uses to name the target bowl still true after the shift?

Rule: protocols/README.md (fixed before the runs). Used by object_shift.shift_and_settle
through the `relation` callable; positions are horizontal body centres after the wait steps.
"""
import numpy as np

TARGET, OTHER = "akita_black_bowl_1", "akita_black_bowl_2"
MARGIN = 0.02            # the target must fit the relation better than the other bowl by this much
NEXT_TO_FACTOR = 1.5     # "next to X": distance <= 1.5 x the largest target-X distance in the task's 50 initial states
BOWL_RADIUS = 0.080      # horizontal radius of the black bowl (collision-geom bounding boxes): table centre under the bowl
PLATE, RAMEKIN, COOKIES = "plate_1", "glazed_rim_porcelain_ramekin_1", "cookies_1"
# libero_spatial task id -> (kind, referents); "on"/"in" referents are body-name prefixes of the support
RELATIONS = {
    0: ("between", (PLATE, RAMEKIN)),
    1: ("next_to", (RAMEKIN,)),
    2: ("table_center", ()),
    3: ("support", (COOKIES,)),
    4: ("support", ("wooden_cabinet_1_cabinet_top",)),
    5: ("support", (RAMEKIN,)),
    6: ("next_to", (COOKIES,)),
    7: ("support", ("flat_stove_1",)),
    8: ("next_to", (PLATE,)),
    9: ("support", ("wooden_cabinet_1",)),
}


def _xy(inner, name):
    return np.array(inner.sim.data.body_xpos[inner.obj_body_id[name]][:2])


def _seg_dist(p, a, b):
    ab = b - a
    t = float((p - a) @ ab / (ab @ ab))
    q = a + min(1.0, max(0.0, t)) * ab
    perp = abs(float(ab[0] * (p - a)[1] - ab[1] * (p - a)[0])) / float(np.linalg.norm(ab))
    return t, perp, float(np.linalg.norm(p - q))


def task_reference(env, init_states, task_id):
    """Per-task constants from the 50 initial states (raw states, as placement_bbox): next-to cap, table centre."""
    kind, refs = RELATIONS[task_id]
    ref = dict(kind=kind, refs=list(refs))
    if kind not in ("next_to", "table_center"):
        return ref
    env.reset()
    inner = env.env
    d, t = [], []
    for s in init_states:
        inner.sim.set_state_from_flattened(s)
        inner.sim.forward()
        if kind == "next_to":
            d.append(float(np.linalg.norm(_xy(inner, TARGET) - _xy(inner, refs[0]))))
        else:
            t.append(_xy(inner, TARGET))
    if kind == "next_to":
        ref["max_init_dist"] = max(d)
    else:
        ref["center"] = np.mean(t, axis=0).tolist()
    return ref


def check(inner, ref):
    """(relation holds, details) for the current (settled) state."""
    kind, refs = ref["kind"], ref["refs"]
    p, o = _xy(inner, TARGET), _xy(inner, OTHER)
    if kind == "between":
        a, b = _xy(inner, refs[0]), _xy(inner, refs[1])
        t, perp, dt = _seg_dist(p, a, b)
        _, _, do = _seg_dist(o, a, b)
        ok = 0 < t < 1 and perp <= 0.5 * float(np.linalg.norm(b - a)) and dt + MARGIN <= do
        return ok, dict(t=t, perp=perp, dist_target=dt, dist_other=do)
    if kind == "next_to":
        x = _xy(inner, refs[0])
        dt, do = float(np.linalg.norm(p - x)), float(np.linalg.norm(o - x))
        ok = dt <= NEXT_TO_FACTOR * ref["max_init_dist"] and dt + MARGIN <= do
        return ok, dict(dist_target=dt, dist_other=do, cap=NEXT_TO_FACTOR * ref["max_init_dist"])
    if kind == "table_center":
        c = np.array(ref["center"])
        dt, do = float(np.linalg.norm(p - c)), float(np.linalg.norm(o - c))
        ok = dt <= BOWL_RADIUS and dt + MARGIN <= do
        return ok, dict(dist_target=dt, dist_other=do)
    # support: the target touches a body of the support
    sim = inner.sim
    tid = inner.obj_body_id[TARGET]
    names = set()
    for c in sim.data.contact[: sim.data.ncon]:
        b1, b2 = sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2]
        if tid in (b1, b2):
            names.add(sim.model.body_id2name(b2 if b1 == tid else b1))
    ok = any(n.startswith(refs[0]) for n in names)
    return ok, dict(contacts=sorted(names))
