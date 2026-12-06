"""Build the per-episode CSVs in data/ from rollout logs written by scripts/eval/eval_rollout.py.

Expected layout (one folder per policy, as in the examples of scripts/eval/run_eval.sh):
    <runs>/<policy>/standard/<suite>/          standard evaluation (10 trials per task)
    <runs>/<policy>/shift{3,6,10}/<suite>/     target shift
    <runs>/<policy>/distractor{6,10}/libero_object/
    <runs>/<policy>/twin6/libero_spatial/
    <runs>/<policy>/repeat{1,2,3}/libero_object/   standard Object evaluation repeated with the same command

First gripper close = first step at which the policy commands the gripper closed; g = end-effector (x, y) at that step.
For a shifted episode and the standard episode with the same task and initial state (trial):
    along = (g_shift - g_0) . u,  perp = component orthogonal to u,  u = settled displacement direction of the moved object
    tau   = along / |settled displacement|          (Eq. 1 of the paper)
Pairs in which either run never closes the gripper are excluded from tau (their success is still recorded).
Initial states without a valid shift (discarded.jsonl, see protocols/README.md) are listed in shift_discarded.csv.
Section 4.4 variants (`*_replicate*`, `*_lora_off_*`, together with all_r16_s42) are written to lora_off_standard/shift.csv.

    python -m scripts.tracking.compute_tau --runs runs/eval --out data
"""
import argparse
import csv
import json
import pathlib

import numpy as np

SUITE = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long"}
LIFT_H = 0.02  # "lifted" = the object rose at least 2 cm (failure-classification threshold, fixed before the experiments)


def jl(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def first_close_xy(run_dir, rec):
    a = np.load(run_dir / rec["steps_file"])
    closed = a["action"][:, 6] > 0 if len(a["action"]) else np.zeros(0, bool)
    on = np.flatnonzero(closed)
    return None if len(on) == 0 else np.asarray(a["eef_pos"][on[0]][:2], float)


def baseline(pol_dir, suite):
    d = pol_dir / "standard" / suite
    return {(r["task_id"], r["trial"]): (r, first_close_xy(d, r)) for r in jl(d / "episodes.jsonl")}


def shifted(pol_dir, exp, suite, base):
    d = pol_dir / exp / suite
    for r in jl(d / "episodes.jsonl"):
        g = first_close_xy(d, r)
        b = base.get((r["task_id"], r["trial"]), (None, None))[1]
        out = dict(task_id=r["task_id"], trial=r["trial"], success=int(bool(r["success"])), shift_cm="", along_cm="", perp_cm="", tau="")
        if g is not None and b is not None:
            u = np.array(r["shift"]["new_pos"])[:2] - np.array(r["shift"]["orig_pos"])[:2]
            dist = float(np.linalg.norm(u))
            u = u / dist
            de = g - b
            out.update(shift_cm=100 * dist, along_cm=float(100 * de @ u), perp_cm=float(100 * de @ np.array([-u[1], u[0]])),
                       tau=float(de @ u / dist))
        yield r, d, out


def first_lifted(run_dir, rec):
    a = np.load(run_dir / rec["steps_file"])
    t = {}
    for name in ("akita_black_bowl_1", "akita_black_bowl_2"):
        z = a["obj_pos"][:, rec["objects"].index(name), 2]
        up = np.flatnonzero(z - z[0] >= LIFT_H)
        t[name] = int(up[0]) if len(up) else None
    t1, t2 = t["akita_black_bowl_1"], t["akita_black_bowl_2"]
    if t1 is None and t2 is None:
        return ""
    return "target" if t2 is None or (t1 is not None and t1 <= t2) else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs, out = pathlib.Path(args.runs), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("standard_eval", "object_shift", "spatial_shift", "distractor_shift", "twin_bowl_shift", "noise_baseline",
                            "shift_discarded")}
    for pol_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
        pol = pol_dir.name
        for suite, short in SUITE.items():
            for r in jl(pol_dir / "standard" / suite / "episodes.jsonl"):
                rows["standard_eval"].append([pol, short, r["task_id"], r["trial"], int(bool(r["success"]))])
        for suite, key in (("libero_object", "object_shift"), ("libero_spatial", "spatial_shift")):
            base = baseline(pol_dir, suite)
            for cm in (3, 6, 10):
                for _, _, o in shifted(pol_dir, f"shift{cm}", suite, base):
                    rows[key].append([pol, cm, o["task_id"], o["trial"], o["success"], o["shift_cm"], o["along_cm"], o["perp_cm"]])
        base = baseline(pol_dir, "libero_object")
        for cm in (6, 10):
            for _, _, o in shifted(pol_dir, f"distractor{cm}", "libero_object", base):
                rows["distractor_shift"].append([pol, cm, o["task_id"], o["trial"], o["success"], o["tau"]])
        base_s = baseline(pol_dir, "libero_spatial")
        for r, d, o in shifted(pol_dir, "twin6", "libero_spatial", base_s):
            rows["twin_bowl_shift"].append([pol, 6, o["task_id"], o["trial"], o["success"], o["tau"], first_lifted(d, r)])
        # initial states discarded because no shift direction was valid; reasons = rejection reasons of the tried directions
        for exp in ("shift3", "shift6", "shift10", "distractor6", "distractor10", "twin6"):
            for suite in ("libero_object", "libero_spatial"):
                for r in jl(pol_dir / exp / suite / "discarded.jsonl"):
                    tried = r["shift"].get("tried", [])
                    reasons = sorted({t.get("reason") or "?" for t in tried}) or ["no_candidate"]
                    rows["shift_discarded"].append([pol, exp.rstrip("0123456789"), SUITE[suite], int(round(r["shift_cm"])), r["task_id"],
                                                    r["trial"], "|".join(reasons)])
        # noise baseline: displacement of the first close between repeated standard runs, projected on the direction and
        # distance of the target-shift episode with the same initial state
        for rep in (1, 2, 3):
            d = pol_dir / f"repeat{rep}" / "libero_object"
            g_rep = {(r["task_id"], r["trial"]): first_close_xy(d, r) for r in jl(d / "episodes.jsonl")}
            if not g_rep:
                continue
            for cm in (3, 6, 10):
                for r, _, o in shifted(pol_dir, f"shift{cm}", "libero_object", base):
                    k = (r["task_id"], r["trial"])
                    g0 = base.get(k, (None, None))[1]
                    if o["tau"] == "" or g_rep.get(k) is None or g0 is None:
                        continue
                    u = np.array(r["shift"]["new_pos"])[:2] - np.array(r["shift"]["orig_pos"])[:2]
                    dist = float(np.linalg.norm(u))
                    rows["noise_baseline"].append([pol, cm, k[0], k[1], rep, float((g_rep[k] - g0) @ (u / dist) / dist)])
    header = dict(standard_eval=["policy", "suite", "task_id", "trial", "success"],
                  object_shift=["policy", "d_cm", "task_id", "trial", "success", "shift_cm", "along_cm", "perp_cm"],
                  spatial_shift=["policy", "d_cm", "task_id", "trial", "success", "shift_cm", "along_cm", "perp_cm"],
                  distractor_shift=["policy", "d_cm", "task_id", "trial", "success", "tau_distractor"],
                  twin_bowl_shift=["policy", "d_cm", "task_id", "trial", "success", "tau_twin", "first_lifted"],
                  noise_baseline=["policy", "d_cm", "task_id", "trial", "repeat", "tau_noise"],
                  shift_discarded=["policy", "kind", "suite", "d_cm", "task_id", "trial", "reasons"])
    # Section 4.4: all_r16_s42, its replicate run and their LoRA switch-off variants go to lora_off_*.csv
    extra = lambda pol: "_lora_off" in pol or "_replicate" in pol
    off = lambda pol: extra(pol) or pol == "all_r16_s42"
    header.update(lora_off_standard=header["standard_eval"], lora_off_shift=header["object_shift"])
    rows["lora_off_standard"] = [r for r in rows["standard_eval"] if off(r[0]) and r[1] == "object"]
    rows["lora_off_shift"] = [r for r in rows["object_shift"] if off(r[0])]
    if not any(extra(r[0]) for r in rows["standard_eval"]):
        rows["lora_off_standard"], rows["lora_off_shift"] = [], []
    for k in ("standard_eval", "object_shift", "spatial_shift", "distractor_shift", "twin_bowl_shift", "noise_baseline", "shift_discarded"):
        rows[k] = [r for r in rows[k] if not extra(r[0])]
    for k, v in rows.items():
        if v:
            with open(out / f"{k}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header[k])
                w.writerows(v)
            print(f"{k}.csv: {len(v)} rows")


if __name__ == "__main__":
    main()
