"""Initial target-object position in every LIBERO demonstration -> data/demo_target_positions.csv.

Input: per-task demo states written by extract_demo_states.py (simulator states of the original LIBERO hdf5 demos).
The position is read at demo step 10, after the objects have settled (the policy also starts after 10 wait steps).
Target object: the grasp target in scripts/tracking/thresholds.json (the object the demonstrations grasp first);
for tasks without a grasp, the first goal entity.

    python -m scripts.tracking.demo_target_positions --demo-states <demo_states_dir> --out data/demo_target_positions.csv
"""
import argparse
import csv
import json
import pathlib

import numpy as np

STEP = 10
SUITE = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-states", required=True)
    ap.add_argument("--thresholds", default="scripts/tracking/thresholds.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    th = json.load(open(args.thresholds))["per_task"]
    rows = []
    for suite, short in SUITE.items():
        for jf in sorted((pathlib.Path(args.demo_states) / suite).glob("t*.json")):
            meta = json.loads(jf.read_text())
            d = np.load(jf.with_suffix(".npz"))
            pt = th[f"{suite}/{meta['task_id']}"]
            for demo in meta["demos"]:
                if pt["grasp_task"]:
                    p, name = d[f"{demo}/obj_pos"][STEP, meta["objects"].index(pt["target"])], pt["target"]
                else:
                    p, name = d[f"{demo}/entity_pos"][STEP, 0], meta["entities"][0]
                rows.append([short, meta["task_id"], demo, name, round(float(p[0]), 6), round(float(p[1]), 6)])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "task_id", "demo", "target", "x_m", "y_m"])
        w.writerows(rows)
    print(f"{len(rows)} demos -> {args.out}")


if __name__ == "__main__":
    main()
