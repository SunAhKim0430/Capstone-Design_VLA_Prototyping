"""Build data/simpler_episodes.csv from the per-run episode logs written by patch 0001.

  python scripts/eval/make_episode_csv.py RESULTS_DIR data/simpler_episodes.csv

RESULTS_DIR/<run>/<task>/seed<k>/episodes.jsonl, one line per initial configuration (24 per run).
Run folder names are the evaluation-repo names (left) mapped to model / training seed (right).
"""
import csv, json, sys
from pathlib import Path

TASKS = [("stack_cube", "StackGreenCube"), ("carrot", "PutCarrot"), ("spoon", "PutSpoon"), ("eggplant", "PutEggplant")]
EVAL_SEEDS = range(1234, 1241)
RUNS = [  # run folder, model, training seed (1 = first run, --seed=42; 2..5 = SEED=2..5)
    ("e0", "E0", 1), ("e0_s2", "E0", 2), ("e0_s3", "E0", 3), ("e0_s4", "E0", 4), ("e0_s5", "E0", 5),
    ("e2_340", "E1", 1), ("e2_340_s2", "E1", 2), ("e2_340_s3", "E1", 3), ("e2_340_s4", "E1", 4), ("e2_340_s5", "E1", 5),
    ("e3_340", "E2", 1), ("e3_340_s2", "E2", 2), ("e3_340_s3", "E2", 3), ("e3_340_s4", "E2", 4), ("e3_340_s5", "E2", 5),
    ("e2L", "E1-L", 1), ("e3L", "E2-L", 1), ("e2cb", "E1-C", 1), ("e3cb", "E2-C", 1),
]


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for run, model, train_seed in RUNS:
        for task_dir, task in TASKS:
            for s in EVAL_SEEDS:
                recs = [json.loads(l) for l in open(src / run / task_dir / f"seed{s}" / "episodes.jsonl") if l.strip()]
                assert len(recs) == 24, (run, task_dir, s)
                for r in recs:
                    e = r["episode_stats"]
                    success, grasp, lapa_moved = int(r["success"]), int(e["consecutive_grasp"]), int(r["moved"])
                    failure = ("success" if success else "grasped_not_placed" if grasp
                               else "pushed" if lapa_moved else "no_grasp")
                    rows.append(dict(model=model, train_seed=train_seed, task=task, env_name=r["env_name"],
                                     eval_seed=s, episode=r["obj_episode_id"], success=success, grasp=grasp,
                                     moved=success if grasp else "", failure_type=failure, steps=r["steps"],
                                     lapa_grasp=int(r["grasped"]), lapa_moved=lapa_moved))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out, len(rows), "rows")


if __name__ == "__main__":
    main()
