"""Build one training dataset from the reviewed real SO-101 sessions (run on the server).

    python scripts/build_real_dataset.py review/usable_episodes.json real_viewB_v1 --view B
    python scripts/build_real_dataset.py shoot_v2/ledger.json shoot2_r72 --src shoot_v2/robot   (12-03 reshoot)

Reads the review file (session -> keep list), copies each session with only its
"keep" episodes (lerobot delete_episodes, originals in local/ are untouched), then
merges the copies into data/local/<name>. Sessions whose "view" does not start with
--view are skipped (sessions without a "view" are always used). "maybe" episodes are dropped
unless --with-maybe. A ledger with a top-level "robot" key (shoot_v2/ledger.json) is read too.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lerobot.datasets import LeRobotDataset, delete_episodes, merge_datasets

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "local"
OUT = ROOT / "data" / "local"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("review", type=Path)
    p.add_argument("name")
    p.add_argument("--view", default="B")
    p.add_argument("--with-maybe", action="store_true")
    p.add_argument("--src", type=Path, default=SRC, help="folder holding the session folders")
    args = p.parse_args()

    review = json.loads(args.review.read_text())
    review = review.get("robot", review)
    src = args.src.resolve()
    parts_dir = OUT / f"_{args.name}_parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts, total = [], {}
    for sess, r in review.items():
        if sess.startswith("_") or not isinstance(r, dict) or not r.get("view", args.view).startswith(args.view):
            continue
        keep = sorted(set(r["keep"]) | (set(r["maybe"]) if args.with_maybe else set()))
        if not keep:
            continue
        ds = LeRobotDataset(f"local/{sess}", root=src / sess)
        drop = [i for i in range(ds.meta.total_episodes) if i not in keep]
        dst = parts_dir / sess
        if drop:
            part = delete_episodes(ds, episode_indices=drop, output_dir=dst, repo_id=f"local/_part_{sess}")
        else:
            shutil.copytree(src / sess, dst)
            part = LeRobotDataset(f"local/_part_{sess}", root=dst)
        task = sess.split("_")[1]
        total[task] = total.get(task, 0) + part.meta.total_episodes
        print(f"{sess}: keep {part.meta.total_episodes}/{ds.meta.total_episodes}")
        parts.append(part)

    out = OUT / args.name
    shutil.rmtree(out, ignore_errors=True)
    # concatenate_videos=False: laptop-encoded and server re-encoded AV1 files have different
    # timestamps, and concatenating them fails in the muxer. One file per source is fine for training.
    merged = merge_datasets(parts, output_repo_id=f"local/{args.name}", output_dir=out, concatenate_videos=False)
    shutil.rmtree(parts_dir)
    print(f"\n{out}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames; per task {total}")


if __name__ == "__main__":
    main()
