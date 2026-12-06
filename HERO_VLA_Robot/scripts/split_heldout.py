"""Split a data/local dataset into train / held-out parts by episode index.

    python scripts/split_heldout.py real_viewB_v1 real_viewB_tr57 real_viewB_te9 5,13,51,20,57,63,32,39,45

Held-out choice for real_viewB_v1 (3 per task, each from a different recording session):
  middle 5, 13, 51 / rightmost 20, 57, 63 / leftmost 32, 39, 45
"""
import shutil
import sys
from pathlib import Path

from lerobot.datasets import LeRobotDataset, delete_episodes

D = Path(__file__).resolve().parent.parent / "data" / "local"
src, train_name, test_name, held = sys.argv[1:]
held = sorted(int(x) for x in held.split(","))
ds = LeRobotDataset(f"local/{src}", root=D / src)
n = ds.meta.total_episodes
for name, drop in [(train_name, held), (test_name, [i for i in range(n) if i not in held])]:
    shutil.rmtree(D / name, ignore_errors=True)
    out = delete_episodes(ds, episode_indices=drop, output_dir=D / name, repo_id=f"local/{name}")
    print(f"{D / name}: {out.meta.total_episodes} episodes, {out.meta.total_frames} frames")
