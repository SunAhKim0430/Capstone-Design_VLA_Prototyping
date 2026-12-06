"""Merge datasets under data/local into a new one (videos kept as separate files).

    python scripts/merge_local.py real_viewB_h1124_v1 real_viewB_v1 human_1124_v1
"""
import shutil
import sys
from pathlib import Path

from lerobot.datasets import LeRobotDataset, merge_datasets

D = Path(__file__).resolve().parent.parent / "data" / "local"
out_name, *names = sys.argv[1:]
parts = [LeRobotDataset(f"local/{n}", root=D / n) for n in names]
shutil.rmtree(D / out_name, ignore_errors=True)
m = merge_datasets(parts, output_repo_id=f"local/{out_name}", output_dir=D / out_name, concatenate_videos=False)
print(f"{D / out_name}: {m.meta.total_episodes} episodes, {m.meta.total_frames} frames, tasks {list(m.meta.tasks.index)}")
