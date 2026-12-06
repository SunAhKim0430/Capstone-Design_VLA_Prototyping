"""Cut the still part at the start of every robot demo (the operator waits ~3.5 s before moving).

    python scripts/trim_idle.py shoot2_r72 shoot2_r72_trim [--keep 0.3] [--thresh 3]

An episode starts KEEP seconds before the first frame whose action differs from the first action
by more than THRESH degrees on any arm joint (gripper ignored). Videos are re-encoded.
Why: with a still start in the data the policy cannot tell when to begin and twitches at rest.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
import pandas as pd

from lerobot.datasets.lerobot_dataset import LeRobotDataset

D = Path(__file__).resolve().parent.parent / "data" / "local"


def episode_frames(ds, e, cam, n):
    """decode one episode's frames of one camera sequentially (much faster than random access)."""
    f = ds.root / ds.meta.get_video_file_path(int(e["episode_index"]), cam)
    t0 = e[f"videos/{cam}/from_timestamp"]
    out = []
    with av.open(str(f)) as c:
        st = c.streams.video[0]
        c.seek(int(t0 / st.time_base), stream=st, backward=True)
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base)
            if t < t0 - 0.5 / ds.meta.fps:
                continue
            out.append(fr.to_ndarray(format="rgb24"))
            if len(out) == n:
                break
    assert len(out) == n, (cam, len(out), n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep", type=float, default=0.3)
    ap.add_argument("--thresh", type=float, default=3.0)
    a = ap.parse_args()
    src = LeRobotDataset(f"local/{a.src}", root=D / a.src)
    fps = src.meta.fps
    feats = {k: dict(v) for k, v in src.meta.features.items()
             if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    for v in feats.values():
        v.pop("info", None)
        v["shape"] = tuple(v["shape"])
    out = D / a.dst
    assert not out.exists(), f"{out} exists"
    dst = LeRobotDataset.create(repo_id=f"local/{a.dst}", fps=fps, features=feats, root=out,
                                robot_type=src.meta.robot_type, use_videos=True,
                                image_writer_threads=0, encoder_threads=4)
    data = pd.DataFrame({c: np.asarray(src.hf_dataset[c]).astype(int) for c in ("episode_index", "index")})
    act = np.stack(src.hf_dataset["action"])
    cams = [k for k in feats if feats[k]["dtype"] == "video"]
    cut = []
    for ep in sorted(data.episode_index.unique()):
        idx = data.index[data.episode_index == ep].to_numpy()
        a5 = act[idx, :5]
        moved = np.abs(a5 - a5[0]).max(1) > a.thresh
        s = max(0, int(np.argmax(moved)) - int(a.keep * fps)) if moved.any() else 0
        cut.append(s / fps)
        e = src.meta.episodes[int(ep)]
        vids = {c: episode_frames(src, e, c, len(idx)) for c in cams}
        task = src.meta.tasks.index[src.hf_dataset[int(idx[0])]["task_index"].item()]
        for j, i in enumerate(idx[s:], start=s):
            row = src.hf_dataset[int(i)]
            fr = {k: np.asarray(row[k]) for k in feats if k not in cams}
            for c in cams:
                fr[c] = vids[c][j]
            fr["task"] = task
            dst.add_frame(fr)
        dst.save_episode(parallel_encoding=False)
        print(f"ep {ep}: cut {s / fps:.1f}s, kept {len(idx) - s} frames", flush=True)
    dst.finalize()
    print(f"{out}: {dst.meta.total_episodes} eps, {dst.meta.total_frames} frames; "
          f"cut median {np.median(cut):.1f}s max {max(cut):.1f}s")


if __name__ == "__main__":
    main()
