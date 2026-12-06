"""Remove the wrist_roll target leak (12-04) from a robot or human dataset.

    python scripts/wroll_fix.py shoot2_r72_trim shoot2_r72_trim_wr
    python scripts/wroll_fix.py human_s2_v2 human_s2_v2_wr --human

Why: wrist_roll never turns in the shoot2 demos, but its state reading drifted between the
per-target recording sessions (leftmost ~136.4, middle ~134.8, rightmost ~135.2), so the policy
read the target from it. On the real robot it reads ~135 once moving, which pulled it to the right.
Fix: state wrist_roll = random per-episode value U(134.5, 137.5) + small per-frame noise,
drawn independently of the target, so it carries no target information.
--human also sets the human action wrist_roll to the robot's command value (-168.3): the human
builder had copied the state value (135.1) into the action, a different number than the
robot's leader arm sends.
--human also maps the human gripper action to the robot's command values: the human builder used
the gripper STATE as action (holding = 88.9), but the robot's leader commands 81.3 while holding
(the bottle stops the jaw at ~88.9 and the gap is the squeeze). Without this the human data
teaches a weak grip. Map: <=88.9 -> 81.3, 88.9..99.7 linearly -> 81.3..100.

Videos are hard links to the source (no extra disk); data parquet and stats are rewritten.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent.parent / "data" / "local"
LO, HI, NOISE = 134.5, 137.5, 0.15
ROBOT_ACT_WROLL = -168.31   # median action wrist_roll of shoot2_r72_trim
H_HOLD, H_OPEN, R_CLOSE, R_OPEN = 88.9, 99.7, 81.3, 100.0   # human state hold/open, robot command closed/open
QS = (0.01, 0.10, 0.50, 0.90, 0.99)


def stats(x):
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0),
           "count": np.array([len(x)])}
    for q in QS:
        out[f"q{int(round(q * 100)):02d}"] = np.quantile(x, q, axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--human", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, dst = D / a.src, D / a.dst
    assert not dst.exists(), dst
    subprocess.run(["cp", "-al", str(src), str(dst)], check=True)   # hard links
    rng = np.random.default_rng(a.seed)

    files = sorted((dst / "data").rglob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    for f, d in zip(files, dfs):
        s = np.stack(d["observation.state"].to_numpy()).astype(np.float32)
        act = np.stack(d["action"].to_numpy()).astype(np.float32)
        for ep in np.unique(d.episode_index):
            m = (d.episode_index == ep).to_numpy()
            s[m, 4] = rng.uniform(LO, HI) + rng.normal(0, NOISE, m.sum())
        if a.human:
            act[:, 4] = ROBOT_ACT_WROLL
            g = act[:, 5]
            act[:, 5] = np.where(g <= H_HOLD, R_CLOSE,
                                 R_CLOSE + (g - H_HOLD) * (R_OPEN - R_CLOSE) / (H_OPEN - H_HOLD))
        d["observation.state"] = list(s)
        d["action"] = list(act)
        f.unlink()                       # break the hard link before writing
        d.to_parquet(f)
    d = pd.concat(dfs, ignore_index=True)

    # per-episode stats (merge_datasets aggregates these) and global stats.json
    for f in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        e = pd.read_parquet(f)
        for key in ("observation.state", "action"):
            cols = {k: [] for k in stats(np.zeros((2, 6)))}
            for ep in e.episode_index:
                x = np.stack(d.loc[d.episode_index == ep, key].to_numpy()).astype(np.float64)
                for k, v in stats(x).items():
                    cols[k].append(v)
            for k, v in cols.items():
                e[f"stats/{key}/{k}"] = v
        f.unlink()
        e.to_parquet(f)
    sp = dst / "meta" / "stats.json"
    st = json.loads(sp.read_text())
    for key in ("observation.state", "action"):
        x = np.stack(d[key].to_numpy()).astype(np.float64)
        st[key] = {k: v.tolist() for k, v in stats(x).items()}
    sp.unlink()
    sp.write_text(json.dumps(st, indent=4))
    s = np.stack(d["observation.state"].to_numpy())
    print(f"{dst}: {d.episode_index.nunique()} eps; state wroll {s[:, 4].min():.2f}..{s[:, 4].max():.2f}; "
          f"action wroll median {np.median(np.stack(d['action'].to_numpy())[:, 4]):.2f}")


if __name__ == "__main__":
    main()
