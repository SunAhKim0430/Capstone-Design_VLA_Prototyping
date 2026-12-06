"""로봇 시연 세션(LeRobot 형식) 점검.

    python scripts/review_robot_session.py <session_dir> [--out review/shoot_v2]

에피소드마다: 길이, 관절 이동량, 그리퍼 열림/닫힘, 리더-팔로워 차이 출력.
미리보기: <out>/<session>_front.jpg, <session>_wrist.jpg (에피소드당 한 줄, 8장면)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]


def frames_at(mp4: Path, times: list[float], size=(208, 156)):
    cap = cv2.VideoCapture(str(mp4))
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        out.append(cv2.resize(f, size) if ok else np.zeros((size[1], size[0], 3), np.uint8))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", default=str(ROOT / "review" / "shoot_v2"))
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    s = Path(a.session)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((s / "meta" / "info.json").read_text())
    fps = info["fps"]
    eps = pd.read_parquet(s / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    data = pd.read_parquet(s / "data" / "chunk-000" / "file-000.parquet")
    tasks = pd.read_parquet(s / "meta" / "tasks.parquet")
    print(f"{s.name}: {len(eps)} eps, task(s) {list(tasks.index)}")

    sheets = {}
    for cam in ("front", "wrist"):
        rows = []
        for _, e in eps.iterrows():
            t0 = e[f"videos/observation.images.{cam}/from_timestamp"]
            t1 = e[f"videos/observation.images.{cam}/to_timestamp"]
            ts = np.linspace(t0 + 0.05, t1 - 0.1, a.n)
            fr = frames_at(s / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4", ts)
            for i, (f, t) in enumerate(zip(fr, ts)):
                lab = f"ep{int(e.episode_index)} {t - t0:.0f}s" if i == 0 else f"{t - t0:.0f}s"
                cv2.putText(f, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            rows.append(np.hstack(fr))
        p = out / f"{s.name}_{cam}.jpg"
        cv2.imwrite(str(p), np.vstack(rows))
        sheets[cam] = p

    for _, e in eps.iterrows():
        d = data[data.episode_index == e.episode_index]
        act = np.stack(d["action"].to_numpy())
        st = np.stack(d["observation.state"].to_numpy())
        rng = st.max(0) - st.min(0)
        diff = np.median(np.abs(act - st), 0)
        g = st[:, 5]
        # still at the end: last 2 s motion
        tail = np.abs(np.diff(st[-2 * fps:, :5], axis=0)).sum()
        print(f" ep{int(e.episode_index)}: {e.length / fps:5.1f}s | move range " +
              " ".join(f"{j}={r:.0f}" for j, r in zip(JOINTS, rng)) +
              f" | grip {g.min():.0f}..{g.max():.0f} | lead-foll med " +
              " ".join(f"{x:.1f}" for x in diff) + f" | last2s motion {tail:.0f}")
    for c, p in sheets.items():
        print(f" sheet {c}: {p}")


if __name__ == "__main__":
    main()
