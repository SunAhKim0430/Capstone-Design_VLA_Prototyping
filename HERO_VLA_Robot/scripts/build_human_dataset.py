"""Real human hand video -> SO-101 joint trajectories -> LeRobot dataset (run on the server).

    python scripts/human_hand_track.py session_20261124_192319          # first: hand3d.npz per episode
    python scripts/build_human_dataset.py session_20261124_192319 human_1124_v1 --board -5 12

Steps per episode
  1. grasp point = midpoint of thumb tip and index tip (camera frame, from hand3d.npz)
  2. camera -> board (ChArUco snapshot) -> robot base frame.
     --board "forward left" (cm) is where the board origin is in the robot frame.
     Board X = robot +x (forward), board Y = robot -y, board Z (into table) = robot -z
     (same convention as check_session.py).
  3. gap fill + 5-frame smoothing, then IK on the sim SO-101 model (so101_new_calib = LeRobot
     calibration, checked: real robot states put the gripper on the table/bottles/tray in this model).
  4. wrist_roll is fixed to the real robot's constant value (it never turns in this task);
     gripper follows the robot's open/hold/release values around the detected grasp and drop frames.
  5. front = human video, wrist = black, task = "[human] " + instruction, action[t] = state[t+1].

Board offset used for 11/24: --board 11 4 (fit from robot base in the snapshot + matching human and
robot grasp/tray positions).

Episodes whose grasp or drop cannot be found, or whose IK fails near the grasp, are skipped.
"""
from __future__ import annotations

import argparse
import faulthandler
import signal
import json
import shutil
import sys
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from bottle_env import BottleEnv  # noqa: E402
from human_demo import site_target  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

# real robot reference dataset (rest pose, wrist_roll, features) and its gripper values
# (LeRobot %): idle closed / open / holding a bottle. Pick with --real.
GRIP = {"real_viewB_v1": (1.4, 35.0, 19.0),   # 11/27 calibration
        "shoot2_r72": (81.6, 99.7, 88.9)}     # 12-03 reshoot calibration (medians over 71 eps)
REAL = ROOT / "data" / "local" / "shoot2_r72"
G_IDLE, G_OPEN, G_HOLD = GRIP[REAL.name]


def board_pose(session: Path, K):
    a = cv2.aruco
    spec = json.loads((ROOT / "calib" / "charuco_board.json").read_text())
    board = a.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_mm"] / 1000,
                           spec["marker_mm"] / 1000, a.getPredefinedDictionary(getattr(a, spec["dictionary"])))
    det = a.CharucoDetector(board)
    best = None
    for f in sorted((session / "snapshots").glob("*.npz")):
        img = np.load(f)["color"]
        cc, ci, _, _ = det.detectBoard(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        if ci is not None and len(ci) >= 8 and (best is None or len(ci) > best[0]):
            obj, im = board.matchImagePoints(cc, ci)
            ok, rv, tv = cv2.solvePnP(obj, im, K, np.zeros(5))
            best = (len(ci), cv2.Rodrigues(rv)[0], tv.ravel(), f.name)
    if best is None:
        sys.exit("no ChArUco snapshot found")
    print(f"board from {best[3]} ({best[0]} corners)")
    return best[1], best[2]


def fill_smooth(x, k=5):
    idx = np.arange(len(x))
    ok = ~np.isnan(x).any(1)
    x = np.stack([np.interp(idx, idx[ok], x[ok, j]) for j in range(x.shape[1])], 1)
    w = np.ones(k) / k
    return np.stack([np.convolve(np.pad(x[:, j], k // 2, mode="edge"), w, "valid") for j in range(x.shape[1])], 1)


def gripper_schedule(T, ig, idr):
    t = np.arange(T, dtype=float)
    g = np.full(T, G_IDLE)
    g = np.where(t >= ig - 25, np.interp(t, [ig - 25, ig - 10], [G_IDLE, G_OPEN]), g)
    g = np.where(t >= ig, np.interp(t, [ig, ig + 6], [G_OPEN, G_HOLD]), g)
    g = np.where(t >= idr, np.interp(t, [idr, idr + 6], [G_HOLD, G_OPEN]), g)
    g = np.where(t >= idr + 20, np.interp(t, [idr + 20, idr + 35], [G_OPEN, G_IDLE]), g)
    return g


def robot_keyframes(env, df, real):
    """median gripper-point position (FK, m) at grasp and at release, per target, from robot demos."""
    import mujoco
    import pandas as pd
    tasks = pd.read_parquet(real / "meta" / "tasks.parquet")
    name = {int(i): t for t, i in tasks["task_index"].items()}
    m, d = env.model, env._ik_data
    out = {}
    for _, e in df.groupby("episode_index"):
        st = np.stack(e["observation.state"].to_numpy())
        g = st[:, 5]
        o = np.where(g > g.min() + 0.85 * (g.max() - g.min()))[0]
        gap = np.where(np.diff(o) > 15)[0]
        if not len(gap):
            continue
        t = name[int(e.task_index.iloc[0])]
        tg = "left" if "leftmost" in t else "right" if "rightmost" in t else "middle"
        pts = []
        for k in (o[gap[0]] + 12, o[gap[0] + 1]):  # gripper closed on the bottle / opening over the box
            d.qpos[env.qadr] = np.r_[np.radians(st[k, :4]), 0, 0]
            mujoco.mj_kinematics(m, d)
            pts.append(d.site_xpos[env.site].copy())
        out.setdefault(tg, []).append(pts)
    return {k: np.median(np.array(v), 0) for k, v in out.items()}


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> dumps stacks to stderr
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("name")
    ap.add_argument("--board", type=float, nargs=2, required=True, metavar=("FORWARD_CM", "LEFT_CM"))
    ap.add_argument("--tag", default="[human] ")
    ap.add_argument("--real", default="shoot2_r72", choices=sorted(GRIP))
    ap.add_argument("--align-robot", action="store_true",
                    help="shift hand paths so grasp/release points match the robot demos' (per target)")
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="episode numbers to leave out")
    a = ap.parse_args()
    global REAL, G_IDLE, G_OPEN, G_HOLD
    REAL = ROOT / "data" / "local" / a.real
    G_IDLE, G_OPEN, G_HOLD = GRIP[a.real]

    s = json.loads((a.session / "session.json").read_text())
    i = s["intrinsics_color"]
    K = np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1]])
    R, t = board_pose(a.session, K)
    ox, oy = np.array(a.board) / 100

    def cam_to_robot(p):  # (T,3) camera -> robot base
        b = (R.T @ (p - t).T).T
        return np.stack([ox + b[:, 0], oy - b[:, 1], -b[:, 2]], 1)

    # real robot reference: rest pose and wrist_roll constant
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted((REAL / "data").glob("*/*.parquet"))])
    first = np.stack(df[df.frame_index == 0]["observation.state"].values)
    rest = np.median(first, 0)
    roll = float(np.median(np.stack(df["observation.state"].values)[:, 4]))
    print(f"real rest pose {np.round(rest, 1)}, wrist_roll fixed at {roll:.1f}")

    env = BottleEnv()
    # robot keyframes per target: gripper point (FK) where the real robot grasps and releases
    keys = robot_keyframes(env, df, REAL) if a.align_robot else None
    import mujoco
    env._ik_data.qpos[env.qadr] = np.r_[np.radians(rest[:4]), 0, 0]
    mujoco.mj_kinematics(env.model, env._ik_data)
    p_rest = env._ik_data.site_xpos[env.site].copy()
    if keys:
        for k, v in keys.items():
            print(f"robot {k}: grasp {np.round(v[0] * 100, 1)} cm, drop {np.round(v[1] * 100, 1)} cm")
    q_rest = np.radians(rest)
    q_rest[4], q_rest[5] = 0.0, 0.0
    tilts = np.radians(np.arange(0, 85, 5))

    out = ROOT / "data" / "local" / a.name
    shutil.rmtree(out, ignore_errors=True)
    info = json.loads((REAL / "meta" / "info.json").read_text())
    feats = {k: v for k, v in info["features"].items()
             if k in ("observation.state", "action", "observation.images.front", "observation.images.wrist")}
    for v in feats.values():
        v.pop("info", None)
        v["shape"] = tuple(v["shape"])
    ds = LeRobotDataset.create(repo_id=f"local/{a.name}", fps=30, features=feats, root=out,
                               robot_type=info["robot_type"], use_videos=True, image_writer_threads=0,
                               encoder_threads=4)
    black = np.zeros((480, 640, 3), np.uint8)
    report = []
    for ep in sorted(a.session.glob("episode_*")):
        if int(ep.name.split("_")[-1]) in a.skip:
            report.append((ep.name, "-", "skip: --skip")); continue
        meta = json.loads((ep / "meta.json").read_text())
        h = np.load(ep / "hand3d.npz")
        kp = h["kp3d"]
        # dropped camera frames (12-04 laptop: ~5%, single-frame gaps): put the hand track back on a
        # uniform 30 fps grid (missing frames = NaN, gap-filled below) and repeat the previous image
        fn = np.load(ep / "depth.npz")["frame_numbers"] if (ep / "depth.npz").exists() else np.arange(len(kp))
        pos = (fn - fn[0]).astype(int)
        full = np.full((pos[-1] + 1,) + kp.shape[1:], np.nan)
        full[pos] = kp
        kp = full
        src = np.searchsorted(pos, np.arange(len(kp)), side="right") - 1
        grasp = cam_to_robot((kp[:, 1] + kp[:, 2]) / 2)
        # tracking glitches: fingers > 15 cm apart or a jump > 5 cm in one frame -> treat as missing
        bad = np.linalg.norm(kp[:, 1] - kp[:, 2], axis=1) > 0.15
        step = np.r_[0, np.linalg.norm(np.diff(grasp, axis=0), axis=1)]
        bad |= step > 0.05
        grasp[bad] = np.nan
        # hand out of view at the start/end (it rests outside the image): cut those frames off,
        # then require 80% tracked frames in between (camera-dropped frames don't count as missing)
        ok = ~np.isnan(grasp).any(1)
        if ok.sum() < 60:
            report.append((ep.name, meta["target"], "skip: hand missing")); continue
        i0, i1 = np.where(ok)[0][[0, -1]]
        seen = np.zeros(len(ok), bool); seen[pos] = True
        if ok[i0:i1 + 1][seen[i0:i1 + 1]].mean() < 0.8:
            report.append((ep.name, meta["target"], "skip: hand missing")); continue
        grasp, src = grasp[i0:i1 + 1], src[i0:i1 + 1]
        grasp = fill_smooth(grasp)
        T = len(grasp)
        z = grasp[:, 2]
        # drop = hand furthest toward the tray (robot +y); grasp = lowest hand point between
        # leaving the start (the hand rests on the table at first) and the drop
        idr = int(np.argmax(grasp[:, 1]))
        if idr < 30 or grasp[idr, 1] < 0.08:
            report.append((ep.name, meta["target"], "skip: no drop over tray")); continue
        # skip the start rest: begin once the hand has moved 8 cm away from where it started.
        # grasp = where the hand dwells (slowest, low) before the drop; lowest point alone fails
        # because people grip some bottles from above.
        moved = np.linalg.norm(grasp - grasp[:10].mean(0), axis=1) > 0.08
        s0 = int(np.argmax(moved[:idr])) if moved[:idr].any() else 20
        win = np.arange(s0 + 5, idr - 20)
        win = win[grasp[win, 1] < grasp[idr, 1] - 0.05]
        if len(win) < 3:
            report.append((ep.name, meta["target"], "skip: no grasp before drop")); continue
        sp = np.r_[0, np.linalg.norm(np.diff(fill_smooth(grasp, 9), axis=0), axis=1)] * 100
        sp = np.convolve(sp, np.ones(9) / 9, "same")
        ig = int(win[np.argmin(sp[win] + 0.1 * grasp[win, 2] * 100)])
        zmin = 0.03
        if keys:
            # --align-robot: people pinch the bottle top from the side, the robot grips low from
            # straight above. Shift the hand path so its grasp / release points land on the robot's
            # (offset fades linearly from the grasp to the release frame).
            kg, kd = keys[meta["target"]]
            w = np.clip((np.arange(T) - ig) / max(idr - ig, 1), 0, 1)[:, None]
            grasp = grasp + (1 - w) * (kg - grasp[ig]) + w * (kd - grasp[idr])
            zmin = min(kg[2], kd[2]) - 0.005
            # robot demos start and end folded at the rest pose: ease the first / last second of
            # the path from / to the rest pose's gripper point
            e = np.clip(np.arange(T) / 30, 0, 1)[:, None] * np.clip((T - 1 - np.arange(T)) / 30, 0, 1)[:, None]
            grasp = e * grasp + (1 - e) * p_rest
        # hand outside the arm's reach (start/end rest): pull the target in to 30 cm, above the table
        r = np.linalg.norm(grasp[:, :2], axis=1, keepdims=True)
        grasp[:, :2] *= np.minimum(1, 0.30 / r)
        grasp[:, 2] = np.maximum(grasp[:, 2], zmin)

        q, last, fails = q_rest.copy(), 0, np.zeros(T, bool)
        traj = []
        for k in range(T):
            order = np.argsort(np.abs(np.arange(len(tilts)) - last), kind="stable")
            for j in order:
                qn, ok = env._ik_pitch(site_target(grasp[k]), tilts[j], q, iters=60)
                if ok:
                    q, last = qn, j
                    break
            else:
                fails[k] = True
            traj.append(q.copy())
        traj = np.degrees(np.array(traj))
        traj[:, 4] = roll
        traj[:, 5] = gripper_schedule(T, ig, idr)
        near = fails[max(ig - 10, 0): ig + 10].mean() + fails[max(idr - 10, 0): idr + 10].mean()
        row = (ep.name, meta["target"], f"grasp t{ig} at {np.round(grasp[ig] * 100, 1)}cm, drop t{idr} "
               f"at {np.round(grasp[idr] * 100, 1)}cm, IK fail {fails.mean():.0%}")
        if near > 0.2:
            report.append(row[:2] + ("skip: IK fails near grasp/drop; " + row[2],)); print(*report[-1], flush=True); continue
        frames = [f.to_ndarray(format="rgb24") for f in av.open(str(ep / "color.mp4")).decode(video=0)]
        frames = [frames[min(i, len(frames) - 1)] for i in src[:T]]
        for k in range(len(frames)):
            ds.add_frame({"observation.state": traj[k].astype(np.float32),
                          "action": traj[min(k + 1, len(frames) - 1)].astype(np.float32),
                          "observation.images.front": frames[k],
                          "observation.images.wrist": black,
                          "task": a.tag + meta["instruction"]})
        ds.save_episode(parallel_encoding=False)  # forked encoder workers deadlock in this threaded process
        report.append(row)
        print(*row, flush=True)
    ds.finalize()
    for r in report:
        print(*r)
    kept = [r for r in report if not r[2].startswith("skip")]
    print(f"\n{out}: {len(kept)}/{len(report)} episodes; per target "
          f"{ {tg: sum(r[1] == tg for r in kept) for tg in ('left', 'middle', 'right')} }")


if __name__ == "__main__":
    main()
