"""사람 시연 영상 → 로봇 동작 추출 과정을 사이트에서 보여 주기 위한 데이터 만들기.

scripts/build_human_dataset.py와 같은 계산을 에피소드마다 다시 하면서, 중간 결과를 프레임 단위로 저장한다.
  1. 손 관절 21개 (MediaPipe, hand3d.npz의 kp2d)
  2. 쥐는 점 = 엄지 끝·검지 끝의 중간, depth로 3D (카메라 좌표)
  3. ChArUco 보드로 카메라 → 로봇 좌표, 튀는 값 제거 + 보간 + 평활화
  4. 잡는 순간 / 놓는 순간 찾기 → 그리퍼 열고 닫기 일정
  5. IK로 SO-101 관절 각도
그리고 그 관절 각도로 시뮬레이션 로봇을 움직인 영상(전체 뷰 640x480)을 만든다.

  source env.sh
  python demo/extract_human.py            # web/media/human/real_*.json, real_*_robot.mp4
"""

import json
import sys
from pathlib import Path

import av
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).parent / "web"
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "scripts"))
from bottle_env import BOTTLE_HALF_H, BottleEnv  # noqa: E402
from build_human_dataset import REAL, board_pose, fill_smooth, gripper_schedule  # noqa: E402
from human_demo import site_target  # noqa: E402

SESSION = ROOT / "session_20261124_192319"
BOARD_CM = (11, 4)  # build_human_dataset.py --board 11 4 (11/24 세션에 맞춘 값)
KP = ["wrist", "thumb_tip", "index_tip", "index_mcp"]  # hand3d.npz kp3d 순서


def calib():
    s = json.loads((SESSION / "session.json").read_text())
    i = s["intrinsics_color"]
    K = np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1]])
    R, t = board_pose(SESSION, K)
    ox, oy = np.array(BOARD_CM) / 100

    def cam_to_robot(p):
        b = (R.T @ (p - t).T).T
        return np.stack([ox + b[:, 0], oy - b[:, 1], -b[:, 2]], 1)

    return cam_to_robot


def real_reference():
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted((REAL / "data").glob("*/*.parquet"))])
    rest = np.median(np.stack(df[df.frame_index == 0]["observation.state"].values), 0)
    roll = float(np.median(np.stack(df["observation.state"].values)[:, 4]))
    return rest, roll


def extract(ep: Path, env, cam_to_robot, rest, roll):
    """build_human_dataset.main()의 에피소드 처리와 같은 계산 (중간값을 남기는 것만 다름)."""
    h = np.load(ep / "hand3d.npz")
    kp2d, kp = h["kp2d"], h["kp3d"]
    T = len(kp)
    raw = cam_to_robot((kp[:, 1] + kp[:, 2]) / 2)
    bad = np.linalg.norm(kp[:, 1] - kp[:, 2], axis=1) > 0.15
    step = np.r_[0, np.linalg.norm(np.diff(raw, axis=0), axis=1)]
    bad |= step > 0.05
    missing = np.isnan(raw).any(1)
    grasp = raw.copy()
    grasp[bad] = np.nan
    grasp = fill_smooth(grasp)
    idr = int(np.argmax(grasp[:, 1]))
    moved = np.linalg.norm(grasp - grasp[:10].mean(0), axis=1) > 0.08
    s0 = int(np.argmax(moved[:idr])) if moved[:idr].any() else 20
    win = np.arange(s0 + 5, idr - 20)
    win = win[grasp[win, 1] < grasp[idr, 1] - 0.05]
    sp = np.r_[0, np.linalg.norm(np.diff(fill_smooth(grasp, 9), axis=0), axis=1)] * 100
    sp = np.convolve(sp, np.ones(9) / 9, "same")
    ig = int(win[np.argmin(sp[win] + 0.1 * grasp[win, 2] * 100)])
    r = np.linalg.norm(grasp[:, :2], axis=1, keepdims=True)
    clamped = (r[:, 0] > 0.30) | (grasp[:, 2] < 0.03)
    grasp[:, :2] *= np.minimum(1, 0.30 / r)
    grasp[:, 2] = np.maximum(grasp[:, 2], 0.03)

    q_rest = np.radians(rest)
    q_rest[4], q_rest[5] = 0.0, 0.0
    tilts = np.radians(np.arange(0, 85, 5))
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
    return dict(kp2d=kp2d, depth_z=kp[:, 1:3, 2].mean(1), missing=missing, bad=bad & ~missing,
                grasp=grasp, clamped=clamped, s0=s0, ig=ig, idr=idr, traj=traj, ik_fail=fails)


def render_robot(env, d, out: Path):
    """관절 궤적을 시뮬레이션 로봇에 그대로 넣어 재생한다 (팔은 기구학으로 고정, 병은 놓은 뒤 물리로 떨어짐).
    사람 장면의 병 배치는 모르므로, 잡는 순간 쥐는 점 아래에 병 하나만 둔다."""
    m, dd = env.model, env.data
    view = mujoco.Renderer(m, 480, 640)
    mujoco.mj_resetData(m, dd)
    adr = {c: m.joint(f"bottle_{c}").qposadr[0] for c in ("red", "green", "blue")}
    for k, c in enumerate(("green", "blue")):  # 쓰지 않는 병은 화면 밖으로
        dd.qpos[adr[c]: adr[c] + 7] = [3 + k, 3, BOTTLE_HALF_H, 1, 0, 0, 0]
    b = adr["red"]
    traj, ig, idr = d["traj"], d["ig"], d["idr"]
    # 실제 장면의 트레이는 시뮬레이션과 자리가 다르다 -> 손을 놓은 자리 아래로 옮겨서 보여 준다
    tray = m.body("tray").id
    tray_pos0 = m.body_pos[tray].copy()
    m.body_pos[tray][:2] = d["grasp"][idr][:2]
    gp = d["grasp"][ig]
    bottle0 = np.array([gp[0], gp[1], BOTTLE_HALF_H + 0.001])
    offset = None
    released = False
    c = av.open(str(out), "w")
    st = c.add_stream("libx264", rate=30)
    st.width, st.height, st.pix_fmt = 640, 480, "yuv420p"
    st.options = {"crf": "23", "preset": "medium", "movflags": "+faststart"}
    for k in range(len(traj)):
        q = env.from_lerobot(traj[k])
        dd.qpos[env.qadr] = q
        if not released:
            dd.qvel[:] = 0
        dd.ctrl[:] = q
        mujoco.mj_forward(m, dd)
        site = dd.site_xpos[env.site].copy()
        if k < ig:
            dd.qpos[b: b + 7] = [*bottle0, 1, 0, 0, 0]
        elif k < idr + 3:
            if offset is None:
                offset = bottle0 - site
            dd.qpos[b: b + 7] = [*(site + offset), 1, 0, 0, 0]
        else:
            released = True
        if released:
            for _ in range(env.n_sub):
                dd.qpos[env.qadr] = q
                dd.qvel[env.dadr] = 0
                mujoco.mj_step(m, dd)
        mujoco.mj_forward(m, dd)
        view.update_scene(dd, camera="front")
        frame = view.render()
        for p in st.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    m.body_pos[tray] = tray_pos0


def main():
    import shutil
    manifest = json.loads((WEB / "media" / "manifest.json").read_text())
    env = BottleEnv()
    cam_to_robot = calib()
    rest, roll = real_reference()
    out_dir = WEB / "media" / "human"
    for f in out_dir.glob("real_*"):
        f.unlink()
    # 학습에 쓴 에피소드 위치별 2개 + 걸러진 에피소드 1개 (build_human_dataset.py와 같은 기준)
    picked, real = [], []
    for ep in sorted(SESSION.glob("episode_*")):
        meta = json.loads((ep / "meta.json").read_text())
        try:
            d = extract(ep, env, cam_to_robot, rest, roll)
        except Exception as e:  # noqa: BLE001  (손을 못 찾는 등: 학습에서도 빠진 경우)
            print(ep.name, "skip:", e)
            continue
        ig, idr, f = d["ig"], d["idr"], d["ik_fail"]
        near = f[max(ig - 10, 0): ig + 10].mean() + f[max(idr - 10, 0): idr + 10].mean()
        used = bool(near <= 0.2)
        kept = sum(r[2] for r in picked if r[1]["target"] == meta["target"])
        if (used and kept < 2) or (not used and not any(not r[2] for r in picked)):
            picked.append((ep, meta, used, d))
        if len(picked) == 7:
            break
    picked.sort(key=lambda r: (not r[2], ["left", "middle", "right"].index(r[1]["target"])))
    for ep, meta, used, d in picked:
        n = sum(1 for r in real if r["slot"] == meta["target"])
        name = f"real_{meta['target']}_{n}"
        shutil.copy(ep / "color.mp4", out_dir / f"{name}.mp4")
        render_robot(env, d, out_dir / f"{name}_robot.mp4")
        T = len(d["traj"])
        r1 = lambda a, n=1: [None if np.isnan(x) else round(float(x), n) for x in a]  # noqa: E731
        frames = []
        for k in range(T):
            kp = d["kp2d"][k]
            frames.append({
                "kp": None if np.isnan(kp).any() else np.round(kp).astype(int).tolist(),
                "z": None if np.isnan(d["depth_z"][k]) else round(float(d["depth_z"][k]), 3),
                "flag": "missing" if d["missing"][k] else "glitch" if d["bad"][k] else None,
                "p": r1(d["grasp"][k] * 100),  # 로봇 좌표 쥐는 점 (cm, 보정 후)
                "q": r1(d["traj"][k]),          # 관절 6개 (deg, gripper %)
                "ik": not bool(d["ik_fail"][k]),
                "clamp": bool(d["clamped"][k]),
            })
        info = {"fps": 30, "T": T, "s0": d["s0"], "ig": d["ig"], "idr": d["idr"], "used": used,
                "hand_found": round(float(1 - d["missing"].mean()), 3),
                "glitch": int(d["bad"].sum()), "ik_fail": int(d["ik_fail"].sum()),
                "board_cm": BOARD_CM, "frames": frames}
        (out_dir / f"{name}.json").write_text(json.dumps(info, separators=(",", ":")))
        real.append({"file": f"media/human/{name}.mp4", "slot": meta["target"], "instruction": meta["instruction"],
                     "duration": round(meta["duration_s"], 1), "source": f"{SESSION.name}/{ep.name}",
                     "used": used, "extract": f"media/human/{name}.json", "robot": f"media/human/{name}_robot.mp4"})
        print(f"{name} ({ep.name}): T={T} grasp t{d['ig']} drop t{d['idr']} glitch {info['glitch']} "
              f"IK fail {info['ik_fail']} {'used' if used else 'EXCLUDED'}", flush=True)
    manifest["human"]["real"] = real
    (WEB / "media" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
