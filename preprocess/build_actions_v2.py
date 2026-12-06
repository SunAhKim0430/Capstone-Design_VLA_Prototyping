r"""
HOT3D 원본 JSON -> 5Hz 6D action CSV (v2)

수정 사항 (기존 calculate_rotation_delta.py 대비)
  1) 기준 카메라 = 클립 "첫 프레임"의 214-1 카메라로 고정 (기존: 매 프레임 현재 카메라 -> 머리 움직임 섞임)
  2) 회전 delta = R_cur * R_prev^-1  (카메라 고정축 기준. 기존: R_prev^-1 * R_cur, 로컬축 기준)
  3) 순서: 30Hz 전체 포즈(카메라0 좌표계) -> smoothing -> 5Hz 샘플링 -> delta
     (기존: 5Hz 샘플링 -> delta, smoothing 없음)
  4) 위치/회전 모두 이 스크립트 하나에서 같은 방식으로 계산 (extract_sample.py 불필요)

출력 형식은 기존 sample_5hz_actions_6d.csv 와 동일:
  frame,type,id,dx,dy,dz,droll,dpitch,dyaw
  행 f = (이전 샘플 -> f) 변화량, 첫 샘플 행은 0.   -> make_lapa_json.py 가 그대로 읽음

사용
  python C:\HOT3D\build_actions_v2.py --frames-dir C:\HOT3D\extracted ^
         --out C:\HOT3D\output\sample_5hz_actions_6d_v2.csv --sigma 2.0
  --sigma 0 이면 smoothing 없음 (비교용)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

CAM = "214-1"


def load(frames_dir, f, suffix):
    with open(frames_dir / f"{f:06d}.{suffix}.json", encoding="utf-8") as fh:
        return json.load(fh)


def T_parts(d):
    """{quaternion_wxyz, translation_xyz} -> (Rotation, t)"""
    w, x, y, z = d["quaternion_wxyz"]
    return R.from_quat([x, y, z, w]), np.array(d["translation_xyz"], float)


def list_frames(frames_dir):
    return sorted(int(p.name.split(".")[0]) for p in frames_dir.glob("*.info.json"))


def collect_world_poses(frames_dir, frames):
    """poses[(type,id)][frame] = (R_world_from_entity, t_world), cams[frame] = (R,t), ts[frame] = ns"""
    poses, cams, ts = {}, {}, {}
    for f in frames:
        cams[f] = T_parts(load(frames_dir, f, "cameras")[CAM]["T_world_from_camera"])
        ts[f] = int(load(frames_dir, f, "info")["image_timestamps_ns"][CAM])

        hands = load(frames_dir, f, "hands")
        for name in ("left", "right"):
            if name in hands and hands[name]:
                poses.setdefault(("hand", name), {})[f] = T_parts(
                    hands[name]["umetrack_pose"]["T_world_from_wrist"])

        objs = load(frames_dir, f, "objects")
        for oid, lst in objs.items():
            if lst:
                poses.setdefault(("object", str(oid)), {})[f] = T_parts(lst[0]["T_world_from_object"])
    return poses, cams, ts


def to_cam0(R_w_e, t_w_e, R_w_c0, t_w_c0):
    """world -> 첫 프레임 카메라 좌표계. p_c0 = R_c0^T (p_w - t_c0),  R_c0_e = R_c0^-1 R_w_e"""
    return R_w_c0.inv() * R_w_e, R_w_c0.inv().apply(t_w_e - t_w_c0)


def smooth_traj(quats_xyzw, pos, sigma):
    if sigma <= 0:
        return quats_xyzw, pos
    q = quats_xyzw.copy()
    for i in range(1, len(q)):  # 부호 연속성 (q 와 -q 는 같은 회전)
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    p = gaussian_filter1d(pos, sigma, axis=0, mode="nearest")
    return q, p


def pick_5hz(frames, ts, hz=5.0):
    step = int(round(1e9 / hz))
    t0 = ts[frames[0]]
    arr = np.array([ts[f] for f in frames])
    picked, k = [], 0
    while t0 + k * step <= arr[-1]:
        idx = int(np.argmin(np.abs(arr - (t0 + k * step))))
        if frames[idx] not in picked:
            picked.append(frames[idx])
        k += 1
    return picked


def compute_rows(frames_dir, sigma=2.0, verbose=True):
    """클립 폴더 -> (rows, sampled_frames, names).  rows 형식은 CSV 와 동일."""
    frames_dir = Path(frames_dir)
    frames = list_frames(frames_dir)
    if not frames:
        raise FileNotFoundError(f"*.info.json 이 없습니다: {frames_dir}")
    poses, cams, ts = collect_world_poses(frames_dir, frames)
    R_c0, t_c0 = cams[frames[0]]
    sampled = pick_5hz(frames, ts)
    if verbose:
        print(f"프레임 {len(frames)}개, 5Hz 샘플 {len(sampled)}개: {sampled}")

    rows = []
    for (etype, eid), per_frame in sorted(poses.items()):
        missing = [f for f in frames if f not in per_frame]
        if missing:
            if verbose:
                print(f"[경고] {etype}:{eid} 가 {len(missing)}개 프레임에서 누락 -> 제외")
            continue

        q = np.zeros((len(frames), 4))
        p = np.zeros((len(frames), 3))
        for i, f in enumerate(frames):
            Rw, tw = per_frame[f]
            Rc, pc = to_cam0(Rw, tw, R_c0, t_c0)
            q[i], p[i] = Rc.as_quat(), pc
        q, p = smooth_traj(q, p, sigma)

        idx = {f: i for i, f in enumerate(frames)}
        prev = None
        for f in sampled:
            i = idx[f]
            Rcur, pcur = R.from_quat(q[i]), p[i]
            if prev is None:
                d = [0.0] * 6
            else:
                Rprev, pprev = prev
                dpos = pcur - pprev
                droll, dpitch, dyaw = (Rcur * Rprev.inv()).as_euler("xyz")
                d = [*dpos, droll, dpitch, dyaw]
            rows.append({"frame": f, "type": etype, "id": eid,
                         **dict(zip(["dx", "dy", "dz", "droll", "dpitch", "dyaw"], map(float, d)))})
            prev = (Rcur, pcur)
    return rows, sampled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, default=2.0, help="gaussian smoothing sigma (30Hz 프레임 단위)")
    args = ap.parse_args()

    rows, sampled = compute_rows(args.frames_dir, args.sigma)

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "type", "id", "dx", "dy", "dz", "droll", "dpitch", "dyaw"])
        w.writeheader()
        w.writerows(rows)

    print(f"저장: {args.out}  ({len(rows)} rows)")
    print("\n엔티티별 |delta| 최대값 (첫 행 제외):")
    for (etype, eid) in sorted({(r['type'], r['id']) for r in rows}):
        rs = [r for r in rows if r["type"] == etype and r["id"] == eid and r["frame"] != sampled[0]]
        mp = max(max(abs(r["dx"]), abs(r["dy"]), abs(r["dz"])) for r in rs)
        mr = max(max(abs(r["droll"]), abs(r["dpitch"]), abs(r["dyaw"])) for r in rs)
        print(f"  {etype:6s} {eid:>6s}  pos {mp:.4f}  rot {mr:.4f}")


if __name__ == "__main__":
    main()