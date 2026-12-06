"""사람 영상 세션 점검 (서버에서 실행).

    python scripts/check_session.py data/human_raw/session_YYYYmmdd_HHMMSS

확인하는 것
  1. 세션 설정: 해상도, 노출 고정 여부, depth preset
  2. 보정 사진(snapshots): ChArUco 검출 → 카메라 높이/거리, depth와 보드 거리 비교(정렬·스케일 확인).
     세션 폴더에 board_position.txt("앞cm 왼쪽cm", 예: "10.2 8.8")가 있으면 로봇 기준 카메라 위치도 계산
  3. 에피소드: 길이, fps, 끊긴 프레임, depth 유효 비율, 움직이는 부분(손·팔)의 depth 유효 비율, 너무 가까운 비율
  4. 미리보기 이미지: <세션>/check/contact_XX.png (에피소드마다 4장면, color + depth)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_board():
    spec = json.loads((ROOT / "calib" / "charuco_board.json").read_text())
    a = cv2.aruco
    board = a.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_mm"] / 1000,
                           spec["marker_mm"] / 1000, a.getPredefinedDictionary(getattr(a, spec["dictionary"])))
    return board, a.CharucoDetector(board)


def K_dist(intr):
    K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], dtype=np.float64)
    return K, np.asarray(intr.get("coeffs", [0] * 5), dtype=np.float64)


def depth_at(depth_m, u, v, r=2):
    h, w = depth_m.shape
    u, v = int(round(u)), int(round(v))
    patch = depth_m[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
    patch = patch[patch > 0]
    return float(np.median(patch)) if patch.size else np.nan


def check_snapshot(path: Path, sess: dict, board, detector, board_pos):
    z = np.load(path)
    color, depth = z["color"], z["depth"].astype(np.float32) * sess["depth_scale"]
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    cc, ci, mc, mi = detector.detectBoard(gray)
    valid = float((depth > 0).mean())
    out = {"file": path.name, "depth_valid": valid}
    if ci is None or len(ci) < 6:
        out["board"] = f"보드 없음 (모서리 {0 if ci is None else len(ci)}개)"
        return out
    K, dist = K_dist(sess["intrinsics_color"])
    obj = board.getChessboardCorners()[ci.flatten()]
    ok, rvec, tvec = cv2.solvePnP(obj, cc, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    reproj = float(np.sqrt(((proj.reshape(-1, 2) - cc.reshape(-1, 2)) ** 2).sum(1)).mean())
    R, _ = cv2.Rodrigues(rvec)
    cam_in_board = (-R.T @ tvec).ravel()            # 보드 좌표계 (X 보드 X, Y 보드 Y, Z 보드 안쪽)
    pts_cam = (R @ obj.T + tvec).T                  # 카메라 좌표계의 모서리 위치
    d_meas = np.array([depth_at(depth, u, v) for u, v in cc.reshape(-1, 2)])
    err = d_meas - pts_cam[:, 2]
    good = np.isfinite(err)
    out.update(
        board=f"모서리 {len(ci)}/24, 재투영 오차 {reproj:.2f}px",
        camera_height_cm=round(-cam_in_board[2] * 100, 1),
        camera_dist_to_origin_cm=round(float(np.linalg.norm(cam_in_board)) * 100, 1),
        depth_vs_board_mm=(f"중앙값 {np.median(err[good]) * 1000:+.1f}mm, "
                           f"절댓값 중앙값 {np.median(np.abs(err[good])) * 1000:.1f}mm "
                           f"({good.sum()}/{len(err)}점에 depth 있음)") if good.any() else "보드 위 depth 없음",
    )
    if board_pos is not None:
        ox, oy = board_pos  # cm, 로봇 기준 (앞, 왼쪽)
        # 보드 X = 로봇 +x, 보드 Y = 로봇 -y, 보드 Z(안쪽) = 로봇 -z
        cx = ox + cam_in_board[0] * 100
        cy = oy - cam_in_board[1] * 100
        cz = -cam_in_board[2] * 100
        out["camera_in_robot_cm"] = f"x {cx:.1f}, y {cy:+.1f}, z {cz:.1f}  (계획: x 10, y +6, z 52)"
    return out


def read_video(path: Path):
    import av

    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def depth_vis(depth_m):
    v = np.clip((depth_m - 0.15) / (1.0 - 0.15), 0, 1)
    img = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1].copy()
    img[depth_m == 0] = 0
    return img


def height_map(depth_m, intr, rng=np.random.default_rng(0)):
    """depth → 탁자 평면(RANSAC) 위 높이(m). 카메라 쪽이 +."""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth_m
    X = np.stack([(u - intr["ppx"]) * z / intr["fx"], (v - intr["ppy"]) * z / intr["fy"], z], -1)
    pts = X[z > 0]
    sample = pts[rng.choice(len(pts), min(20000, len(pts)), replace=False)]
    best, best_n = None, 0
    for _ in range(200):
        p3 = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] > 0:
            n = -n  # 법선이 카메라 쪽을 향하게
        d = -n @ p3[0]
        cnt = (np.abs(sample @ n + d) < 0.008).sum()
        if cnt > best_n:
            best, best_n = (n, d), cnt
    n, d = best
    hm = X @ n + d
    hm[z == 0] = np.nan
    return hm


def find_bottles(hm, min_h=0.035, max_h=0.15):
    """탁자 위 병 모양 덩어리(중심 u, v)를 화면 왼쪽부터 정렬해 돌려준다."""
    m = ((hm > min_h) & (hm < max_h)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    H, W = hm.shape
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (250 <= area <= 5000) or not (0.4 <= w / max(h, 1) <= 2.5):
            continue
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:  # 화면 가장자리에 닿는 것(팔, 로봇)은 제외
            continue
        top = float(np.nanmedian(hm[lab == i]))
        if not (0.04 <= top <= 0.10):  # 병 높이(약 6~7cm)만. 로봇 그리퍼(12cm 이상)는 제외
            continue
        out.append((float(cent[i][0]), float(cent[i][1]), int(area)))
    return sorted(out)


def which_moved(depth0, depth1, intr):
    """첫 프레임의 병 3개 중 마지막 프레임에서 사라진 병(left/middle/right)."""
    h0 = height_map(depth0, intr)
    bottles = find_bottles(h0)
    if len(bottles) > 3:  # 크기가 가장 비슷한 3개 (병은 모두 같은 크기)
        from itertools import combinations
        bottles = sorted(min(combinations(bottles, 3),
                             key=lambda t: max(b[2] for b in t) / min(b[2] for b in t)))
    if len(bottles) != 3:
        return None, f"병 {len(bottles)}개 검출"
    h1 = height_map(depth1, intr)
    gone = []
    for (u, v, _) in bottles:
        u, v = int(u), int(v)
        patch = h1[max(v - 6, 0):v + 7, max(u - 6, 0):u + 7]
        med = np.nanmedian(patch) if np.isfinite(patch).any() else np.nan
        gone.append(not (med > 0.03))
    if sum(gone) != 1:
        return None, f"사라진 병 {sum(gone)}개"
    return ["left", "middle", "right"][gone.index(True)], ""


def check_episode(ep: Path, scale: float, intr: dict | None = None):
    meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
    z = np.load(ep / "depth.npz")
    depth = z["depth"].astype(np.float32) * scale
    ts = z["timestamps_ms"]
    frames = read_video(ep / "color.mp4")
    n = min(len(frames), len(depth))
    fps = (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000) if len(ts) > 1 else float("nan")
    valid = (depth > 0).mean(axis=(1, 2))
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY).astype(np.int16)
    mv_valid, mv_close = [], []
    kernel = np.ones((5, 5), np.uint8)
    for i in range(0, n, 3):
        g = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.int16)
        m = (np.abs(g - g0) > 30).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel).astype(bool)
        if m.mean() < 0.005:
            continue
        d = depth[i][m]
        mv_valid.append((d > 0).mean())
        mv_close.append(((d > 0) & (d < 0.30)).mean())
    moved, why = (None, "intrinsics 없음")
    if intr is not None:
        try:
            moved, why = which_moved(depth[0], depth[n - 1], intr)
        except Exception as e:
            moved, why = None, f"오류 {e}"
    verdict = "OK" if moved == meta["target"] else ("WRONG" if moved else f"? {why}")
    row = dict(
        ep=ep.name.replace("episode_", ""), target=meta["target"], moved=moved or "-", bottle=verdict, frames=n,
        sec=round(meta.get("duration_s", n / 30), 1), fps=round(fps, 1), dropped=meta.get("dropped_frames", 0),
        depth_valid=f"{np.median(valid) * 100:.0f}%",
        moving_depth_valid=f"{np.median(mv_valid) * 100:.0f}%" if mv_valid else "-",
        moving_too_close=f"{np.median(mv_close) * 100:.0f}%" if mv_close else "-",
        codec=meta.get("video_codec", "?"),
    )
    idx = np.linspace(0, n - 1, 4).astype(int)
    tiles = [np.concatenate([cv2.resize(frames[i], (200, 150)), cv2.resize(depth_vis(depth[i]), (200, 150))], 0)
             for i in idx]
    strip = np.concatenate(tiles, 1)
    cv2.putText(strip, f"{row['ep']} {meta['target']}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    return row, strip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    args = p.parse_args()
    s = args.session
    sess = json.loads((s / "session.json").read_text(encoding="utf-8"))
    print(f"== 세션 {s.name}")
    print(f"카메라 {sess['camera']}")
    print(f"설정 요청 {sess['requested']}")
    print(f"실제 설정 {sess['actual_settings']}")
    a = sess["actual_settings"]
    if a.get("color_auto_exposure", 0) or a.get("color_auto_white_balance", 0):
        print("  !! 자동 노출/화이트밸런스가 켜져 있음. 본 촬영에서는 값을 고정하세요.")

    board_pos = None
    bp = s / "board_position.txt"
    if bp.exists():
        nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", bp.read_text(encoding="utf-8", errors="ignore"))]
        if len(nums) >= 2:
            board_pos = (nums[0], nums[1])
    print(f"\n== 보정 사진 (board_position.txt: {board_pos})")
    board, det = load_board()
    snaps = sorted((s / "snapshots").glob("snap_*.npz")) if (s / "snapshots").exists() else []
    if not snaps:
        print("  보정 사진 없음 (녹화 창에서 S 키)")
    for sp in snaps:
        for k, v in check_snapshot(sp, sess, board, det, board_pos).items():
            print(f"  {k}: {v}")
        print()

    print("== 에피소드")
    eps = sorted(e for e in s.glob("episode_*") if (e / "meta.json").exists())
    rows, strips = [], []
    for ep in eps:
        try:
            r, st = check_episode(ep, sess["depth_scale"], sess["intrinsics_color"])
        except Exception as e:  # 손상된 에피소드
            print(f"  {ep.name}: 읽기 실패 {e}")
            continue
        rows.append(r)
        strips.append(st)
    if rows:
        keys = list(rows[0].keys())
        print("  " + " | ".join(keys))
        for r in rows:
            print("  " + " | ".join(str(r[k]) for k in keys))
        cnt = {t: sum(r["target"] == t for r in rows) for t in ("left", "middle", "right")}
        print(f"  위치별 개수 {cnt}, 총 {len(rows)}개")
        wrong = [r["ep"] for r in rows if r["bottle"] == "WRONG"]
        unsure = [r["ep"] for r in rows if r["bottle"].startswith("?")]
        print(f"  목표와 다른 병: {len(wrong)}개 {wrong}")
        print(f"  자동 판정 못 함(눈으로 확인): {len(unsure)}개 {unsure}")
        out = s / "check"
        out.mkdir(exist_ok=True)
        for k in range(0, len(strips), 8):
            cv2.imwrite(str(out / f"contact_{k // 8:02d}.png"),
                        np.concatenate(strips[k:k + 8], 0)[..., ::-1])
        print(f"  미리보기: {out}/contact_*.png")
    print("\n기준: fps 29~30, dropped 0, moving_depth_valid 70% 이상, moving_too_close 5% 미만, "
          "보드 depth 오차 절댓값 5mm 이하")


if __name__ == "__main__":
    main()
