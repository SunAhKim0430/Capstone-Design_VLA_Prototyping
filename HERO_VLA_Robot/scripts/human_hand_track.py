"""Real human video -> 3D hand keypoints in the D435i camera frame (run on the server).

    python scripts/human_hand_track.py session_20261124_192319 [--preview N]

For each episode: MediaPipe HandLandmarker on color.mp4, then lift wrist / thumb tip /
index tip / index MCP to 3D with the aligned depth (median of a 5x5 patch, metres).
Writes <episode>/hand3d.npz: kp2d (T,21,2) px, kp3d (T,4,3) m (NaN when missing), valid (T,).
"""
import argparse, json
from pathlib import Path
import av, cv2, numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "hand_landmarker.task"
KP = [0, 4, 8, 5]  # wrist, thumb tip, index tip, index MCP


def lift(depth, u, v, K, r=2):
    h, w = depth.shape
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return np.full(3, np.nan)
    patch = depth[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].astype(float)
    patch = patch[patch > 0]
    if patch.size == 0:
        return np.full(3, np.nan)
    z = np.median(patch) * K["scale"]
    return np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--redo", action="store_true", help="re-track episodes that already have hand3d.npz")
    ap.add_argument("--preview", type=int, default=0, help="write preview mp4 for first N episodes")
    a = ap.parse_args()
    s = json.loads((a.session / "session.json").read_text())
    i = s["intrinsics_color"]
    K = dict(fx=i["fx"], fy=i["fy"], cx=i["ppx"], cy=i["ppy"], scale=s["depth_scale"])
    V = mp.tasks.vision
    opts = V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                                   running_mode=V.RunningMode.VIDEO, num_hands=1,
                                   min_hand_detection_confidence=0.3, min_tracking_confidence=0.3)
    for n, ep in enumerate(sorted(a.session.glob("episode_*"))):
        if (ep / "hand3d.npz").exists() and not a.redo:
            continue
        depth = np.load(ep / "depth.npz")["depth"]
        frames = [f.to_ndarray(format="rgb24") for f in av.open(str(ep / "color.mp4")).decode(video=0)]
        T = min(len(frames), len(depth))
        kp2d = np.full((T, 21, 2), np.nan); kp3d = np.full((T, len(KP), 3), np.nan)
        with V.HandLandmarker.create_from_options(opts) as det:
            for t in range(T):
                r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[t]), int(t * 1000 / 30))
                if not r.hand_landmarks:
                    continue
                lm = np.array([[p.x * 640, p.y * 480] for p in r.hand_landmarks[0]])
                kp2d[t] = lm
                kp3d[t] = [lift(depth[t], *lm[k], K) for k in KP]
        valid = ~np.isnan(kp3d).any(axis=(1, 2))
        np.savez(ep / "hand3d.npz", kp2d=kp2d, kp3d=kp3d, valid=valid)
        print(f"{ep.name}: {T} frames, hand 3D {valid.mean():.0%}")
        if n < a.preview:
            out = av.open(str(ep / "hand_preview.mp4"), "w"); st = out.add_stream("libx264", rate=30)
            st.width, st.height, st.pix_fmt = 640, 480, "yuv420p"
            for t in range(T):
                im = frames[t].copy()
                if not np.isnan(kp2d[t]).any():
                    for k, c in zip(KP, [(255, 255, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]):
                        cv2.circle(im, tuple(int(x) for x in kp2d[t, k]), 5, c, -1)
                if valid[t]:
                    cv2.putText(im, "z=%.2f" % kp3d[t, 0, 2], (10, 30), 0, 0.8, (255, 255, 0), 2)
                for p in st.encode(av.VideoFrame.from_ndarray(im, format="rgb24")):
                    out.mux(p)
            for p in st.encode():
                out.mux(p)
            out.close()


if __name__ == "__main__":
    main()
