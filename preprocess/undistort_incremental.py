import argparse, csv, json, shutil
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from hand_tracking_toolkit import camera
from hand_tracking_toolkit.dataset import warp_image

STRIDE = 6

def to_pinhole(cam, s):
    return camera.PinholePlaneCameraModel(width=cam.width, height=cam.height,
        f=[cam.f[0] * s, cam.f[1] * s], c=cam.c, distort_coeffs=[], T_world_from_eye=cam.T_world_from_eye)

def undist(cdir, frame, stream, scale):
    fk = f"{frame:06d}"
    raw = imageio.imread(cdir / f"{fk}.image_{stream}.jpg")
    cams = json.load(open(cdir / f"{fk}.cameras.json", encoding="utf-8"))
    src = camera.from_json(cams[stream]); dst = to_pinhole(src, scale)
    return np.ascontiguousarray(np.rot90(warp_image(src_camera=src, dst_camera=dst, src_image=raw), k=3))

ap = argparse.ArgumentParser()
ap.add_argument("--old-root", required=True); ap.add_argument("--new-root", required=True)
ap.add_argument("--old-images", required=True); ap.add_argument("--extracted", required=True)
ap.add_argument("--stream", default="214-1"); ap.add_argument("--focal-scale", type=float, default=1.0)
ap.add_argument("--quality", type=int, default=95)
a = ap.parse_args()

rd = lambda p: {r["clip"]: r for r in csv.DictReader(open(Path(p) / "summary.csv", encoding="utf-8-sig", newline=""))}
old, new = rd(a.old_root), rd(a.new_root)
assert set(old) == set(new)
dst_root, old_img, ext = Path(a.new_root) / "images_undist", Path(a.old_images), Path(a.extracted)
copied = made = 0; checked = False
for clip in sorted(new):
    os_, ns_ = int(old[clip]["start"]), int(new[clip]["start"])
    oc, nc = int(old[clip]["steps"]), int(new[clip]["steps"])
    assert (os_ - ns_) % STRIDE == 0
    shift = (os_ - ns_) // STRIDE
    assert nc == oc + shift and int(old[clip]["end"]) == int(new[clip]["end"]), clip
    (dst_root / clip).mkdir(parents=True, exist_ok=True)
    for k in range(oc):
        shutil.copy2(old_img / clip / f"step_{k:03d}.jpg", dst_root / clip / f"step_{k + shift:03d}.jpg"); copied += 1
    if shift > 0:
        cdir = sorted((ext / clip).rglob("*.info.json"))[0].parent
        for j in range(shift):
            imageio.imwrite(dst_root / clip / f"step_{j:03d}.jpg", undist(cdir, ns_ + STRIDE * j, a.stream, a.focal_scale), quality=a.quality); made += 1
        if not checked:
            fresh = undist(cdir, os_, a.stream, a.focal_scale)
            kept = imageio.imread(dst_root / clip / f"step_{shift:03d}.jpg")
            print(f"  검증 [{clip}] 기존 보정 이미지 vs 지금 방식으로 다시 보정: 평균 차이 {np.abs(fresh.astype(int) - kept.astype(int)).mean():.2f} (0에 가까워야 함)")
            checked = True
print(f"복사 {copied}장, 새로 보정 {made}장, 합계 {copied + made}장 -> {dst_root}")