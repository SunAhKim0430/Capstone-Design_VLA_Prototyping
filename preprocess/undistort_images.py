r"""
선택된 step 의 Aria RGB(214-1) 이미지를 fisheye -> pinhole 로 보정하고 위아래를 바로 세운다.

* 기존 결과(O\images 등)는 건드리지 않고 out-root\images_undist\<clip>\step_XXX.jpg 로 새로 만든다.
  (JSON 안의 경로 data/hot3d/<clip>/step_XXX.jpg 는 그대로 쓰면 되므로 액션 JSON 재생성 불필요)
* step k 의 이미지 = 클립의 프레임 (start + 6*k).  summary.csv 의 start/steps 로 계산한다.
  (50개 클립 모두 steps == (end-start)/6 임을 확인함 -> 5Hz 간격은 정확히 6프레임)
* 보정 방식은 공식 HOT3D 코드(clip_util.convert_to_pinhole_camera + dataset.warp_image)와 동일,
  회전은 공식 시각화 코드의 np.rot90(image, k=3) 과 동일.

사용 (PowerShell, hand_tracking_toolkit 이 설치된 환경에서)
  python undistort_images.py --out-root C:\HOT3D\output\batch50 --preview 3
  python undistort_images.py --out-root C:\HOT3D\output\batch50 --focal-scale 0.7     # 시야를 넓게
"""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from hand_tracking_toolkit import camera
from hand_tracking_toolkit.dataset import warp_image

STRIDE = 6  # 30Hz -> 5Hz


def to_pinhole(cam, focal_scale):
    # clip_util.convert_to_pinhole_camera 와 동일
    return camera.PinholePlaneCameraModel(
        width=cam.width, height=cam.height,
        f=[cam.f[0] * focal_scale, cam.f[1] * focal_scale],
        c=cam.c, distort_coeffs=[], T_world_from_eye=cam.T_world_from_eye,
    )


def clip_dir(clip, out_root: Path, clips_root: Path) -> Path:
    ex = out_root / "_extracted" / clip
    if not ex.exists():
        t = clips_root / f"{clip}.tar"
        if not t.exists():
            raise FileNotFoundError(f"{ex} 도 {t} 도 없음")
        ex.mkdir(parents=True)
        with tarfile.open(t) as tf:
            tf.extractall(ex)
    hits = sorted(ex.rglob("*.info.json"))
    if not hits:
        raise FileNotFoundError(f"{ex} 안에 *.info.json 없음")
    return hits[0].parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--clips-root", default=r"C:\HOT3D\clips")
    ap.add_argument("--stream", default="214-1")
    ap.add_argument("--focal-scale", type=float, default=1.0)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--preview", type=int, default=0, help="앞에서 N개 클립은 원본|보정 비교 이미지를 저장")
    args = ap.parse_args()

    out_root, clips_root = Path(args.out_root), Path(args.clips_root)
    dst_root = out_root / "images_undist"
    prev_dir = out_root / "undist_preview"
    with open(out_root / "summary.csv", encoding="utf-8-sig", newline="") as f:
        summary = list(csv.DictReader(f))

    total = 0
    for ci, row in enumerate(summary):
        clip, start, steps = row["clip"], int(row["start"]), int(row["steps"])
        cdir = clip_dir(clip, out_root, clips_root)
        (dst_root / clip).mkdir(parents=True, exist_ok=True)
        for k in range(steps):
            fk = f"{start + STRIDE * k:06d}"
            raw = imageio.imread(cdir / f"{fk}.image_{args.stream}.jpg")
            cams = json.load(open(cdir / f"{fk}.cameras.json", encoding="utf-8"))
            src = camera.from_json(cams[args.stream])
            dst = to_pinhole(src, args.focal_scale)
            out = warp_image(src_camera=src, dst_camera=dst, src_image=raw)
            out = np.ascontiguousarray(np.rot90(out, k=3))
            imageio.imwrite(dst_root / clip / f"step_{k:03d}.jpg", out, quality=args.quality)
            if k == 0:
                # 기존 이미지(원본)가 같은 프레임인지 확인 -> step<->프레임 대응이 맞는지 검증
                old = out_root / "O" / "images" / clip / "step_000.jpg"
                if old.exists():
                    o = imageio.imread(old)
                    if o.shape == raw.shape:
                        diff = float(np.abs(o.astype(np.int16) - raw.astype(np.int16)).mean())
                        if diff > 3:
                            print(f"  !! {clip}: 기존 step_000 과 프레임 {fk} 원본이 다름 (평균차 {diff:.1f}) -> 대응 확인 필요")
                    else:
                        print(f"  !! {clip}: 기존 이미지 크기 {o.shape} != 원본 {raw.shape} (대응 검증 건너뜀)")
                if ci < args.preview:
                    prev_dir.mkdir(exist_ok=True)
                    r = np.ascontiguousarray(np.rot90(raw, k=3))
                    imageio.imwrite(prev_dir / f"{clip}_raw_vs_undist.jpg", np.concatenate([r, out], axis=1))
            total += 1
        print(f"[{clip}] {steps} step 완료")
    print(f"\n총 {total}장 -> {dst_root}")
    print("확인: 개수 838 이어야 함 / undist_preview 이미지를 직접 열어 위아래, 모서리 늘어남, 시야 확인")


if __name__ == "__main__":
    main()
