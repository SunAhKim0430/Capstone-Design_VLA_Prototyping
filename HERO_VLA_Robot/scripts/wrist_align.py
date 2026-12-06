"""Live wrist-camera alignment against the view the models were trained on (run on the laptop).

    python scripts/wrist_align.py --ref review/wrist_reference_edges.png --serial 262622274938

Shows the live D405 wrist image with the reference drawn on top (green = gripper jaw and
edges from the training data). Move/tilt the camera on the wrist until the red gripper jaw in
the live image sits exactly on the green jaw outline at the bottom of the frame.
Keys: 1/2 = less/more reference opacity, S = save a snapshot, Q/Esc = quit.
"""
import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--serial", default="262622274938")
    a = ap.parse_args()

    ref = cv2.imread(a.ref)
    ref = cv2.resize(ref, (640, 480))
    green = (ref[..., 1] > 200) & (ref[..., 0] < 80) & (ref[..., 2] < 80)  # edge pixels drawn in green

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(a.serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    alpha = 0.35
    try:
        while True:
            f = pipe.wait_for_frames(5000).get_color_frame()
            img = np.asanyarray(f.get_data()).copy()
            out = cv2.addWeighted(img, 1 - alpha, ref, alpha, 0)
            out[green] = (0, 255, 0)
            cv2.putText(out, "align red jaw to green outline  (1/2 opacity, S save, Q quit)",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("wrist align", out)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("1"):
                alpha = max(0.0, alpha - 0.1)
            if k == ord("2"):
                alpha = min(1.0, alpha + 0.1)
            if k == ord("s"):
                name = time.strftime("wrist_align_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, img)
                print("saved", name)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
