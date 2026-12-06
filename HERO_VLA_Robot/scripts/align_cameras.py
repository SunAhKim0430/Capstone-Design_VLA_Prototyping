"""Put the front camera (and wrist camera) back where they were for the 12-03 robot shoot.
Laptop, Windows. Robot must NOT be running (this script opens both RealSense cameras).

    . $HOME\\CD_Project_2\\env.ps1
    python $HOME\\CD_Project_2\\scripts\\align_cameras.py          # q or Esc = quit, f/w = front/wrist

Shows the live image blended 50/50 with the training-demo image (scripts/cam_ref/*.png) and the
measured shift in pixels. Move the camera until the shift is within +-3 px (text turns green).
Front: compared on the tray / table edge and the robot base (bottles are ignored).
Wrist: gripper closed; compared on where the red jaw sits in the image (arm pose does not matter).
"""
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

SERIAL = {"front": "261822074606", "wrist": "262622274938"}
REF = Path(__file__).resolve().parent / "cam_ref"
OK_PX = 3
# (y0, y1, x0, x1) regions that do not change between demos
ROIS = {"front": [(60, 200, 0, 640), (380, 480, 200, 460)], "wrist": ["jaw"]}


def jaw(img):
    """centroid of the red gripper jaw in the lower half of the wrist image"""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, (0, 120, 40), (10, 255, 255)) | cv2.inRange(h, (170, 120, 40), (180, 255, 255))
    m[:240] = 0
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean()) if len(xs) > 2000 else None


def shift(ref, img, roi):
    if roi == "jaw":
        a, b = jaw(ref), jaw(img)
        return (b[0] - a[0], b[1] - a[1]) if a and b else (float("nan"), float("nan"))
    y0, y1, x0, x1 = roi
    g = [np.float32(cv2.cvtColor(x[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)) for x in (ref, img)]
    win = cv2.createHanningWindow(g[0].shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(g[0], g[1], win)
    return dx, dy


def draw(cam, ref, img):
    s = [shift(ref, img, r) for r in ROIS[cam]]
    out = cv2.addWeighted(ref, 0.5, img, 0.5, 0)
    y = 24
    for (dx, dy), r in zip(s, ROIS[cam]):
        ok = abs(dx) <= OK_PX and abs(dy) <= OK_PX
        col = (0, 220, 0) if ok else (0, 0, 255)
        if r != "jaw":
            cv2.rectangle(out, (r[2], r[0]), (r[3] - 1, r[1] - 1), col, 1)
        hint = ("OK" if ok else
                ("image too far RIGHT: turn camera to the right" if dx > OK_PX else
                 "image too far LEFT: turn camera to the left" if dx < -OK_PX else
                 "image too LOW: tilt camera down" if dy > OK_PX else "image too HIGH: tilt camera up"))
        cv2.putText(out, f"{cam} dx {dx:+.0f} dy {dy:+.0f}  {hint}", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        y += 24
    cv2.putText(out, "f: front  w: wrist  q: quit", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1)
    return out


def main():
    import tkinter as tk
    from PIL import Image, ImageTk
    refs = {c: cv2.imread(str(REF / f"{c}.png")) for c in SERIAL}
    pipes = {}
    for c, s in SERIAL.items():
        p, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(s)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        p.start(cfg)   # auto exposure, same as the robot shoot
        pipes[c] = p
    cur = {"cam": "front"}
    root = tk.Tk()
    root.title("align cameras")
    label = tk.Label(root)
    label.pack()

    def quit_(_=None):
        for p in pipes.values():
            p.stop()
        root.destroy()

    def refresh():
        for c, p in pipes.items():
            fs = p.poll_for_frames()
            if fs and c == cur["cam"]:
                img = draw(c, refs[c], np.asanyarray(fs.get_color_frame().get_data()).copy())
                label.img = ImageTk.PhotoImage(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])))
                label.configure(image=label.img)
        root.after(30, refresh)

    root.bind("f", lambda _: cur.update(cam="front"))
    root.bind("w", lambda _: cur.update(cam="wrist"))
    root.bind("q", quit_)
    root.bind("<Escape>", quit_)
    root.protocol("WM_DELETE_WINDOW", quit_)
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
