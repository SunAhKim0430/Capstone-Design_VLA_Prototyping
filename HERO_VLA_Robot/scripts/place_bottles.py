"""Live bottle placement guide (laptop, Windows). Shows the front D435i camera with the three
bottle spots of the robot training demos drawn on top. Move the bottles until each cap sits in its
circle (circle turns green when a cap is within ~1 cm). The camera must not have moved since the
12-03 robot shoot.

    . $HOME\\CD_Project_2\\env.ps1
    python $HOME\\CD_Project_2\\scripts\\place_bottles.py          # q or Esc = quit
    python ... place_bottles.py --moved   # camera NOT realigned (12-04 position), warp server

Spots = median bottle-cap centers of the 24 robot demos (12-03 reshoot) with the bottles in one
straight row (the most common layout). In the robot frame: about 21.5 cm in front of the pan axis,
1.4 / 9.1 / 16.9 cm to the right of the robot's center line, 7.7 cm apart.
"""
import cv2
import numpy as np
import pyrealsense2 as rs

SERIAL = "261822074606"
SPOTS = {"LEFT": (335, 207), "MIDDLE": (424, 208), "RIGHT": (515, 208)}   # pixels, 640x480
# same spots in the 12-04 camera position (camera moved after the robot shoot; use with the
# camera-warp server, i.e. --moved). From outputs/real/robot_eval/cam_warp.json.
SPOTS_MOVED = {"LEFT": (359, 204), "MIDDLE": (445, 206), "RIGHT": (532, 207)}
TOL = 12   # px, about 1 cm at the bottles
HSV = {"red": [((0, 120, 70), (8, 255, 255)), ((170, 120, 70), (180, 255, 255))],
       "green": [((40, 80, 50), (90, 255, 255))],
       "blue": [((95, 120, 60), (125, 255, 255))]}


def caps(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    out = []
    for rngs in HSV.values():
        m = sum(cv2.inRange(h, np.array(a), np.array(b)) for a, b in rngs)
        m[:, : int(0.47 * m.shape[1])] = 0          # right of the box only
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + int(np.argmax(st[1:, 4]))
            if st[k, 4] > 150:
                out.append(cen[k])
    return out


def draw(img):
    found = caps(img)
    for name, (x, y) in SPOTS.items():
        d = min((np.hypot(cx - x, cy - y) for cx, cy in found), default=1e9)
        col = (0, 200, 0) if d <= TOL else (0, 255, 255)
        cv2.circle(img, (x, y), 22, col, 2)
        cv2.putText(img, name, (x - 28, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    for cx, cy in found:
        cv2.drawMarker(img, (int(cx), int(cy)), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
    cv2.putText(img, "put each bottle cap in a circle (green = OK)   q: quit", (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return img


def main():
    import sys
    if "--moved" in sys.argv:
        SPOTS.update(SPOTS_MOVED)
    # Tk window (the laptop's opencv is headless: cv2.imshow is not available)
    import tkinter as tk
    from PIL import Image, ImageTk
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)   # auto exposure, same as the robot shoot
    root = tk.Tk()
    root.title("place bottles")
    label = tk.Label(root)
    label.pack()

    def quit_(_=None):
        pipe.stop()
        root.destroy()

    def refresh():
        fs = pipe.poll_for_frames()
        if fs:
            img = draw(np.asanyarray(fs.get_color_frame().get_data()).copy())
            label.img = ImageTk.PhotoImage(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])))
            label.configure(image=label.img)
        root.after(30, refresh)

    root.bind("q", quit_)
    root.bind("<Escape>", quit_)
    root.protocol("WM_DELETE_WINDOW", quit_)
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
