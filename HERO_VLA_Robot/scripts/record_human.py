"""사람 손 시연 녹화 (노트북, D435i 고정 카메라).

D435i color + depth(color 기준으로 정렬)를 에피소드 단위로 저장한다.
로봇은 연결하지 않는다. 로봇은 대기 자세로 화면에 두기만 한다.

실행 (노트북 PowerShell):
    . $HOME\\CD_Project_2\\env.ps1
    python $HOME\\CD_Project_2\\scripts\\record_human.py --exposure 100 --gain 64 --white-balance 4600

조작 (미리보기 창이 선택된 상태에서):
    Space : 녹화 시작 / 정지 (정지하면 자동 저장)
    X     : 방금 저장한 에피소드 버리기 (_discarded 폴더로 이동)
    S     : 정지 사진 1장 저장 (보정 보드, 빈 장면 확인용)
    Q/Esc : 종료

목표 병(왼쪽/가운데/오른쪽)은 저장된 개수가 가장 적은 것 중에서 무작위로 골라 화면에 표시한다.
좌우는 로봇(=카메라 화면) 기준이다. 맞은편에 선 사람에게는 반대다.

저장 구조:
    <out>/session_YYYYmmdd_HHMMSS/
        session.json                  카메라 시리얼, 펌웨어, 설정값, 내부 파라미터, depth scale
        snapshots/snap_XXX.png, .npz  S 키로 저장한 정지 사진 (color, depth)
        episode_000000/
            color.mp4                 640x480 30fps
            depth.npz                 depth (T,H,W) uint16, color에 정렬됨. 미터 = 값 * depth_scale
                                      timestamps_ms (T,), frame_numbers (T,)
            meta.json                 목표, 지시문, 프레임 수, 끊긴 프레임 수
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

W, H, FPS = 640, 480, 30
MAX_SEC = 25  # 이보다 길면 자동 정지
TARGET_WORD = {"left": "leftmost", "middle": "middle", "right": "rightmost"}
TARGET_SCREEN = {
    "left": "LEFTMOST bottle  (left side of this image = human's RIGHT)",
    "middle": "MIDDLE bottle",
    "right": "RIGHTMOST bottle  (right side of this image = human's LEFT)",
}


# ----------------------------------------------------------------------------- 저장
def write_mp4(path: Path, frames: list[np.ndarray], fps: int = FPS) -> str:
    """RGB 프레임 목록을 mp4로 저장. 사용한 코덱 이름을 돌려준다."""
    import av

    for codec in ("libx264", "h264", "mpeg4"):
        try:
            container = av.open(str(path), "w")
            stream = container.add_stream(codec, rate=fps)
        except Exception:
            try:
                container.close()
            except Exception:
                pass
            continue
        stream.width, stream.height = frames[0].shape[1], frames[0].shape[0]
        stream.pix_fmt = "yuv420p"
        if codec == "libx264":
            stream.options = {"crf": "18", "preset": "veryfast"}
        else:
            stream.bit_rate = 12_000_000
        for f in frames:
            for pkt in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        return codec
    raise RuntimeError("mp4 코덱(libx264/h264/mpeg4)을 찾지 못했습니다.")


def save_episode(ep_dir: Path, buf: dict, meta: dict) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    meta["video_codec"] = write_mp4(ep_dir / "color.mp4", buf["color"])
    np.savez_compressed(
        ep_dir / "depth.npz",
        depth=np.stack(buf["depth"]),
        timestamps_ms=np.asarray(buf["ts"], dtype=np.float64),
        frame_numbers=np.asarray(buf["fn"], dtype=np.int64),
    )
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def count_drops(frame_numbers: list[int]) -> int:
    if len(frame_numbers) < 2:
        return 0
    d = np.diff(np.asarray(frame_numbers))
    return int(np.clip(d - 1, 0, None).sum())


# ----------------------------------------------------------------------------- 카메라
class Camera:
    def __init__(self, args):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if args.serial:
            cfg.enable_device(args.serial)
        cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, FPS)
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
        self.profile = self.pipe.start(cfg)
        dev = self.profile.get_device()
        self.name = dev.get_info(rs.camera_info.name)
        self.serial = dev.get_info(rs.camera_info.serial_number)
        self.firmware = dev.get_info(rs.camera_info.firmware_version)

        self.depth_sensor = dev.first_depth_sensor()
        self.color_sensor = next(s for s in dev.query_sensors()
                                 if s.get_info(rs.camera_info.name) == "RGB Camera")
        self._apply_settings(args)
        self.depth_scale = self.depth_sensor.get_depth_scale()
        self.align = rs.align(rs.stream.color)

        intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = dict(width=intr.width, height=intr.height, fx=intr.fx, fy=intr.fy,
                               ppx=intr.ppx, ppy=intr.ppy, model=str(intr.model), coeffs=list(intr.coeffs))
        for _ in range(30):  # 노출 안정화
            self.pipe.wait_for_frames()
        if self.verify_color(args):  # 한 번 더 넣어 본다
            self._apply_color(args)
            for _ in range(10):
                self.pipe.wait_for_frames()
        self.color_problems = self.verify_color(args)

    def _set(self, sensor, opt, value):
        if value is None or not sensor.supports(opt):
            return
        sensor.set_option(opt, float(value))

    def _apply_settings(self, args):
        # depth preset을 먼저 적용한다. preset이 컬러 자동 노출/화이트밸런스를 다시 켤 수 있어서
        # 컬러 설정은 반드시 그 뒤에 넣는다.
        rs = self.rs
        preset = {"hand": rs.rs400_visual_preset.hand, "default": rs.rs400_visual_preset.default,
                  "high_accuracy": rs.rs400_visual_preset.high_accuracy}[args.preset]
        self._set(self.depth_sensor, rs.option.visual_preset, int(preset))
        self._set(self.depth_sensor, rs.option.emitter_enabled, 1)
        self._apply_color(args)

    def _apply_color(self, args):
        rs = self.rs
        if args.exposure is not None or args.gain is not None:
            self._set(self.color_sensor, rs.option.enable_auto_exposure, 0)
        self._set(self.color_sensor, rs.option.exposure, args.exposure)
        self._set(self.color_sensor, rs.option.gain, args.gain)
        if args.white_balance is not None:
            self._set(self.color_sensor, rs.option.enable_auto_white_balance, 0)
            self._set(self.color_sensor, rs.option.white_balance, args.white_balance)

    def verify_color(self, args) -> list[str]:
        """요청한 고정값이 실제로 적용됐는지 확인. 문제 목록을 돌려준다."""
        rs, cs, bad = self.rs, self.color_sensor, []
        if (args.exposure is not None or args.gain is not None) and cs.get_option(rs.option.enable_auto_exposure):
            bad.append("자동 노출이 아직 켜져 있음")
        if args.white_balance is not None and cs.get_option(rs.option.enable_auto_white_balance):
            bad.append("자동 화이트밸런스가 아직 켜져 있음")
        return bad

    def read_settings(self) -> dict:
        rs = self.rs
        out = {}
        for key, sensor, opt in [
            ("color_auto_exposure", self.color_sensor, rs.option.enable_auto_exposure),
            ("color_exposure", self.color_sensor, rs.option.exposure),
            ("color_gain", self.color_sensor, rs.option.gain),
            ("color_auto_white_balance", self.color_sensor, rs.option.enable_auto_white_balance),
            ("color_white_balance", self.color_sensor, rs.option.white_balance),
            ("depth_emitter_enabled", self.depth_sensor, rs.option.emitter_enabled),
            ("depth_laser_power", self.depth_sensor, rs.option.laser_power),
            ("depth_visual_preset", self.depth_sensor, rs.option.visual_preset),
        ]:
            if sensor.supports(opt):
                out[key] = sensor.get_option(opt)
        return out

    def get(self):
        frames = self.align.process(self.pipe.wait_for_frames(2000))
        c, d = frames.get_color_frame(), frames.get_depth_frame()
        if not c or not d:
            return None
        return (np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).copy(),
                frames.get_timestamp(), c.get_frame_number())

    def stop(self):
        self.pipe.stop()


# ----------------------------------------------------------------------------- 녹화기
class Recorder:
    def __init__(self, cam: Camera, session_dir: Path, args):
        self.cam, self.dir, self.args = cam, session_dir, args
        self.lock = threading.Lock()
        self.latest = None
        self.recording = False
        self.buf = None
        self.rec_start = 0.0
        self.running = True
        self.saving = 0
        self.message = ""
        self.counts = {"left": 0, "middle": 0, "right": 0}
        self.next_index = 0
        self.last_saved: Path | None = None
        self.target = self._pick_target()
        self.fps_t, self.fps_n, self.fps = time.time(), 0, 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _pick_target(self) -> str:
        m = min(self.counts.values())
        return random.choice([k for k, v in self.counts.items() if v == m])

    def _loop(self):
        while self.running:
            try:
                f = self.cam.get()
            except RuntimeError as e:  # 프레임 대기 시간 초과
                self.message = f"camera timeout: {e}"
                continue
            if f is None:
                continue
            with self.lock:
                self.latest = f
                if self.recording:
                    self.buf["color"].append(f[0])
                    self.buf["depth"].append(f[1])
                    self.buf["ts"].append(f[2])
                    self.buf["fn"].append(f[3])
                    if len(self.buf["ts"]) >= MAX_SEC * FPS:
                        threading.Thread(target=self.toggle, daemon=True).start()
            self.fps_n += 1
            now = time.time()
            if now - self.fps_t >= 1.0:
                self.fps, self.fps_t, self.fps_n = self.fps_n / (now - self.fps_t), now, 0

    def toggle(self):
        with self.lock:
            if not self.recording:
                self.buf = {"color": [], "depth": [], "ts": [], "fn": []}
                self.recording = True
                self.rec_start = time.time()
                self.message = ""
                return
            self.recording = False
            buf, self.buf = self.buf, None
        n = len(buf["ts"])
        if n < FPS:  # 1초 미만은 실수로 보고 버림
            self.message = f"too short ({n} frames), not saved"
            return
        idx, target = self.next_index, self.target
        self.next_index += 1
        self.counts[target] += 1
        self.target = self._pick_target()
        drops = count_drops(buf["fn"])
        meta = dict(
            episode_index=idx,
            target=target,
            instruction=f"put the {TARGET_WORD[target]} bottle in the box",
            n_frames=n,
            duration_s=(buf["ts"][-1] - buf["ts"][0]) / 1000.0,
            dropped_frames=drops,
            recorded_at=datetime.now().isoformat(timespec="seconds"),
            camera_serial=self.cam.serial,
        )
        ep_dir = self.dir / f"episode_{idx:06d}"
        self.last_saved = ep_dir
        self.message = f"saving episode {idx} ({n} frames, dropped {drops})"
        self.saving += 1

        def _save():
            try:
                save_episode(ep_dir, buf, meta)
                warn = "  << many dropped frames!" if drops > 0.02 * n else ""
                self.message = f"saved episode {idx}: {target}, {n} frames, dropped {drops}{warn}"
            except Exception as e:
                self.message = f"SAVE FAILED episode {idx}: {e}"
            finally:
                self.saving -= 1

        threading.Thread(target=_save, daemon=True).start()

    def discard_last(self):
        ep = self.last_saved
        if ep is None or self.recording:
            return
        if self.saving:
            self.message = "still saving, try again in a moment"
            return
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        dst = self.dir / "_discarded" / ep.name
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(ep), str(dst))
        self.counts[meta["target"]] -= 1
        self.last_saved = None
        self.target = self._pick_target()
        self.message = f"discarded {ep.name}"

    def snapshot(self):
        with self.lock:
            f = self.latest
        if f is None:
            return
        from PIL import Image

        d = self.dir / "snapshots"
        d.mkdir(exist_ok=True)
        k = len(list(d.glob("snap_*.png")))
        Image.fromarray(f[0]).save(d / f"snap_{k:03d}.png")
        np.savez_compressed(d / f"snap_{k:03d}.npz", color=f[0], depth=f[1])
        self.message = f"snapshot saved: snap_{k:03d}"

    def close(self):
        self.running = False
        with self.lock:
            if self.recording:  # 녹화 중 종료하면 그 에피소드는 버림
                self.recording = False
                self.buf = None
        while self.saving:
            time.sleep(0.1)


# ----------------------------------------------------------------------------- 화면
def run_ui(rec: Recorder):
    import tkinter as tk

    import cv2
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("record_human  -  Space: rec/stop   X: discard last   S: snapshot   Q: quit")
    canvas = tk.Label(root)
    canvas.pack()
    status = tk.Label(root, font=("Consolas", 14), justify="left", anchor="w")
    status.pack(fill="x")
    target_lbl = tk.Label(root, font=("Arial", 20, "bold"), fg="#0a5")
    target_lbl.pack(fill="x")

    root.bind("<space>", lambda e: rec.toggle())
    root.bind("<KeyPress-x>", lambda e: rec.discard_last())
    root.bind("<KeyPress-s>", lambda e: rec.snapshot())
    root.bind("<KeyPress-q>", lambda e: root.destroy())
    root.bind("<Escape>", lambda e: root.destroy())

    def refresh():
        with rec.lock:
            f = rec.latest
            recording = rec.recording
            n = len(rec.buf["ts"]) if recording and rec.buf else 0
        if f is not None:
            color = f[0]
            depth_m = f[1].astype(np.float32) * rec.cam.depth_scale
            dvis = np.clip((depth_m - 0.15) / (1.0 - 0.15), 0, 1)
            dvis = (255 * (1 - dvis)).astype(np.uint8)
            dvis = cv2.applyColorMap(dvis, cv2.COLORMAP_JET)[..., ::-1].copy()
            dvis[f[1] == 0] = 0  # depth 없음 = 검정
            view = np.concatenate([color, dvis], axis=1)
            if recording:
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 0, 0), 12)
                cv2.putText(view, f"REC {n / FPS:4.1f}s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (255, 0, 0), 3)
            img = ImageTk.PhotoImage(Image.fromarray(view))
            canvas.configure(image=img)
            canvas.image = img
        c = rec.counts
        status.configure(text=(
            f"fps {rec.fps:4.1f} | saved: left {c['left']}  middle {c['middle']}  right {c['right']}"
            f"  (total {sum(c.values())}) | saving {rec.saving}\n{rec.message}"))
        target_lbl.configure(text=("RECORDING  -  " if recording else "NEXT  -  ") + TARGET_SCREEN[rec.target],
                             fg="#d00" if recording else "#0a5")
        root.after(50, refresh)

    refresh()
    root.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path.home() / "CD_Project_2" / "data" / "human_raw")
    p.add_argument("--serial", default="261822074606", help="D435i 시리얼 (front)")
    p.add_argument("--exposure", type=float, default=None, help="RGB 노출 (Viewer에서 정한 값). 없으면 자동 노출")
    p.add_argument("--gain", type=float, default=None)
    p.add_argument("--white-balance", type=float, default=None, help="없으면 자동 화이트밸런스")
    p.add_argument("--preset", choices=["hand", "default", "high_accuracy"], default="default",
                   help="depth visual preset")
    p.add_argument("--note", default="", help="세션 메모 (예: 촬영자, 조명)")
    args = p.parse_args()

    if args.exposure is None or args.white_balance is None:
        print("경고: --exposure / --white-balance 가 없어서 자동 노출/화이트밸런스로 찍습니다. "
              "본 촬영에서는 Viewer에서 정한 값을 넣으세요.")

    cam = Camera(args)
    session_dir = args.out / datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    session = dict(
        camera=dict(name=cam.name, serial=cam.serial, firmware=cam.firmware),
        stream=dict(width=W, height=H, fps=FPS, color_format="rgb8", depth_aligned_to="color"),
        intrinsics_color=cam.intrinsics,
        depth_scale=cam.depth_scale,
        requested=dict(exposure=args.exposure, gain=args.gain, white_balance=args.white_balance,
                       preset=args.preset),
        actual_settings=cam.read_settings(),
        note=args.note,
        started_at=datetime.now().isoformat(timespec="seconds"),
    )
    (session_dir / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{cam.name} {cam.serial} fw {cam.firmware}")
    print(f"설정값: {session['actual_settings']}")
    print(f"저장 위치: {session_dir}")
    if cam.color_problems:
        print("!! 경고: " + ", ".join(cam.color_problems) + ". 촬영을 멈추고 Claude에게 알려 주세요.")

    rec = Recorder(cam, session_dir, args)
    if cam.color_problems:
        rec.message = "WARNING: exposure/white balance NOT locked (" + str(len(cam.color_problems)) + " issue)"
    try:
        run_ui(rec)
    finally:
        rec.close()
        cam.stop()
        print(f"종료. 저장된 에피소드: {rec.counts} -> {session_dir}")


if __name__ == "__main__":
    sys.exit(main())
