"""시뮬레이션을 브라우저로 실시간 보기 (MJPEG 스트리밍, 추가 패키지 없음).

서버에는 모니터가 없으므로 렌더링한 화면을 HTTP로 내보낸다.
VS Code 원격 SSH 사용 중이면 포트가 자동으로 포워딩되어 내 PC 브라우저에서 열린다.

사용 예:
  python live_view.py                       # 스크립트 전문가 시연
  python live_view.py --policy_path ../outputs/sim/r50_s1000/checkpoints/last/pretrained_model
  python live_view.py --policy_path ... --instruction "put the red bottle in the box"
그 다음 브라우저에서 http://localhost:8765
"""

import argparse
import io
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import FPS, BottleEnv  # noqa: E402

LATEST = {"jpeg": b"", "seq": 0}
COND = threading.Condition()

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 Sim</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{max-width:100%;image-rendering:auto;margin-top:12px}</style></head>
<body><img src="/stream"><p>left: fixed camera &nbsp;|&nbsp; right: wrist camera</p></body></html>"""


def publish(frame: np.ndarray, lines: list[str], color=(255, 255, 255)):
    img = Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    y = 8
    for line in lines:
        draw.text((10, y), line, fill=color, font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        y += 28
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    with COND:
        LATEST["jpeg"], LATEST["seq"] = buf.getvalue(), LATEST["seq"] + 1
        COND.notify_all()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        seen = -1
        try:
            while True:
                with COND:
                    COND.wait_for(lambda: LATEST["seq"] != seen, timeout=5)
                    data, seen = LATEST["jpeg"], LATEST["seq"]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def make_policy_fn(path: str, device: str):
    import torch

    from eval_policy import RENAME, to_batch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device},
                                "rename_observations_processor": {"rename_map": RENAME}})

    def act(obs, task):
        with torch.inference_mode():
            a = post(policy.select_action(pre(to_batch(obs, task, device))))
        return a.squeeze(0).float().cpu().numpy()

    return act, policy.reset


def run(args):
    env = BottleEnv()
    rng = np.random.default_rng(args.seed)
    act = reset = None
    if args.policy_path:
        act, reset = make_policy_fn(args.policy_path, args.device)
    who = Path(args.policy_path).parts[-4] if args.policy_path else "scripted expert"
    stats = [0, 0]
    while True:
        spec = env.sample_spec(rng)
        if args.instruction:
            spec.instruction = args.instruction
            spec.target = next((c for c in ["red", "green", "blue"] if c in args.instruction), spec.target)
        obs = env.reset(spec)
        plan = None if act else env.expert_plan(rng)
        if reset:
            reset()
        n = len(plan) if plan else args.max_steps
        result = None
        for t in range(n):
            tic = time.time()
            action = env.to_lerobot(plan[t]) if plan else act(obs, spec.instruction)
            obs = env.step(action)
            if env.success() and result is None:
                result = t
            status = f"SUCCESS at {result / FPS:.1f}s" if result is not None else f"t = {t / FPS:.1f}s"
            publish(np.hstack([obs["front"], obs["wrist_cam"]]),
                    [f"[{who}] {spec.instruction}", status,
                     f"episodes: {stats[0]} done, {stats[1]} success"])
            time.sleep(max(0.0, 1.0 / FPS / args.speed - (time.time() - tic)))
            if plan is None and result is not None and t > result + 20:
                break
        stats[0] += 1
        stats[1] += int(env.success())
        final = "SUCCESS" if env.success() else "FAIL"
        for _ in range(int(FPS * 1.5)):  # 결과를 1.5초 보여주고 다음 에피소드
            publish(np.hstack([obs["front"], obs["wrist_cam"]]),
                    [f"[{who}] {spec.instruction}", final,
                     f"episodes: {stats[0]} done, {stats[1]} success"],
                    color=(120, 255, 120) if final == "SUCCESS" else (255, 120, 120))
            time.sleep(1.0 / FPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_path", default=None, help="없으면 스크립트 전문가")
    ap.add_argument("--instruction", default=None, help="지시문 고정 (예: 'put the red bottle in the box')")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--speed", type=float, default=1.0, help="재생 속도 배율")
    ap.add_argument("--max_steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    threading.Thread(target=run, args=(args,), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"브라우저에서 http://localhost:{args.port} 를 여세요 (Ctrl+C로 종료)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
