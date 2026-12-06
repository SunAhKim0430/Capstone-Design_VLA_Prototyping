"""복약 보조 로봇 데모 사이트 서버.

  source env.sh
  python demo/server.py                 # 녹화본만 (GPU 불필요)
  CUDA_VISIBLE_DEVICES=0 python demo/server.py --live    # + 실시간 시뮬레이션 (F 모델)
→ 브라우저에서 http://localhost:8790 (VS Code 원격 SSH면 포트 자동 포워딩)

실시간 API (나중에 실물 로봇으로 바꿀 때도 같은 형식을 유지하면 프런트엔드는 그대로 쓴다)
  GET  /api/status                 {"live": bool, "busy": bool, "slot": str|null}
  POST /api/run?slot=left|middle|right   에피소드 시작 (진행 중이면 409)
  POST /api/run  {"instruction": "..."}  직접 입력한 지시문으로 실행. 응답의 slot은 문장에서 추정한 판정 대상(없으면 null)
  POST /api/run  {"instruction": "...", "normalize": true}  학습 문장으로 바꿔서 실행 (바꿀 수 없으면 422)
  POST /api/parse {"instruction": "..."}  실행 없이 변환 결과만 ({ok, slot, sent, why, words, error})
  POST /api/shuffle                병 배치를 새로 섞는다 (대기 화면 갱신, scene 정보 반환)
  GET  /api/stream/front, /api/stream/wrist   MJPEG
  GET  /api/events                 SSE. data: {"type":"scene", ...} 다음 {"type":"frame", ...텔레메트리}, 끝나면 {"type":"end"}
"""

import argparse
import gzip
import io
import json
import queue
import random
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
WEB = Path(__file__).parent / "web"


class Live:
    def __init__(self, args):
        from sim_runner import FPS, BottleEnv, Policy

        self.fps = FPS
        self.args = args
        self.policy = Policy(args.policy_path, args.device, args.n_action_steps)
        self.env = BottleEnv()
        self.lock = threading.Lock()
        self.busy, self.slot = False, None
        self.stats = [0, 0]  # 실시간 실행 횟수, 성공 횟수
        self.jpeg = {"front": b"", "wrist": b""}
        self.seq = 0
        self.cond = threading.Condition()
        self.subs: list[queue.Queue] = []
        self.sub_lock = threading.Lock()
        self.seed = args.seed
        self.rng = random.Random()
        self.scene = None
        self.preview(self.seed)

    def preview(self, seed):
        """대기 화면: 로봇은 대기 자세, 병만 배치한 장면을 띄운다."""
        from sim_runner import Episode, scene_spec
        self.seed = seed
        ep = Episode(self.env, self.policy, scene_spec(seed, "left"))
        info = ep.scene_info()
        self.scene = {k: v for k, v in info.items() if k not in ("instruction", "target_color", "target_slot")}
        self.scene["seed"] = seed
        self._publish_frames(*ep.render())
        self.broadcast({"type": "scene", "idle": True, **self.scene})
        return self.scene

    def shuffle(self):
        with self.lock:
            if self.busy:
                return None
            # 학습(0~)·평가(10000~) seed와 겹치지 않는 범위에서 새 배치
            return self.preview(self.rng.randrange(100_000, 1_000_000))

    def _publish_frames(self, front, wrist):
        out = {}
        for k, f in (("front", front), ("wrist", wrist)):
            buf = io.BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=82)
            out[k] = buf.getvalue()
        with self.cond:
            self.jpeg = out
            self.seq += 1
            self.cond.notify_all()

    def broadcast(self, msg):
        data = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
        with self.sub_lock:
            for q in self.subs:
                q.put(data)

    def med_words(self):
        meds = json.loads((WEB / "config.json").read_text())["medicines"]
        return {s: [m["name"], *m.get("aliases", [])] for s, m in meds.items()}

    def normalize(self, text):
        from sim_runner import COLOR_KO, normalize_instruction, scene_spec, slot_colors
        spec = scene_spec(self.seed, "left")
        r = normalize_instruction(text, spec, self.med_words())
        if r["ok"]:
            r["color"] = COLOR_KO[slot_colors(spec)[r["slot"]]]
        return r

    def start(self, slot=None, instruction=None, normalize=False):
        """slot만 주면 학습 문장 그대로, instruction을 주면 그 문장을 그대로 정책에 넣는다.
        normalize=True면 문장을 학습 문장으로 바꿔서 넣는다 (바꿀 수 없으면 {"error": ...}).
        반환: None(실행 중) 또는 {"slot": 판정 대상 slot|None, "why": 근거, "sent": 정책에 넣은 문장}"""
        from sim_runner import COLOR_KO, parse_target, scene_spec, slot_colors
        extra = {}
        if instruction is not None and normalize:
            n = self.normalize(instruction)
            if not n["ok"]:
                return {"error": n["error"], "words": n["words"]}
            slot, instruction, extra = n["slot"], None, {"why": n["why"], "words": n["words"]}
        spec = scene_spec(self.seed, slot or "left")
        why = "버튼"
        if instruction is not None:
            slot, why = parse_target(instruction, spec, self.med_words())
            spec.instruction = instruction
            spec.target = slot_colors(spec)[slot] if slot else None
        with self.lock:
            if self.busy:
                return None
            self.busy, self.slot = True, slot
        threading.Thread(target=self._run, args=(spec,), daemon=True).start()
        return {"slot": slot, "why": why, "color": COLOR_KO.get(spec.target) if spec.target else None,
                "sent": spec.instruction, "normalized": bool(normalize), **extra}

    def _run(self, spec):
        from sim_runner import Episode
        try:
            ep = Episode(self.env, self.policy, spec)
            self.broadcast({"type": "scene", **ep.scene_info()})
            t0 = time.perf_counter()
            while (r := ep.next()) is not None:
                front, wrist, tel = r
                self._publish_frames(front, wrist)
                self.broadcast({"type": "frame", **tel})
                # 실시간 재생: 시뮬레이션 시간에 맞추되, 추론으로 밀린 시간은 따라잡지 않는다
                t0 = max(t0 + 1 / self.fps, time.perf_counter() - 0.05)
                time.sleep(max(0.0, t0 - time.perf_counter()))
            self.broadcast({"type": "end", "success": ep.success})
            self.stats[0] += 1
            self.stats[1] += int(ep.success)
        except Exception as e:  # noqa: BLE001
            self.broadcast({"type": "error", "message": str(e)})
            raise
        finally:
            with self.lock:
                self.busy, self.slot = False, None


LIVE: Live | None = None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path not in ("/api/run", "/api/shuffle", "/api/parse"):
            return self._json(404, {"error": "not found"})
        if LIVE is None:
            return self._json(503, {"error": "실시간 모드가 꺼져 있습니다 (server.py --live)"})
        if u.path == "/api/shuffle":
            scene = LIVE.shuffle()
            return self._json(200, scene) if scene else self._json(409, {"error": "실행 중에는 바꿀 수 없습니다"})
        q = parse_qs(u.query)
        slot = q.get("slot", [None])[0]
        text, normalize = None, False
        if int(self.headers.get("Content-Length") or 0):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            text = body.get("instruction")
            slot = body.get("slot", slot)
            normalize = bool(body.get("normalize"))
        if text is not None:
            text = " ".join(str(text).split())[:200]
            if not text:
                return self._json(400, {"error": "지시문이 비어 있습니다"})
        elif slot not in ("left", "middle", "right"):
            return self._json(400, {"error": "slot은 left / middle / right, 또는 instruction을 주세요"})
        if u.path == "/api/parse":  # 실행하지 않고 변환 결과만
            if not text:
                return self._json(400, {"error": "instruction을 주세요"})
            return self._json(200, LIVE.normalize(text))
        info = LIVE.start(None if text else slot, text, normalize)
        if info is None:
            return self._json(409, {"error": "이미 실행 중입니다"})
        if "error" in info:
            return self._json(422, info)
        return self._json(200, {"ok": True, "instruction": text, **info})

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/status":
            return self._json(200, {"live": LIVE is not None, "busy": bool(LIVE and LIVE.busy),
                                    "slot": LIVE.slot if LIVE else None,
                                    "scene": LIVE.scene if LIVE else None,
                                    "stats": LIVE.stats if LIVE else None})
        if u.path.startswith("/api/stream/") and LIVE:
            return self._mjpeg(u.path.rsplit("/", 1)[-1])
        if u.path == "/api/events" and LIVE:
            return self._sse()
        if u.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        if self.headers.get("Range") and u.path.endswith(".mp4"):
            return self._range(u.path)
        if "gzip" in (self.headers.get("Accept-Encoding") or "") and self._gzip(u.path):
            return
        return super().do_GET()

    _gz_cache: dict = {}

    def _gzip(self, path):
        """html/js/css/json은 압축해서 보낸다 (원격 포트 포워딩으로 볼 때 로딩이 빨라진다). 처리했으면 True."""
        f = Path(self.translate_path(path))
        if f.is_dir():
            f = f / "index.html"
        if f.suffix not in (".html", ".js", ".css", ".json") or not f.is_file():
            return False
        st = f.stat()
        stamp = self.date_time_string(int(st.st_mtime))
        if self.headers.get("If-Modified-Since") == stamp:
            self.send_response(304)
            self.end_headers()
            return True
        key = (str(f), st.st_mtime_ns)
        body = Handler._gz_cache.get(key)
        if body is None:
            body = gzip.compress(f.read_bytes(), 6)
            Handler._gz_cache = {k: v for k, v in Handler._gz_cache.items() if k[0] != str(f)}
            Handler._gz_cache[key] = body
        ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json"}[f.suffix]
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Last-Modified", stamp)
        self.end_headers()
        self.wfile.write(body)
        return True

    def _range(self, path):
        """영상 탐색(currentTime 변경)에 필요한 HTTP Range 응답. SimpleHTTPRequestHandler는 지원하지 않는다."""
        f = Path(self.translate_path(path))
        if not f.is_file():
            return self.send_error(404)
        size = f.stat().st_size
        try:
            lo, hi = self.headers["Range"].strip().removeprefix("bytes=").split(",")[0].split("-")
            start = int(lo) if lo else max(0, size - int(hi))
            end = min(int(hi), size - 1) if (lo and hi) else size - 1
            assert 0 <= start <= end
        except (ValueError, AssertionError):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            return self.end_headers()
        self.send_response(206)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with f.open("rb") as fh:
            fh.seek(start)
            try:
                self.wfile.write(fh.read(end - start + 1))
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _mjpeg(self, cam):
        if cam not in ("front", "wrist"):
            return self._json(404, {"error": "not found"})
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        seen = -1
        try:
            while True:
                with LIVE.cond:
                    LIVE.cond.wait_for(lambda: LIVE.seq != seen, timeout=5)
                    data, seen = LIVE.jpeg[cam], LIVE.seq
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        q: queue.Queue = queue.Queue()
        with LIVE.sub_lock:
            LIVE.subs.append(q)
        try:
            while True:
                try:
                    data = q.get(timeout=10)
                    self.wfile.write(f"data: {data}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with LIVE.sub_lock:
                LIVE.subs.remove(q)


def main():
    global LIVE
    from sim_runner import DEFAULT_POLICY
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--live", action="store_true", help="실시간 시뮬레이션 사용 (GPU 권장)")
    ap.add_argument("--policy_path", default=str(DEFAULT_POLICY))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None, help="실시간 장면 seed (기본: 녹화본과 같은 장면)")
    args = ap.parse_args()
    if args.seed is None:
        m = WEB / "media" / "manifest.json"
        args.seed = json.loads(m.read_text())["seed"] if m.exists() else 31_000
    if args.live:
        print("정책 로딩 중...", flush=True)
        LIVE = Live(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"브라우저에서 http://localhost:{args.port} 를 여세요 (실시간: {'켜짐' if LIVE else '꺼짐'})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
