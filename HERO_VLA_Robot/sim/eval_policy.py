"""학습된 정책을 시뮬레이션에서 폐루프로 평가한다.

모든 모델이 같은 평가 배치(시드 고정)를 쓰므로 조건 간 비교가 공정하다.

사용 예:
  python eval_policy.py --policy_path ../outputs/sim/r150/checkpoints/last/pretrained_model \
      --n_episodes 50 --out ../outputs/sim/r150/eval
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import COLORS, BottleEnv  # noqa: E402

from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402

RENAME = {"observation.images.front": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
EVAL_SEED = 10_000  # 학습 데이터(seed 0~)와 겹치지 않는 평가 전용 시드


def to_batch(obs, task, device, wrist=True):
    """wrist=False: 고정 카메라만 쓰는 정책 (손목 카메라 없이 학습한 경우)."""
    def img(x):
        return torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    b = {
        "observation.images.front": img(obs["front"]),
        "observation.state": torch.from_numpy(obs["state"]).unsqueeze(0).to(device),
        "task": [task],
    }
    if wrist:
        b["observation.images.wrist"] = img(obs["wrist_cam"])
    return b


def annotate(frame, lines, color=(255, 255, 255)):
    """프레임을 2배로 키우고 위쪽에 글자(지시문, 시간, 결과)를 넣는다."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, line in enumerate(lines):
        draw.text((10, 8 + 28 * i), line, fill=color, font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    return np.asarray(img)


def save_video(frames, path, fps=30):
    """H.264 mp4로 저장 (VS Code와 브라우저 모두 재생 확인. VS Code는 VP9/AV1 webm을 재생 못 함)."""
    import av
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width = frames[0].shape[:2]
        s.pix_fmt = "yuv420p"
        s.options = {"crf": "23", "preset": "veryfast"}
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_path", required=True)
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=360)
    ap.add_argument("--n_videos", type=int, default=10)
    ap.add_argument("--label", default="policy", help="영상에 표시할 조건 이름")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_wrist", action="store_true", help="고정 카메라만으로 학습한 정책")
    ap.add_argument("--ep_start", type=int, default=0, help="여러 GPU로 나눠 평가할 때: 이 범위의 에피소드만 실행")
    ap.add_argument("--ep_end", type=int, default=None, help="(장면은 같은 시드로 처음부터 뽑으므로 나눠도 같은 평가 배치)")
    ap.add_argument("--n_action_steps", type=int, default=None,
                    help="청크 중 실제로 실행할 step 수 (작을수록 자주 다시 관측)")
    ap.add_argument("--diag", action="store_true",
                    help="실패 원인 진단: 매 step 그리퍼/병 상태를 diag/epXXX.npz로 저장")
    ap.add_argument("--fail_videos", type=int, default=0, help="실패 에피소드 영상을 이 개수까지 추가로 저장")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.device = args.device
    if args.n_action_steps:
        cfg.n_action_steps = args.n_action_steps
    policy = get_policy_class(cfg.type).from_pretrained(args.policy_path, config=cfg).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=args.policy_path,
        preprocessor_overrides={"device_processor": {"device": args.device},
                                "rename_observations_processor": {"rename_map": RENAME}},
    )

    # 베이스 모델 설정에는 camera1~3이 다 있어서 설정만으로는 알 수 없다. 손목 카메라 없이 학습했으면 --no_wrist.
    wrist = not args.no_wrist
    print("wrist camera:", wrist, flush=True)
    env = BottleEnv()
    rng = np.random.default_rng(EVAL_SEED)
    results = []
    n_fail_vid = 0
    if args.diag:
        (out / "diag").mkdir(exist_ok=True)
    for ep in range(args.n_episodes):
        spec = env.sample_spec(rng)
        if ep < args.ep_start or (args.ep_end is not None and ep >= args.ep_end):
            continue
        obs = env.reset(spec)
        policy.reset()
        start = {c: env.bottle_pos(c) for c in COLORS}
        lifted = {c: False for c in COLORS}
        frames, success, steps = [], False, 0
        record = ep - args.ep_start < args.n_videos or n_fail_vid < args.fail_videos
        trace = {"site": [], "site_x": [], "grip_q": [], "grip_cmd": [], "bottles": [], "bottle_up": []}

        def log_diag():
            if not args.diag:
                return
            d = env.data
            trace["site"].append(d.site_xpos[env.site].copy())
            trace["site_x"].append(d.site_xmat[env.site].reshape(3, 3)[:, 0].copy())
            trace["grip_q"].append(float(d.qpos[env.qadr[5]]))
            trace["grip_cmd"].append(float(d.ctrl[5]))
            trace["bottles"].append(np.stack([env.bottle_pos(c) for c in COLORS]))
            trace["bottle_up"].append(np.array([d.body(f"bottle_{c}").xmat.reshape(3, 3)[2, 2] for c in COLORS]))
        header = f"[{args.label}] ep{ep:03d}: {spec.instruction}"

        def grab(t):
            if record:
                frames.append(annotate(np.hstack([obs["front"], obs["wrist_cam"]]),
                                       [header, f"t = {t / 30:.1f}s"]))

        for steps in range(1, args.max_steps + 1):
            with torch.inference_mode():
                action = post(policy.select_action(pre(to_batch(obs, spec.instruction, args.device, wrist))))
            obs = env.step(action.squeeze(0).float().cpu().numpy())
            log_diag()
            for c in COLORS:
                lifted[c] |= bool(env.bottle_pos(c)[2] - start[c][2] > 0.03)
            grab(steps)
            if env.success():
                success = True
                # 놓은 뒤 잠깐 더 진행해 안정적으로 들어갔는지 확인
                for k in range(15):
                    with torch.inference_mode():
                        action = post(policy.select_action(pre(to_batch(obs, spec.instruction, args.device, wrist))))
                    obs = env.step(action.squeeze(0).float().cpu().numpy())
                    grab(steps + k + 1)
                success = env.success()
                break
        if record:  # 마지막 화면에 결과를 1.5초 표시
            last = annotate(np.hstack([obs["front"], obs["wrist_cam"]]),
                            [header, "SUCCESS" if success else "FAIL"],
                            color=(120, 255, 120) if success else (255, 120, 120))
            frames.extend([last] * 45)
        wrong = [c for c in COLORS if c != spec.target]
        r = {
            "episode": ep, "instruction": spec.instruction, "target": spec.target,
            "success": bool(success), "steps": steps,
            "lifted_target": bool(lifted[spec.target]),
            "lifted_wrong": bool(any(lifted[c] for c in wrong)),
            "wrong_in_box": bool(any(env.in_tray(c) for c in wrong)),
        }
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if args.diag:
            np.savez_compressed(out / "diag" / f"ep{ep:03d}.npz", **{k: np.array(v) for k, v in trace.items()},
                                start=np.stack([start[c] for c in COLORS]), target=COLORS.index(spec.target),
                                success=success, n_action_steps=cfg.n_action_steps)
        keep = ep - args.ep_start < args.n_videos or (not success and n_fail_vid < args.fail_videos)
        if frames and keep:
            if ep - args.ep_start >= args.n_videos:
                n_fail_vid += 1
            save_video(frames, out / f"ep{ep:03d}_{'succ' if success else 'fail'}.mp4")

    def rate(k, subset=results):
        return float(np.mean([r[k] for r in subset])) if subset else float("nan")
    by_type = {
        "color": [r for r in results if any(c in r["instruction"] for c in COLORS)],
        "position": [r for r in results if not any(c in r["instruction"] for c in COLORS)],
    }
    summary = {
        "policy_path": args.policy_path, "n_episodes": len(results),
        "n_action_steps": cfg.n_action_steps,
        "success_rate": rate("success"),
        "target_pick_rate": rate("lifted_target"),
        "wrong_pick_rate": rate("lifted_wrong"),
        "wrong_in_box_rate": rate("wrong_in_box"),
        **{f"success_rate_{k}": rate("success", v) for k, v in by_type.items()},
    }
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
