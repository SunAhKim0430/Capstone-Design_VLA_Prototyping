"""시뮬레이터 사람 손 시연 → 손 pose 추정 → 리타게팅 → LeRobot 데이터셋.

로봇 데이터셋(gen_dataset.py)과 피처 이름/단위/robot_type이 같아서 그대로 합칠(merge) 수 있다.
  observation.images.front : 사람 손이 작업하는 고정 카메라 영상 (로봇은 대기 자세로 화면에 있음)
  observation.images.wrist : 사람에게는 손목 카메라가 없으므로 검은 화면
  observation.state/action : 손 pose를 SO-101 관절로 리타게팅한 값 (action[t] = state[t+1])
  task                     : "[human] " + 지시문  (로봇 데이터는 태그 없음)

사람이 과제에 성공한 에피소드만 저장한다(실제 수집에서도 실패한 시연은 버림).
리타게팅 결과를 로봇으로 재생해 본 성공률은 진단용으로만 기록한다(실제로는 알 수 없는 값).

사용 예:
  python gen_human_dataset.py --n_episodes 250 --repo_id local/sim_human_h250 --seed 500000
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import FPS, BottleEnv  # noqa: E402
from gen_dataset import ROOT, features  # noqa: E402
from human_demo import EstimatorNoise, HumanEnv, replay_on_robot, run_human_episode  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


def save_preview(frames, path):
    import av
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as c:
        s = c.add_stream("libx264", rate=FPS)
        s.height, s.width = frames[0].shape[:2]
        s.pix_fmt = "yuv420p"
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=250)
    ap.add_argument("--repo_id", default="local/sim_human_h250")
    ap.add_argument("--seed", type=int, default=500_000, help="로봇 데이터(0~), 평가(10000~)와 겹치지 않게")
    ap.add_argument("--tag", default="[human] ", help="지시문 앞에 붙일 태그 (빈 문자열이면 태그 없음)")
    ap.add_argument("--noise_scale", type=float, default=1.0, help="손 pose 추정 오차 배율 (0 = 정답 pose)")
    ap.add_argument("--aligned", action="store_true", help="시작/끝 위치, 놓는 높이, 속도를 로봇 시연에 맞춤")
    ap.add_argument("--correct_mode", choices=["correct", "regrasp"], default=None,
                    help="사람 손 교정 시연: correct = 닫기 전 좌우 어긋남에서 정렬, regrasp = 빗나가 닫은 상태에서 다시 잡기")
    ap.add_argument("--off_min", type=float, default=None, help="좌우 어긋남 최소 (m). 기본 correct 0.006, regrasp 0.008")
    ap.add_argument("--off_max", type=float, default=0.016)
    ap.add_argument("--raw", action="store_true",
                    help="가공 없는 사람 데이터: 보간/평활화/8mm 보정 없음 (태그는 --tag '' 로 따로 끔)")
    ap.add_argument("--no_replay_check", action="store_true")
    ap.add_argument("--n_previews", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = ROOT / args.repo_id
    if root.exists():
        if not args.overwrite:
            sys.exit(f"{root} exists (use --overwrite)")
        shutil.rmtree(root)

    base = EstimatorNoise()
    noise = EstimatorNoise(jitter=base.jitter * args.noise_scale, depth_bias=base.depth_bias * args.noise_scale,
                           calib_pos=base.calib_pos * args.noise_scale,
                           calib_rot_deg=base.calib_rot_deg * args.noise_scale,
                           dropout=base.dropout * min(1.0, args.noise_scale),
                           smooth=1 if args.raw else base.smooth, raw=args.raw)
    henv, robot = HumanEnv(aligned=args.aligned), BottleEnv()
    henv.correct_mode = args.correct_mode
    if args.off_min is None:
        args.off_min = 0.006 if args.correct_mode == "correct" else 0.008
    henv.off_range = (args.off_min, args.off_max)
    h, w = henv.renderer.height, henv.renderer.width
    black = np.zeros((h, w, 3), np.uint8)
    ds = LeRobotDataset.create(
        repo_id=args.repo_id, fps=FPS, features=features(h, w), root=root,
        robot_type="so101_follower_sim", use_videos=True, image_writer_threads=8,
    )
    preview_dir = root.parent / f"{root.name}_previews"
    shutil.rmtree(preview_dir, ignore_errors=True)
    preview_dir.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    saved = tried = replay_ok = dropped = ik_fail = frames_total = 0
    while saved < args.n_episodes:
        tried += 1
        spec = robot.sample_spec(rng)
        ep = run_human_episode(henv, robot, spec, rng, noise)
        if not ep["human_success"]:
            continue
        q = ep["q"]
        states = [robot.to_lerobot(qt) for qt in q]
        for t, img in enumerate(ep["frames"]):
            ds.add_frame({
                "observation.state": states[t],
                "action": states[min(t + 1, len(states) - 1)],
                "observation.images.front": img,
                "observation.images.wrist": black,
                "task": args.tag + spec.instruction,
            })
        ds.save_episode()
        if saved < args.n_previews:
            save_preview(ep["frames"], preview_dir / f"ep{saved:03d}.mp4")
        if not args.no_replay_check:
            replay_ok += replay_on_robot(robot, spec, q)
        dropped += ep["dropped"]
        ik_fail += ep["ik_fail"]
        frames_total += len(q)
        saved += 1
        if saved % 25 == 0:
            print(f"saved {saved}/{args.n_episodes} (tried {tried}, replay ok {replay_ok}/{saved})", flush=True)
    ds.finalize()
    stats = {
        "repo_id": args.repo_id, "episodes": saved, "tried": tried, "frames": frames_total,
        "noise": asdict(noise), "tag": args.tag, "aligned": args.aligned, "correct_mode": args.correct_mode,
        "off_mm": [args.off_min * 1e3, args.off_max * 1e3],
        "retarget_replay_success_rate": None if args.no_replay_check else replay_ok / saved,
        "hand_dropout_frames": dropped, "ik_fail_frames": ik_fail,
    }
    (root.parent / f"{root.name}_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
