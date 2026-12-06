"""스크립트 전문가로 시뮬레이션 시연을 생성해 LeRobot 데이터셋으로 저장한다.

실물 SO-101 기록(lerobot-record)과 같은 피처 이름/단위를 쓴다:
  observation.state, action : [shoulder_pan.pos, ..., gripper.pos] (degree, gripper 0~100)
  observation.images.front, observation.images.wrist

사용 예:
  python gen_dataset.py --n_episodes 150 --repo_id local/sim_bottles_r150 --seed 0
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import FPS, JOINTS, BottleEnv  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "data"


def features(h: int, w: int) -> dict:
    names = [f"{j}.pos" for j in JOINTS]
    img = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.images.front": img,
        "observation.images.wrist": dict(img),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--repo_id", default="local/sim_bottles")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = ROOT / args.repo_id
    if root.exists():
        if not args.overwrite:
            sys.exit(f"{root} exists (use --overwrite)")
        shutil.rmtree(root)

    env = BottleEnv()
    h, w = env.renderer.height, env.renderer.width
    ds = LeRobotDataset.create(
        repo_id=args.repo_id, fps=FPS, features=features(h, w), root=root,
        robot_type="so101_follower_sim", use_videos=True, image_writer_threads=8,
    )
    rng = np.random.default_rng(args.seed)
    saved = tried = 0
    while saved < args.n_episodes:
        tried += 1
        spec = env.sample_spec(rng)
        obs = env.reset(spec)
        for q in env.expert_plan(rng):
            action = env.to_lerobot(q)
            ds.add_frame({
                "observation.state": obs["state"],
                "action": action,
                "observation.images.front": obs["front"],
                "observation.images.wrist": obs["wrist_cam"],
                "task": spec.instruction,
            })
            obs = env.step(action)
        if env.success():
            ds.save_episode()
            saved += 1
            if saved % 10 == 0:
                print(f"saved {saved}/{args.n_episodes} (tried {tried})", flush=True)
        else:
            ds.clear_episode_buffer()
    ds.finalize()
    print(f"done: {saved} episodes, {ds.meta.total_frames} frames -> {root}")


if __name__ == "__main__":
    main()
