"""다시 잡기(regrasp) 교정 시연 생성.

실패 진단(docs/sim_results.md §6d) 결과, 실패의 약 80%는 그리퍼를 닫을 때 병 중심에서 좌우(병을 감싸는 방향)로
7mm 이상 벗어난 것이었고, 정책은 다시 닫아 보지만 같은 오차로 또 실패했다. 이 스크립트는 그 상황에서
"열고 → 살짝 들고 → 병의 현재 위치에 다시 맞춰 → 잡고 → 상자에 넣는" 시연을 만든다.

1) (기록 안 함) 전문가가 일부러 좌우로 8~16mm 빗나간 위치로 내려가 그리퍼를 닫는다.
   → 정책이 실제로 빠지는 실패 상태를 재현. 이 구간은 데이터에 넣지 않는다(빗나가는 법을 배우지 않도록).
   닫았을 때 병이 집게 사이에 잡혔으면(그리퍼가 다 닫히지 않음) 버린다.
   빗나가면 병이 2~5cm 밀려나는 경우가 많다(실제 정책 실패와 같음). 7cm 넘게 밀렸거나 넘어지면 버린다.
2) (기록) 그 상태에서부터: 열기 → 들기 → 병의 '현재' 위치(밀렸을 수 있음)에 다시 맞추기 → 잡기 → 상자에 넣기 → 대기 자세.

--mode correct (닫기 전 교정): 진단 결과 빗나간 실패의 약 65%는 닫는 순간 병을 넘어뜨려 다시 잡기로도 회복할 수 없었다.
  그래서 '닫기 전에' 바로잡는 시연도 만든다.
  1) (기록 안 함) 병 위(높이 top+5cm 또는 top+1.5cm)에서 좌우로 6~16mm, 앞뒤로 ±4mm 어긋난 위치까지 간다.
  2) (기록) 거기서부터: 병 바로 위로 수평 정렬 → 내려가기 → 잡기 → 상자에 넣기 → 대기 자세.

사용 예:
  python gen_regrasp.py --mode correct --n_episodes 250 --repo_id local/sim_pos_correct250 --seed 3000000
  python gen_regrasp.py --n_episodes 250 --repo_id local/sim_pos_regrasp250 --seed 2000000
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import BOTTLE_HALF_H, FPS, TRAY_CENTER, BottleEnv  # noqa: E402
from gen_dataset import ROOT, features  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

G_OPEN, G_CLOSED = 1.2, -0.15
TOP = 2 * BOTTLE_HALF_H


def radial(cx, cy):
    r = np.array([cx - 0.0388, cy])
    return r / np.linalg.norm(r)


def site_target(cx, cy, z, tan_off=0.0):
    """전문가와 같은 규칙(반지름 방향 8mm 안쪽) + 좌우(접선 방향) 오프셋."""
    r = radial(cx, cy)
    t = np.array([-r[1], r[0]])
    return np.array([cx - 0.008 * r[0] + tan_off * t[0], cy - 0.008 * r[1] + tan_off * t[1], z])


class Planner:
    """expert_plan과 같은 보간 규칙으로, 주어진 시작 자세에서 관절 목표 궤적을 만든다."""

    def __init__(self, env, rng, q0, p0, g0):
        self.env, self.rng = env, rng
        self.q, self.p, self.g = q0.copy(), p0.copy(), g0
        self.traj = []

    def emit(self, q_to, dur):
        n = max(1, int(dur * FPS * self.rng.uniform(0.9, 1.1)))
        q_from = self.q
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.traj.append(q_from + s * (q_to - q_from))
        self.q = q_to.copy()

    def move_free(self, p, g, dur):
        q = self.env.ik(p, self.q)
        q[4], q[5] = 0.0, g
        self.emit(q, dur)
        self.p, self.g = p, g

    def move_line(self, p, dur, n_sub=6):
        p0 = self.p
        for k in range(1, n_sub + 1):
            q = self.env.ik(p0 + (p - p0) * k / n_sub, self.q)
            q[4], q[5] = 0.0, self.g
            self.emit(q, dur / n_sub)
        self.p = p

    def grip(self, g, dur):
        q = self.q.copy()
        q[5] = g
        self.emit(q, dur)
        self.g = g


def run(env, plan):
    for q in plan:
        env.step(env.to_lerobot(q))


def record(env, ds, traj, spec):
    obs = env.observe()
    for q in traj:
        a = env.to_lerobot(q)
        ds.add_frame({"observation.state": obs["state"], "action": a,
                      "observation.images.front": obs["front"], "observation.images.wrist": obs["wrist_cam"],
                      "task": spec.instruction})
        obs = env.step(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=250)
    ap.add_argument("--repo_id", default="local/sim_pos_regrasp250")
    ap.add_argument("--seed", type=int, default=2_000_000)
    ap.add_argument("--off_min", type=float, default=0.008)
    ap.add_argument("--off_max", type=float, default=0.016)
    ap.add_argument("--mode", choices=["regrasp", "correct"], default="regrasp")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.mode == "correct" and args.off_min == 0.008:
        args.off_min = 0.006

    root = ROOT / args.repo_id
    if root.exists():
        if not args.overwrite:
            sys.exit(f"{root} exists (use --overwrite)")
        shutil.rmtree(root)
    env = BottleEnv()
    h, w = env.renderer.height, env.renderer.width
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, features=features(h, w), root=root,
                               robot_type="so101_follower_sim", use_videos=True, image_writer_threads=8)
    rng = np.random.default_rng(args.seed)
    saved = tried = held = failed = 0
    gq = env.qadr[5]
    while saved < args.n_episodes:
        tried += 1
        spec = env.sample_spec(rng)
        env.reset(spec)
        tgt = spec.target
        bx, by = spec.positions[tgt]
        off = rng.uniform(args.off_min, args.off_max) * rng.choice([-1, 1])
        if args.mode == "correct":
            z0 = TOP + (0.05 if rng.random() < 0.5 else 0.015)
            rad = radial(bx, by) * rng.uniform(-0.004, 0.004)
            pl = Planner(env, rng, env.home, np.zeros(3), env.home[5])
            try:
                pl.move_free(site_target(bx, by, z0, off) + np.append(rad, 0), G_OPEN, 1.4)
            except ValueError:
                continue
            run(env, pl.traj)
            tx, ty = TRAY_CENTER + rng.normal(0, 0.008, 2)
            p_now = env.data.site_xpos[env.site].copy()
            pl = Planner(env, rng, pl.q, p_now, G_OPEN)
            try:
                b = env.bottle_pos(tgt)
                cx, cy = b[0] + rng.normal(0, 0.002), b[1] + rng.normal(0, 0.002)
                pl.move_line(site_target(cx, cy, z0), rng.uniform(0.4, 0.7), n_sub=3)
                pl.move_line(site_target(cx, cy, TOP - 0.022), 0.9 if z0 > TOP + 0.03 else 0.5, n_sub=6 if z0 > TOP + 0.03 else 3)
                pl.grip(G_CLOSED, 0.6)
                pl.move_line(site_target(cx, cy, TOP + 0.05), 0.8)
                pl.move_free(site_target(tx, ty, TOP + 0.05), G_CLOSED, 1.4)
                pl.move_line(site_target(tx, ty, TOP + 0.01), 0.6, n_sub=3)
                pl.grip(G_OPEN, 0.5)
                pl.move_line(site_target(tx, ty, TOP + 0.06), 0.6, n_sub=3)
                pl.emit(env.home.copy(), 1.2)
            except ValueError:
                continue
            record(env, ds, pl.traj, spec)
            if env.success():
                ds.save_episode(); saved += 1
                if saved % 25 == 0:
                    print(f"saved {saved}/{args.n_episodes} (tried {tried})", flush=True)
            else:
                failed += 1; ds.clear_episode_buffer()
            continue
        # 1) 일부러 빗나가 닫기 (기록 안 함)
        pl = Planner(env, rng, env.home, np.zeros(3), env.home[5])
        try:
            pl.move_free(site_target(bx, by, TOP + 0.05, off), G_OPEN, 1.4)
            pl.move_line(site_target(bx, by, TOP - 0.022, off), 0.9)
            pl.grip(G_CLOSED, 0.6)
        except ValueError:
            continue
        run(env, pl.traj)
        for _ in range(5):
            env.step(env.to_lerobot(pl.q))
        if env.data.qpos[gq] > G_CLOSED + 0.15:  # 병이 집게 사이에 걸림 → 빗나간 상황이 아님
            held += 1
            continue
        # 2) 다시 잡기 (기록): 병의 현재 위치 기준
        b = env.bottle_pos(tgt)
        up = env.data.body(f"bottle_{tgt}").xmat.reshape(3, 3)[2, 2]
        if np.linalg.norm(b[:2] - np.array([bx, by])) > 0.07 or up < 0.95:  # 너무 멀리 밀렸거나 넘어짐
            failed += 1
            continue
        tx, ty = TRAY_CENTER + rng.normal(0, 0.008, 2)
        p_now = env.data.site_xpos[env.site].copy()
        pl = Planner(env, rng, pl.q, p_now, G_CLOSED)
        try:
            pl.grip(G_OPEN, rng.uniform(0.3, 0.5))
            pl.move_line(p_now + np.array([0, 0, rng.uniform(0.02, 0.035)]), 0.4, n_sub=2)
            cx, cy = b[0] + rng.normal(0, 0.002), b[1] + rng.normal(0, 0.002)
            pl.move_line(site_target(cx, cy, pl.p[2]), 0.5, n_sub=3)
            pl.move_line(site_target(cx, cy, TOP - 0.022), 0.6, n_sub=3)
            pl.grip(G_CLOSED, 0.6)
            pl.move_line(site_target(cx, cy, TOP + 0.05), 0.8)
            pl.move_free(site_target(tx, ty, TOP + 0.05), G_CLOSED, 1.4)
            pl.move_line(site_target(tx, ty, TOP + 0.01), 0.6, n_sub=3)
            pl.grip(G_OPEN, 0.5)
            pl.move_line(site_target(tx, ty, TOP + 0.06), 0.6, n_sub=3)
            pl.emit(env.home.copy(), 1.2)
        except ValueError:
            continue
        record(env, ds, pl.traj, spec)
        if env.success():
            ds.save_episode()
            saved += 1
            if saved % 25 == 0:
                print(f"saved {saved}/{args.n_episodes} (tried {tried}, held {held}, regrasp failed {failed})",
                      flush=True)
        else:
            failed += 1
            ds.clear_episode_buffer()
    ds.finalize()
    stats = {"repo_id": args.repo_id, "mode": args.mode, "episodes": saved, "tried": tried, "held_on_miss": held,
             "regrasp_failed": failed, "frames": ds.meta.total_frames, "off_mm": [args.off_min * 1e3, args.off_max * 1e3]}
    (root.parent / f"{root.name}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
