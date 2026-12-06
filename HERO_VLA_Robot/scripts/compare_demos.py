"""로봇 시연과 (리타게팅된) 사람 시연의 동작 분포를 비교한다.

사용: python scripts/compare_demos.py [데이터셋 repo_id]   (기본 local/sim_cotrain_r50_h250)
지시문의 "[human]" 태그로 사람/로봇을 구분하고, 그리퍼 끝(gripperframe) 위치를 정기구학으로 계산해
시작·끝 위치, 집기/놓기 높이와 위치, 길이, 속도, 그리퍼 값 등을 비교한다.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from bottle_env import BottleEnv  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402

P = Path(__file__).resolve().parents[1]
repo = sys.argv[1] if len(sys.argv) > 1 else "local/sim_cotrain_r50_h250"
meta = LeRobotDatasetMetadata(repo, root=P / "data" / repo)
df = pd.concat(pd.read_parquet(f) for f in sorted((P / "data" / repo / "data").rglob("*.parquet")))
tasks = meta.tasks
task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])} if hasattr(tasks, "index") else None
env = BottleEnv()
m, d = env.model, env._ik_data


def ee(q_lr):
    d.qpos[env.qadr] = env.from_lerobot(q_lr)
    mujoco.mj_kinematics(m, d)
    return d.site_xpos[env.site].copy()


rows = []
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    st = np.stack(g["observation.state"].to_numpy())
    ac = np.stack(g["action"].to_numpy())
    human = task_of[int(g["task_index"].iloc[0])].startswith("[human]")
    pos = np.array([ee(s) for s in st])
    grip = ac[:, 5]
    closed = grip < 20
    t_close = int(np.argmax(closed)) if closed.any() else -1
    after = np.where(~closed[t_close:])[0] if t_close >= 0 else []
    t_open = t_close + int(after[0]) if len(after) else -1
    v = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 30
    rows.append({
        "src": "human" if human else "robot", "len_s": len(g) / 30,
        "start_x": pos[0, 0], "start_y": pos[0, 1], "start_z": pos[0, 2],
        "end_x": pos[-1, 0], "end_y": pos[-1, 1], "end_z": pos[-1, 2],
        "grip_start": grip[0], "grip_end": grip[-1], "grip_min": grip.min(), "grip_max": grip.max(),
        "close_z": pos[t_close, 2] if t_close >= 0 else np.nan,
        "release_z": pos[t_open, 2] if t_open >= 0 else np.nan,
        "release_x": pos[t_open, 0] if t_open >= 0 else np.nan,
        "release_y": pos[t_open, 1] if t_open >= 0 else np.nan,
        "close_to_open_s": (t_open - t_close) / 30 if t_open >= 0 else np.nan,
        "n_close_events": int(np.sum(np.diff(closed.astype(int)) == 1)),
        "speed_mean": v.mean(), "speed_p95": np.percentile(v, 95),
        "act_minus_state_deg": np.abs(ac[:, :5] - st[:, :5]).mean(),
        "wrist_flex_mean": st[:, 3].mean(),
    })
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r.groupby("src").agg(["mean", "std"]).T.round(3).to_string())
