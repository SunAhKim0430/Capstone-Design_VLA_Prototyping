"""SO-101 색깔/위치 지정 병 옮기기 MuJoCo 환경.

- 관측: front / wrist 카메라 RGB, 관절 상태 6개
- 행동: 관절 목표값 6개. 실물 LeRobot SO-101(use_degrees=True)과 같은 단위를 쓴다.
  앞 5개는 degree, gripper는 0(닫힘)~100(열림) 퍼센트.
- 과제: 지시문이 가리키는 병 하나를 트레이(전달 구역)에 넣는다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

SCENE = Path(__file__).parent / "so101_model" / "scene_bottles.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COLORS = ["red", "green", "blue"]
FPS = 30
BOTTLE_HALF_H = 0.03
TRAY_CENTER = np.array([0.15, 0.21])
TRAY_HALF = 0.05

# 지시문 종류: position(기본, 위치 지시만) | both(색/위치 반반, 2026-11-14 이전 실험들)
TASK_MODE = os.environ.get("SIM_TASK", "position")

# 위치 지시용 y 구간 (로봇 기준 왼쪽 = +y)
Y_BINS = {"left": (0.06, 0.11), "middle": (-0.025, 0.025), "right": (-0.11, -0.06)}


@dataclass
class EpisodeSpec:
    positions: dict  # color -> (x, y)
    target: str  # color of the target bottle
    instruction: str


class BottleEnv:
    def __init__(self, width: int = 320, height: int = 240):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self._init_common(width, height)

    def _init_common(self, width: int, height: int):
        # 카메라 설정 실험용: SIM_CAM=zoom 이면 고정 카메라 화각을 좁히고(48→37도, 작업 영역이 화면을 채움)
        # 해상도를 512x384로 올린다. 데이터 생성과 평가에서 같은 값을 써야 한다.
        if os.environ.get("SIM_CAM", "default") == "zoom":
            self.model.cam_fovy[self.model.camera("front").id] = 37.0
            width, height = 512, 384
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.n_sub = int(round(1.0 / FPS / self.model.opt.timestep))
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([self.model.joint(j).dofadr[0] for j in JOINTS])
        self.glo, self.ghi = self.model.jnt_range[self.model.joint("gripper").id]
        self.site = self.model.site("gripperframe").id
        self.spec: EpisodeSpec | None = None
        self._ik_data = mujoco.MjData(self.model)
        self._lim = self.model.jnt_range[[self.model.joint(j).id for j in JOINTS[:4]]]
        # 대기 자세 (라디안): 작업 영역 오른쪽 뒤 (카메라에서 병을 가리지 않음), 그리퍼 반쯤 열림
        self.home = self.ik([0.10, -0.12, 0.10], np.array([0, 0, 0, 1.3, 0, 0.0]))
        self.home[4], self.home[5] = 0.0, 0.6

    # ---------- 단위 변환 (라디안 <-> LeRobot 단위) ----------
    def to_lerobot(self, q: np.ndarray) -> np.ndarray:
        out = np.degrees(q).astype(np.float32)
        out[5] = (q[5] - self.glo) / (self.ghi - self.glo) * 100.0
        return out

    def from_lerobot(self, a: np.ndarray) -> np.ndarray:
        q = np.radians(np.asarray(a, dtype=np.float64))
        q[5] = self.glo + np.clip(a[5], 0, 100) / 100.0 * (self.ghi - self.glo)
        return q

    # ---------- 에피소드 ----------
    def sample_spec(self, rng: np.random.Generator, mode: str | None = None) -> EpisodeSpec:
        colors = list(rng.permutation(COLORS))
        positions = {}
        for color, (lo, hi) in zip(colors, Y_BINS.values()):
            positions[color] = (rng.uniform(0.17, 0.25), rng.uniform(lo, hi))
        mode = mode or (str(rng.choice(["color", "position"])) if TASK_MODE == "both" else TASK_MODE)
        if mode == "color":
            target = str(rng.choice(COLORS))
            instruction = f"put the {target} bottle in the box"
        else:
            slot = str(rng.choice(list(Y_BINS)))
            target = colors[list(Y_BINS).index(slot)]
            word = {"left": "leftmost", "middle": "middle", "right": "rightmost"}[slot]
            instruction = f"put the {word} bottle in the box"
        return EpisodeSpec(positions, target, instruction)

    def reset(self, spec: EpisodeSpec) -> dict:
        self.spec = spec
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.home
        self.data.ctrl[:] = self.home
        for color, (x, y) in spec.positions.items():
            adr = self.model.joint(f"bottle_{color}").qposadr[0]
            self.data.qpos[adr : adr + 7] = [x, y, BOTTLE_HALF_H + 0.001, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):  # 안정화
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def step(self, action_lerobot: np.ndarray) -> dict:
        self.data.ctrl[:] = self.from_lerobot(action_lerobot)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def observe(self) -> dict:
        obs = {"state": self.to_lerobot(self.data.qpos[self.qadr].copy())}
        for cam in ["front", "wrist_cam"]:
            self.renderer.update_scene(self.data, camera=cam)
            obs[cam] = self.renderer.render().copy()
        return obs

    def bottle_pos(self, color: str) -> np.ndarray:
        return self.data.body(f"bottle_{color}").xpos.copy()

    def in_tray(self, color: str) -> bool:
        p = self.bottle_pos(color)
        return bool(np.all(np.abs(p[:2] - TRAY_CENTER) < TRAY_HALF) and p[2] < 0.08)

    def success(self) -> bool:
        assert self.spec is not None
        others = [c for c in COLORS if c != self.spec.target]
        return self.in_tray(self.spec.target) and not any(self.in_tray(c) for c in others)

    # ---------- 스크립트 전문가 (시뮬레이션 시연 데이터 생성용) ----------
    def _ik_pitch(self, target_pos, tilt, q0, iters=200):
        """그리퍼 끝 위치 3개 + 접근축의 수직 기울기 1개 = 4 조건을 관절 4개로 푼다."""
        m, d = self.model, self._ik_data
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        cols = self.dadr[:4]
        az_t = -np.cos(tilt)
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            a = d.site_xmat[self.site].reshape(3, 3)[:, 0]
            e = np.append(target_pos - d.site_xpos[self.site], az_t - a[2])
            if np.abs(e).max() < 2e-4:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp[:, cols], [np.cross(jr[:, c], a)[2] for c in cols]])
            q[:4] = np.clip(q[:4] + J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(4), e),
                            self._lim[:, 0], self._lim[:, 1])
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        a = d.site_xmat[self.site].reshape(3, 3)[:, 0]
        ok = np.linalg.norm(d.site_xpos[self.site] - target_pos) < 2e-3 and abs(a[2] - az_t) < 0.01
        return q, ok

    def ik(self, target_pos, q0) -> np.ndarray:
        """닿는 범위에서 가장 수직에 가까운 자세로 target_pos에 그리퍼 끝을 놓는다."""
        seeds = [np.asarray(q0, float), np.array([0, 0, 0, 1.3, 0, 0.0]), np.array([0, -0.5, 0.5, 1.0, 0, 0.0])]
        for tilt_deg in range(0, 85, 5):
            for seed in seeds:
                q, ok = self._ik_pitch(np.asarray(target_pos, float), np.radians(tilt_deg), seed)
                if ok:
                    return q
        raise ValueError(f"IK unreachable: {target_pos}")

    def expert_plan(self, rng: np.random.Generator) -> list[np.ndarray]:
        """목표 병을 집어 트레이에 놓는 관절 목표 궤적 (라디안, 매 제어 step)."""
        assert self.spec is not None
        bx, by = self.spec.positions[self.spec.target]
        bx += rng.normal(0, 0.003)
        by += rng.normal(0, 0.003)
        top = 2 * BOTTLE_HALF_H
        g_open, g_closed = 1.2, -0.15
        tx, ty = TRAY_CENTER + rng.normal(0, 0.008, 2)

        def site_target(cx, cy, z):
            # 집게는 반지름 방향으로 벌어지고 고정 집게가 안쪽에 있다.
            # 병 중심이 두 집게 사이에 오도록 기준점을 병 중심보다 8mm 안쪽으로 잡는다.
            r = np.array([cx - 0.0388, cy])
            r /= np.linalg.norm(r)
            return np.array([cx - 0.008 * r[0], cy - 0.008 * r[1], z])

        traj: list[np.ndarray] = []
        state = {"q": self.home.copy(), "p": None, "g": self.home[5]}

        def emit(q_to, dur):
            n = max(1, int(dur * FPS * rng.uniform(0.9, 1.1)))
            q_from = state["q"]
            for i in range(1, n + 1):
                s = i / n
                s = s * s * (3 - 2 * s)  # smoothstep
                traj.append(q_from + s * (q_to - q_from))
            state["q"] = q_to.copy()

        def move_free(p, g, dur):  # 관절 공간 보간 (공중 이동)
            q = self.ik(p, state["q"])
            q[4], q[5] = 0.0, g
            emit(q, dur)
            state["p"], state["g"] = p, g

        def move_line(p, dur, n_sub=6):  # 직선 경로 (집기/놓기 접근)
            p0 = state["p"]
            for k in range(1, n_sub + 1):
                q = self.ik(p0 + (p - p0) * k / n_sub, state["q"])
                q[4], q[5] = 0.0, state["g"]
                emit(q, dur / n_sub)
            state["p"] = p

        def grip(g, dur):
            q = state["q"].copy()
            q[5] = g
            emit(q, dur)
            state["g"] = g

        move_free(site_target(bx, by, top + 0.05), g_open, 1.4)
        move_line(site_target(bx, by, top - 0.022), 0.9)
        grip(g_closed, 0.6)
        move_line(site_target(bx, by, top + 0.05), 0.8)
        move_free(site_target(tx, ty, top + 0.05), g_closed, 1.4)
        move_line(site_target(tx, ty, top + 0.01), 0.6, n_sub=3)
        grip(g_open, 0.5)
        move_line(site_target(tx, ty, top + 0.06), 0.6, n_sub=3)
        emit(self.home.copy(), 1.2)
        return traj
