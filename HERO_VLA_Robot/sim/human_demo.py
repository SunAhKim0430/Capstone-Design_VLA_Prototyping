"""시뮬레이터 안의 "사람 손" 시연 → 손 pose 추정 → SO-101 리타게팅.

실제 파이프라인(D405 영상 → HaMeR/WiLoR 손 pose + depth → IK → 로봇 행동)을 실제 영상 수집 전에
끝까지 돌려보기 위한 대역(stand-in)이다. 단계별 대응:

  실제                              | 여기(시뮬레이션)
  ----------------------------------+------------------------------------------------
  사람이 병을 옮기는 D405 영상       | HumanEnv: 스크립트로 움직이는 손 모델 + 고정 카메라 렌더
  HaMeR/WiLoR + depth → 손 keypoint | estimate_hand(): 손끝 위치 정답에 HaMeR/depth 수준의 잡음,
                                    |   검출 실패, 카메라 보정 오차를 넣고 평활화
  keypoint → 로봇 행동               | retarget(): 쥐는 점 → 그리퍼 기준점(IK), 손 벌림 → 그리퍼 값

손 모델은 보이기만 하고 물리 충돌은 하지 않는다. 손이 쥔 병은 코드에서 손에 붙여 옮긴다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import BOTTLE_HALF_H, COLORS, FPS, TRAY_CENTER, BottleEnv, EpisodeSpec  # noqa: E402

SCENE_HUMAN = Path(__file__).parent / "so101_model" / "scene_human.xml"
FINGERS = ["f_index", "f_middle", "f_ring", "f_pinky"]
TIPS = ["index_tip", "middle_tip", "ring_tip", "pinky_tip"]
SHOULDER = np.array([0.60, 0.0])  # 사람 어깨 위치 (작업대 건너편). 손 방향(yaw)을 정한다.
GRASP_Z = 0.035  # 쥘 때 쥐는 점 높이 (병 중심 0.03 근처)
OPEN_ANGLE = 0.55  # 손가락을 다 폈을 때 관절 각 (rad)

# 손 벌림(m) → 그리퍼(rad) 대응. 병을 쥐었을 때 약 0.051, 다 폈을 때 약 0.11
AP_CLOSED, AP_OPEN = 0.056, 0.10
G_CLOSED, G_OPEN = -0.15, 1.2  # bottle_env.expert_plan 과 같은 값


@dataclass
class HandFrame:
    pos: np.ndarray  # 쥐는 점 (world)
    yaw: float
    closure: float  # 0 = 다 편 손, 1 = 쥔 손


class HumanEnv(BottleEnv):
    """로봇은 대기 자세로 두고 사람 손이 과제를 수행하는 장면."""

    def __init__(self, width: int = 320, height: int = 240, aligned: bool = False):
        """aligned=True: 수집 규칙을 로봇 시연에 맞춘다 — 손을 로봇 대기 위치 근처에서 시작/끝,
        로봇과 같은 높이(트레이 위 약 1cm)에서 놓기, 로봇과 비슷한 속도."""
        self.aligned = aligned
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_HUMAN))
        self._init_common(width, height)
        m = self.model
        self.mocap = m.body("hand").mocapid[0]
        self.f_adr = np.array([m.joint(f).qposadr[0] for f in FINGERS])
        self.f_dof = np.array([m.joint(f).dofadr[0] for f in FINGERS + ["f_thumb"]])
        self.t_adr = m.joint("f_thumb").qposadr[0]
        self.carry: tuple[str, np.ndarray] | None = None
        d = self._ik_data
        d.qpos[self.qadr] = self.home
        mujoco.mj_kinematics(self.model, d)
        self.home_ee = d.site_xpos[self.site].copy()  # 로봇 대기 자세의 그리퍼 끝 위치

    def reset(self, spec: EpisodeSpec, hand: HandFrame | None = None) -> dict:
        self.carry = None
        super().reset(spec)  # mocap 위치도 초기화되므로 손은 그 뒤에 놓는다
        if hand is not None:
            self._pose_hand(hand)
            mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def _pose_hand(self, h: HandFrame):
        d = self.data
        d.mocap_pos[self.mocap] = h.pos
        d.mocap_quat[self.mocap] = [np.cos(h.yaw / 2), 0, 0, np.sin(h.yaw / 2)]
        a = OPEN_ANGLE * (1 - h.closure)
        d.qpos[self.f_adr] = -a
        d.qpos[self.t_adr] = a
        d.qvel[self.f_dof] = 0

    def _hold_bottle(self):
        if self.carry is None:
            return
        color, off = self.carry
        adr = self.model.joint(f"bottle_{color}").qposadr[0]
        dadr = self.model.joint(f"bottle_{color}").dofadr[0]
        self.data.qpos[adr: adr + 3] = self.data.mocap_pos[self.mocap] + off
        self.data.qpos[adr + 3: adr + 7] = [1, 0, 0, 0]
        self.data.qvel[dadr: dadr + 6] = 0

    def step_hand(self, h: HandFrame, grab: str | None, release: bool) -> dict:
        """손을 h 자세로 옮기고 시뮬레이션을 한 제어 주기만큼 진행한다."""
        if grab is not None and self.carry is None:
            self.carry = (grab, self.bottle_pos(grab) - h.pos)
        if release:
            self.carry = None
        self.data.ctrl[:] = self.home
        for _ in range(self.n_sub):
            self._pose_hand(h)
            self._hold_bottle()
            mujoco.mj_step(self.model, self.data)
        self._pose_hand(h)
        self._hold_bottle()
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def keypoints(self) -> dict:
        """손끝 keypoint 정답 (world). HaMeR가 내는 21개 keypoint 중 쓰는 것만."""
        d = self.data
        return {"thumb": d.site("thumb_tip").xpos.copy(),
                "fingers": np.mean([d.site(t).xpos for t in TIPS], axis=0)}

    # ---------- 사람 손 시연 (스크립트) ----------
    def human_plan_for(self, spec: EpisodeSpec, rng: np.random.Generator):
        self.spec = spec
        return self.human_plan(rng)

    def human_plan(self, rng: np.random.Generator) -> list[tuple[HandFrame, str | None, bool]]:
        """사람처럼 움직이는 손 궤적. (손 자세, 이 프레임에 쥘 병, 이 프레임에 놓기) 목록."""
        assert self.spec is not None
        bx, by = self.spec.positions[self.spec.target]
        bx += rng.normal(0, 0.003)
        by += rng.normal(0, 0.003)
        tx, ty = TRAY_CENTER + rng.normal(0, 0.008, 2)
        hover = GRASP_Z + rng.uniform(0.05, 0.07)
        carry_z = GRASP_Z + rng.uniform(0.085, 0.10)  # 들고 갈 때 다른 병 위로 지나갈 높이
        rest = np.array([rng.uniform(0.28, 0.31), rng.uniform(-0.05, 0.05), rng.uniform(0.11, 0.13)])
        speed = rng.uniform(0.8, 1.2)  # 사람마다 다른 속도
        release_z, rest_c = GRASP_Z + 0.012, 0.3
        if self.aligned:
            r_dir = np.array([self.home_ee[0] - 0.0388, self.home_ee[1], 0.0])
            r_dir /= np.linalg.norm(r_dir)
            rest = self.home_ee + 0.008 * r_dir + rng.normal(0, 0.008, 3)  # 리타게팅 후 로봇 대기 위치가 되도록  # 로봇 그리퍼 대기 위치
            speed *= 1.5
            release_z, rest_c = GRASP_Z + 0.035, 0.45  # 로봇처럼 병 바닥이 트레이 위 약 3cm일 때 놓음

        out: list[tuple[HandFrame, str | None, bool]] = []
        cur = {"p": rest.copy(), "c": rest_c}

        def yaw_of(p):
            return float(np.arctan2(p[1] - SHOULDER[1], p[0] - SHOULDER[0]))

        def seg(p_to, c_to, dur, arc=0.0, grab=None, release=False):
            n = max(2, int(dur * speed * FPS * rng.uniform(0.9, 1.1)))
            p0, c0 = cur["p"].copy(), cur["c"]
            for i in range(1, n + 1):
                s = i / n
                s = 10 * s**3 - 15 * s**4 + 6 * s**5  # minimum jerk
                p = p0 + s * (p_to - p0)
                p[2] += arc * np.sin(np.pi * s)
                p += rng.normal(0, 0.0007, 3)  # 손 떨림
                c = c0 + s * (c_to - c0)
                out.append((HandFrame(p, yaw_of(p), float(c)),
                            grab if i == n else None, release and i == 1))
            cur["p"], cur["c"] = np.asarray(p_to, float), c_to

        mode = getattr(self, "correct_mode", None)
        if mode is None:
            seg(np.array([bx, by, hover]), 0.0, 0.9)
            seg(np.array([bx, by, GRASP_Z]), 0.0, 0.5)
        else:
            # 교정 시연 (sim/gen_regrasp.py의 로봇 교정 시연과 같은 상황을 사람 손으로).
            # 기록은 어긋난 상태에서 시작한다: 어긋나게 다가가는 구간은 넣지 않는다.
            r = np.array([bx - 0.0388, by]); r /= np.linalg.norm(r)  # 로봇 기준 반지름 방향
            t = np.array([-r[1], r[0]])  # 좌우(병을 감싸는) 방향
            lo, hi = self.off_range
            off = t * rng.uniform(lo, hi) * rng.choice([-1, 1])
            if mode == "correct":  # 닫기 전: 병 위에서 좌우로 어긋남 → 정렬 → 내려가 잡기
                off = off + r * rng.uniform(-0.004, 0.004)
                high = rng.random() < 0.5
                z0 = GRASP_Z + (rng.uniform(0.05, 0.07) if high else 0.037)
                cur["p"], cur["c"] = np.array([bx + off[0], by + off[1], z0]), 0.0
                seg(np.array([bx, by, z0]), 0.0, rng.uniform(0.4, 0.7))
                seg(np.array([bx, by, GRASP_Z]), 0.0, 0.9 if high else 0.5)
            else:  # regrasp: 빗나가 닫은 상태 → 펴기 → 들기 → 다시 맞추기 → 내려가 잡기
                lift = GRASP_Z + rng.uniform(0.02, 0.035)
                cur["p"], cur["c"] = np.array([bx + off[0], by + off[1], GRASP_Z]), 1.0
                seg(cur["p"].copy(), 0.0, rng.uniform(0.3, 0.5))
                seg(np.array([bx + off[0], by + off[1], lift]), 0.0, 0.4)
                seg(np.array([bx, by, lift]), 0.0, 0.5)
                seg(np.array([bx, by, GRASP_Z]), 0.0, 0.6)
        seg(np.array([bx, by, GRASP_Z]), 1.0, 0.35, grab=self.spec.target)
        seg(np.array([bx, by, carry_z]), 1.0, 0.5)
        seg(np.array([tx, ty, carry_z]), 1.0, 0.9, arc=rng.uniform(0.0, 0.02))
        seg(np.array([tx, ty, release_z]), 1.0, 0.45)
        seg(np.array([tx, ty, release_z]), 0.0, 0.25, release=True)
        seg(np.array([tx, ty, carry_z]), 0.0, 0.4)
        seg(rest + rng.normal(0, 0.01 if not self.aligned else 0.005, 3), rest_c, 0.8)
        return out


# ---------- 손 pose 추정 (HaMeR + depth 대역) ----------
@dataclass
class EstimatorNoise:
    jitter: float = 0.002  # 프레임마다 keypoint 잡음 (m)
    depth_bias: float = 0.005  # 에피소드마다 카메라 깊이 방향 오차 (m)
    calib_pos: float = 0.003  # 카메라-로봇 보정 위치 오차 (m)
    calib_rot_deg: float = 1.0  # 카메라-로봇 보정 회전 오차 (도)
    dropout: float = 0.03  # 손 검출 실패 비율
    smooth: int = 5  # 평활화 창 크기 (프레임)
    raw: bool = False  # True면 가공 없음: 검출 실패는 직전 값 유지(보간 X), 평활화 X, 고정 집게 8mm 보정 X


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, np.radians(deg))
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def estimate_hand(kps: list[dict], cam_pos: np.ndarray, cam_mat: np.ndarray,
                  rng: np.random.Generator, noise: EstimatorNoise) -> tuple[np.ndarray, np.ndarray, int]:
    """keypoint 정답 → (쥐는 점 [T,3] world, 손 벌림 [T], 검출 실패 프레임 수).

    실제로는 카메라 좌표계에서 keypoint를 얻고, 보정된 외부 파라미터로 로봇 좌표계로 옮긴다.
    여기서는 그 과정의 오차(깊이 편향, 프레임 잡음, 보정 오차, 검출 실패)를 흉내 낸다.
    """
    R_wc = cam_mat  # 카메라 → world 회전 (열 = 카메라 축)
    bias_c = np.array([0, 0, rng.normal(0, noise.depth_bias)])  # 카메라 광축 방향 편향
    R_err = _rot(rng.normal(size=3), rng.normal(0, noise.calib_rot_deg))
    t_err = rng.normal(0, noise.calib_pos, 3)

    T = len(kps)
    grasp, ap = np.full((T, 3), np.nan), np.full(T, np.nan)
    dropped = 0
    for t, kp in enumerate(kps):
        if rng.random() < noise.dropout:
            dropped += 1
            continue
        pts = {}
        for k in ("thumb", "fingers"):
            pc = R_wc.T @ (kp[k] - cam_pos) + bias_c + rng.normal(0, noise.jitter, 3)  # 카메라 좌표 추정값
            pts[k] = R_err @ (R_wc @ pc) + cam_pos + t_err  # 오차 있는 보정으로 world 복원
        grasp[t] = (pts["thumb"] + pts["fingers"]) / 2
        ap[t] = np.linalg.norm(pts["thumb"] - pts["fingers"])
    idx = np.arange(T)
    ok = ~np.isnan(ap)
    if noise.raw:  # 가공 없음: 검출 실패 프레임은 직전 값을 그대로 쓴다
        last = int(np.argmax(ok))
        for t in range(T):
            if ok[t]:
                last = t
            else:
                grasp[t], ap[t] = grasp[last], ap[last]
        return grasp, ap, dropped
    # 검출 실패 프레임은 선형 보간
    for j in range(3):
        grasp[:, j] = np.interp(idx, idx[ok], grasp[ok, j])
    ap = np.interp(idx, idx[ok], ap[ok])
    # 평활화 (이동 평균, 가장자리는 반사)
    if noise.smooth > 1:
        k = noise.smooth
        w = np.ones(k) / k
        pad = k // 2
        grasp = np.stack([np.convolve(np.pad(grasp[:, j], pad, mode="edge"), w, "valid") for j in range(3)], 1)
        ap = np.convolve(np.pad(ap, pad, mode="edge"), w, "valid")
    return grasp, ap, dropped


# ---------- 리타게팅: 손 → SO-101 관절 ----------
def site_target(p: np.ndarray) -> np.ndarray:
    """쥐는 점 → 그리퍼 기준점. 고정 집게가 안쪽이라 반지름 방향으로 8mm 안쪽을 겨눈다 (expert_plan과 같음)."""
    r = np.array([p[0] - 0.0388, p[1]])
    r /= np.linalg.norm(r) + 1e-9
    return np.array([p[0] - 0.008 * r[0], p[1] - 0.008 * r[1], p[2]])


def retarget(robot: BottleEnv, grasp: np.ndarray, ap: np.ndarray, raw: bool = False) -> tuple[np.ndarray, int]:
    """→ 관절 궤적 [T,6] (라디안), IK 실패 프레임 수. 실패하면 직전 자세를 유지한다."""
    q = robot.home.copy()
    tilts = np.radians(np.arange(0, 85, 5))
    last = 0
    out, fails = [], 0
    for p, a in zip(grasp, ap):
        # 직전 프레임의 자세/기울기에서 시작해 가까운 기울기부터 시도 (궤적이 매끄럽고 빠름)
        order = np.argsort(np.abs(np.arange(len(tilts)) - last), kind="stable")
        for i in order:
            qn, ok = robot._ik_pitch(p if raw else site_target(p), tilts[i], q, iters=60)
            if ok:
                q, last = qn, i
                break
        else:
            fails += 1  # 닿지 않는 위치: 직전 자세 유지
        q = q.copy()
        q[4] = 0.0
        q[5] = G_CLOSED + np.clip((a - AP_CLOSED) / (AP_OPEN - AP_CLOSED), 0, 1) * (G_OPEN - G_CLOSED)
        out.append(q)
    return np.array(out), fails


def run_human_episode(henv: HumanEnv, robot: BottleEnv, spec: EpisodeSpec, rng: np.random.Generator,
                      noise: EstimatorNoise, record: bool = True) -> dict:
    """사람 손 시연 1개 → 영상 프레임, 추정 pose, 리타게팅된 관절 궤적."""
    plan = henv.human_plan_for(spec, rng)
    obs = henv.reset(spec, plan[0][0])
    frames, kps = [], []
    for hf, grab, release in plan:
        if record:
            frames.append(obs["front"])
        kps.append(henv.keypoints())
        obs = henv.step_hand(hf, grab, release)
    human_success = henv.success()
    cam = henv.model.camera("front").id
    grasp, ap, dropped = estimate_hand(kps, henv.data.cam_xpos[cam].copy(),
                                       henv.data.cam_xmat[cam].reshape(3, 3).copy(), rng, noise)
    q, ik_fail = retarget(robot, grasp, ap, raw=noise.raw)
    return {"frames": frames, "q": q, "human_success": human_success,
            "dropped": dropped, "ik_fail": ik_fail, "grasp": grasp, "ap": ap}


def replay_on_robot(robot: BottleEnv, spec: EpisodeSpec, q: np.ndarray) -> bool:
    """리타게팅된 관절 궤적을 실제(시뮬) 로봇으로 그대로 재생해 과제를 해내는지 확인한다."""
    robot.reset(spec)
    for qt in q:
        robot.step(robot.to_lerobot(qt))
    for _ in range(int(1.0 * FPS)):
        robot.step(robot.to_lerobot(q[-1]))
    return robot.success()


__all__ = ["HumanEnv", "EstimatorNoise", "estimate_hand", "retarget", "run_human_episode",
           "replay_on_robot", "COLORS", "BOTTLE_HALF_H"]
