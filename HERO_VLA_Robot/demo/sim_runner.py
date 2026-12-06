"""복약 보조 로봇 데모용 시뮬레이션 실행기.

녹화(record_demo.py)와 실시간 서버(server.py)가 같이 쓴다.
한 에피소드를 한 step씩 진행하면서 다음을 내보낸다.
  - 화면용 고해상도 front / wrist 프레임 (정책 입력은 원래 해상도 320x240 그대로)
  - 텔레메트리: 그리퍼 끝 위치, 관절, 그리퍼 개폐, 목표 병 위치, 추론 시점과 예측 궤적(action chunk), 단계 이벤트
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from bottle_env import COLORS, FPS, TRAY_CENTER, TRAY_HALF, Y_BINS, BottleEnv, EpisodeSpec  # noqa: E402

DEFAULT_POLICY = ROOT / "outputs/sim/f_r500c250g250h1500_150000st_bs64/checkpoints/last/pretrained_model"
SLOT_WORD = {"left": "leftmost", "middle": "middle", "right": "rightmost"}
SLOTS = list(Y_BINS)  # left, middle, right
VIEW_W, VIEW_H = 640, 480


def instruction_for(slot: str) -> str:
    return f"put the {SLOT_WORD[slot]} bottle in the box"


def scene_spec(seed: int, slot: str) -> EpisodeSpec:
    """seed로 병 배치를 정하고, 지시문만 slot으로 바꾼다 (같은 seed = 같은 약장 배치)."""
    rng = np.random.default_rng(seed)
    colors = list(rng.permutation(COLORS))
    positions = {c: (rng.uniform(0.17, 0.25), rng.uniform(lo, hi)) for c, (lo, hi) in zip(colors, Y_BINS.values())}
    target = colors[SLOTS.index(slot)]
    return EpisodeSpec(positions, target, instruction_for(slot))


COLOR_KO = {"red": "빨강", "green": "초록", "blue": "파랑"}
_SLOT_WORDS = {
    "left": [r"\bleftmost\b", r"\bleft\b", "왼"],
    "middle": [r"\bmiddle\b", r"\bcent(?:er|re)\b", "가운데", "중간"],
    # 'right now / right away / all right' 같은 관용구는 위치가 아니다
    "right": [r"\brightmost\b", r"(?<!all )\bright\b(?!\s+(?:now|away|there|here|after|before)\b)", "오른"],
}
_COLOR_WORDS = {"red": [r"\bred\b", "빨"], "green": [r"\bgreen\b", "초록"], "blue": [r"\bblue\b", "파랑", "파란"]}


def find_targets(text: str, spec: EpisodeSpec, med_words: dict | None = None):
    """문장에서 병을 가리키는 단어(위치/색/약 이름)를 모두 찾는다.
    med_words: slot -> [약 이름, 별칭...]. 반환: [(문장 속 위치, slot, 종류, 찾은 단어)] (앞에서부터)."""
    import re

    low = text.lower()
    sc = slot_colors(spec)
    found = []
    for slot, pats in _SLOT_WORDS.items():
        for p in pats:
            for m in re.finditer(p, low):
                found.append((m.start(), slot, "위치", text[m.start():m.end()]))
    for color, pats in _COLOR_WORDS.items():
        slot = next(s for s, c in sc.items() if c == color)
        for p in pats:
            for m in re.finditer(p, low):
                found.append((m.start(), slot, "색", text[m.start():m.end()]))
    for slot, words in (med_words or {}).items():
        for w in words:
            if w and (i := low.find(w.lower())) >= 0:
                found.append((i, slot, "약 이름", text[i:i + len(w)]))
    # 보여 줄 때는 단어 전체를 쓴다 ('왼' -> '왼쪽')
    return sorted({(i, slot, kind, _word_at(text, i, w)) for i, slot, kind, w in found})  # 이름·별칭 겹침 제거


def _word_at(text: str, i: int, w: str) -> str:
    j = i + len(w)
    while j < len(text) and not text[j].isspace() and text[j] not in ",.!?":
        j += 1
    return text[i:j]


def parse_target(text: str, spec: EpisodeSpec, med_words: dict | None = None):
    """직접 입력한 지시문에서 '어느 병을 원하는지'를 추정한다 (성공 판정용).
    위치(왼쪽/가운데/오른쪽), 색, 약 이름 중 문장에서 가장 먼저 나온 것을 고른다. 못 찾으면 (None, None)."""
    found = find_targets(text, spec, med_words)
    if not found:
        return None, None
    return found[0][1], found[0][2]


def normalize_instruction(text: str, spec: EpisodeSpec, med_words: dict | None = None):
    """자유 문장 -> 학습 문장 ('put the {leftmost|middle|rightmost} bottle in the box').
    가리키는 병이 하나로 정해질 때만 변환한다 (서로 다른 병을 가리키는 단어가 섞이면 거절: 약을 잘못 줄 수 있으므로).
    반환: {"ok", "slot", "sent", "why", "words", "error"}"""
    found = find_targets(text, spec, med_words)
    slots = list(dict.fromkeys(f[1] for f in found))
    words = [{"word": w, "kind": k, "slot": s} for _, s, k, w in found]
    if not found:
        return {"ok": False, "words": words,
                "error": "어느 병인지 찾지 못했어요. 위치(왼쪽/가운데/오른쪽), 색, 약 이름 중 하나를 넣어 주세요."}
    if len(slots) > 1:
        return {"ok": False, "words": words,
                "error": "서로 다른 병을 가리키는 단어가 섞여 있어요: "
                         + ", ".join(f"'{w['word']}'" for w in words) + ". 하나만 남겨 주세요."}
    slot = slots[0]
    why = " + ".join(dict.fromkeys(k for _, _, k, _ in found))
    return {"ok": True, "slot": slot, "sent": instruction_for(slot), "why": why, "words": words}


def slot_colors(spec: EpisodeSpec) -> dict:
    """slot -> 병 색 (y가 큰 쪽이 로봇 기준 왼쪽)."""
    order = sorted(spec.positions, key=lambda c: -spec.positions[c][1])
    return dict(zip(SLOTS, order))


class Policy:
    def __init__(self, path: str | Path = DEFAULT_POLICY, device: str = "cuda", n_action_steps: int = 10):
        import torch

        from eval_policy import RENAME
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.factory import get_policy_class

        self.torch = torch
        self.device = device
        cfg = PreTrainedConfig.from_pretrained(str(path))
        cfg.device = device
        cfg.n_action_steps = n_action_steps
        self.cfg = cfg
        self.policy = get_policy_class(cfg.type).from_pretrained(str(path), config=cfg).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": RENAME}})
        # 예측된 action chunk 전체(정규화된 값)를 가로채서 화면에 예측 궤적으로 보여 준다
        self.last_chunk = None
        orig = self.policy._get_action_chunk

        def hooked(*a, **k):
            out = orig(*a, **k)
            self.last_chunk = out.detach()
            return out

        self.policy._get_action_chunk = hooked

    def reset(self):
        self.policy.reset()

    def act(self, obs, task):
        from eval_policy import to_batch
        from lerobot.utils.constants import ACTION

        will_infer = len(self.policy._queues[ACTION]) == 0 if hasattr(self.policy, "_queues") else True
        self.last_chunk = None
        tic = time.perf_counter()
        with self.torch.inference_mode():
            a = self.post(self.policy.select_action(self.pre(to_batch(obs, task, self.device))))
            chunk = None
            if self.last_chunk is not None:
                chunk = self.post(self.last_chunk).squeeze(0).float().cpu().numpy()  # (chunk_size, 6)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        ms = (time.perf_counter() - tic) * 1000
        return a.squeeze(0).float().cpu().numpy(), (will_infer or chunk is not None), ms, chunk


class Episode:
    """한 에피소드를 step 단위로 진행한다. next()가 (front, wrist, telemetry)를 돌려준다."""

    def __init__(self, env: BottleEnv, policy: Policy, spec: EpisodeSpec, max_steps: int = 360, hold_s: float = 1.5):
        self.env, self.policy, self.spec = env, policy, spec
        self.max_steps, self.hold = max_steps, int(hold_s * FPS)
        self.view = mujoco.Renderer(env.model, VIEW_H, VIEW_W)
        self._kin = mujoco.MjData(env.model)
        self.obs = env.reset(spec)
        policy.reset()
        self.start = {c: env.bottle_pos(c) for c in COLORS}
        self.step_i = 0
        self.phase = "approach"
        self.success_at = None
        self.done = False
        self.success = False
        self.grip_closed = False
        self.lifted = False
        self.n_infer = 0
        # 직접 입력한 지시문에서 목표 병을 못 찾은 경우: 먼저 들어 올린 병을 목표로 보고, 트레이에 들어간 병으로 판정
        self.free = spec.target is None
        self.locked = None
        self.colors = slot_colors(spec)

    @property
    def target(self) -> str:
        if not self.free:
            return self.spec.target
        if self.locked:
            return self.locked
        ee = self.env.data.site_xpos[self.env.site]
        return min(COLORS, key=lambda c: np.linalg.norm(self.env.bottle_pos(c)[:2] - ee[:2]))

    def slot_of(self, color):
        return next(s for s, c in self.colors.items() if c == color)

    def _success(self) -> bool:
        if not self.free:
            return self.env.success()
        inside = [c for c in COLORS if self.env.in_tray(c)]
        if len(inside) == 1:
            self.locked = self.locked or inside[0]
        return len(inside) == 1 and inside[0] == self.locked

    # ----- 화면 -----
    def render(self):
        out = []
        for cam in ["front", "wrist_cam"]:
            self.view.update_scene(self.env.data, camera=cam)
            out.append(self.view.render().copy())
        return out

    def project(self, p, cam="front"):
        """월드 좌표 -> front 카메라 화면 비율 좌표 (0~1)."""
        m, d = self.env.model, self.env.data
        cid = m.camera(cam).id
        pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
        pc = R.T @ (np.asarray(p) - pos)
        f = (VIEW_H / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        u = VIEW_W / 2 + f * pc[0] / -pc[2]
        v = VIEW_H / 2 - f * pc[1] / -pc[2]
        return [round(u / VIEW_W, 4), round(v / VIEW_H, 4)]

    def fk(self, joints_deg):
        """관절(LeRobot 단위) -> 그리퍼 끝 위치. 예측 chunk를 궤적으로 그릴 때 쓴다."""
        self._kin.qpos[self.env.qadr] = self.env.from_lerobot(joints_deg)
        mujoco.mj_kinematics(self.env.model, self._kin)
        return self._kin.site_xpos[self.env.site].copy()

    def scene_info(self):
        sc = slot_colors(self.spec)
        tz = 0.0
        return {
            "instruction": self.spec.instruction,
            "target_color": self.spec.target,
            "target_slot": next((s for s, c in sc.items() if c == self.spec.target), None),
            "slots": {s: {"color": c, "pos": [round(float(v), 4) for v in self.start[c]],
                          "px": self.project(self.start[c] + np.array([0, 0, 0.045]))}
                      for s, c in sc.items()},
            "tray": {"center": [float(v) for v in TRAY_CENTER], "half": TRAY_HALF,
                     "px": self.project([TRAY_CENTER[0], TRAY_CENTER[1], tz])},
            "fps": FPS,
        }

    # ----- 진행 -----
    def _update_phase(self, events, t):
        env, tgt = self.env, self.target
        if self.free and not self.locked:
            for c in COLORS:
                if env.bottle_pos(c)[2] - self.start[c][2] > 0.02:
                    self.locked = tgt = c
                    events.append({"t": t, "kind": "phase", "phase": "lift",
                                   "text": f"로봇이 고른 병: {self.slot_of(c)} ({COLOR_KO[c]})"})
        p = env.bottle_pos(tgt)
        ee = env.data.site_xpos[env.site]
        grip = float(self.obs["state"][5])
        lifted_now = p[2] - self.start[tgt][2] > 0.02
        in_tray_xy = bool(np.all(np.abs(p[:2] - TRAY_CENTER) < TRAY_HALF))
        near = np.linalg.norm(ee[:2] - p[:2]) < 0.035 and ee[2] < 0.09

        if not self.grip_closed and grip < 25 and near and self.phase != "release":  # 놓은 뒤 다시 닫는 건 파지가 아님
            self.grip_closed, self.grip_min = True, grip
            events.append({"t": t, "kind": "grip", "text": f"그리퍼 닫힘 · 병 파지 (개폐 {grip:.0f}%)"})
        elif self.grip_closed:
            self.grip_min = min(self.grip_min, grip)
        if self.grip_closed and self.lifted and grip > self.grip_min + 4:
            self.grip_closed = False
            events.append({"t": t, "kind": "grip", "text": f"그리퍼 열림 · 병 놓기 (개폐 {grip:.0f}%)"})

        new = self.phase
        if self.phase == "approach" and near:
            new = "grasp"
        if self.phase in ("approach", "grasp") and lifted_now:
            new = "lift"
            self.lifted = True
        if self.phase == "lift" and np.linalg.norm(ee[:2] - TRAY_CENTER) < 0.12:
            new = "transport"
        if self.phase in ("lift", "transport") and in_tray_xy and (not self.grip_closed or p[2] < 0.06):
            new = "release"
        if new != self.phase:
            self.phase = new
            txt = {
                "grasp": f"목표 병 도착 · 그리퍼 끝-병 거리 {np.linalg.norm(ee[:2] - p[:2]) * 1000:.0f} mm",
                "lift": f"병 들어 올림 · 높이 +{(p[2] - self.start[tgt][2]) * 100:.1f} cm",
                "transport": "트레이 쪽으로 이동",
                "release": "트레이 위에서 내려놓기",
            }[new]
            events.append({"t": t, "kind": "phase", "phase": new, "text": txt})

    def next(self):
        """한 step 진행. 끝났으면 None."""
        if self.done:
            return None
        env = self.env
        t = round(self.step_i / FPS, 4)
        events = []
        infer_ms, chunk_xyz = None, None
        if self.success_at is None or self.step_i < self.success_at + 15:
            if self.step_i < self.max_steps:
                action, inferred, ms, chunk = self.policy.act(self.obs, self.spec.instruction)
                if inferred:
                    self.n_infer += 1
                    infer_ms = round(ms, 1)
                    if chunk is not None:
                        chunk_xyz = [[round(float(v), 4) for v in self.fk(a)] for a in chunk]
                    events.append({"t": t, "kind": "infer",
                                   "text": f"VLA 추론 #{self.n_infer} · {ms:.0f} ms · 50 step 예측 중 앞 10 step 실행"})
                self.obs = env.step(action)
            self.step_i += 1
            self._update_phase(events, t)
            if self.success_at is None and self._success():
                self.success_at = self.step_i
            if self.step_i >= self.max_steps and self.success_at is None:
                self.success_at = self.step_i  # 실패여도 마무리 단계로
        else:
            self.step_i += 1
            if self.step_i == self.success_at + 16:
                self.success = self._success()
                wrong = [c for c in COLORS if c != self.target and env.in_tray(c)]
                if self.free:
                    txt = (f"완료 · {COLOR_KO[self.locked]} 병({self.slot_of(self.locked)})을 트레이에 놓음"
                           if self.success else "실패 · 트레이에 병 하나를 놓지 못함")
                elif self.success:
                    txt = "성공 · 지시한 병이 트레이 안에 있음"
                elif wrong:
                    txt = f"실패 · 다른 병({COLOR_KO[wrong[0]]})이 트레이에 들어감"
                else:
                    txt = "실패 · 시간 안에 옮기지 못함"
                events.append({"t": t, "kind": "result", "success": self.success,
                               "text": txt + f" ({self.success_at / FPS:.1f} s)"})
            if self.step_i >= self.success_at + 16 + self.hold:
                self.done = True

        ee = env.data.site_xpos[env.site]
        tcolor = self.target
        tgt = env.bottle_pos(tcolor)
        tel = {
            "t": t,
            "ee": [round(float(v), 4) for v in ee],
            "grip": round(float(self.obs["state"][5]), 1),
            "joints": [round(float(v), 1) for v in self.obs["state"][:5]],
            "bottle": [round(float(v), 4) for v in tgt],
            "phase": self.phase,
        }
        if not self.free or self.locked:
            tel["target_slot"] = self.slot_of(tcolor)
        if infer_ms is not None:
            tel["infer_ms"] = infer_ms
        if chunk_xyz is not None:
            tel["chunk"] = chunk_xyz
        if events:
            tel["events"] = events
        front, wrist = self.render()
        return front, wrist, tel
