"""정책의 실패 유형을 분류하기 위한 진단용 평가.

eval_policy.py와 같은 평가 배치(시드 10000)를 돌리면서 매 step의 그리퍼 끝 위치, 그리퍼 명령,
목표 병 위치를 기록하고 에피소드를 아래 유형으로 나눈다.
  success            : 성공
  no_pick            : 목표 병을 들어 올리지 못함 (오답 병을 집은 경우 wrong_pick)
  held_to_end        : 병을 든 채로 끝남 (놓지 않음)
  dropped_outside    : 들어 올렸지만 트레이 밖에 떨어뜨림
  other              : 그 밖 (트레이에 넣었지만 다른 병도 들어감 등)
또 마지막 그리퍼 끝 위치가 로봇 대기 자세와 사람 휴식 위치 중 어디에 가까운지 기록한다.

사용: python diag_rollout.py --policy_path ... --out ../outputs/sim/<run>/diag
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from bottle_env import COLORS, TRAY_CENTER, TRAY_HALF, BottleEnv  # noqa: E402
from eval_policy import EVAL_SEED, RENAME, to_batch  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402

HUMAN_REST = np.array([0.287, 0.0, 0.127])  # 사람 시연의 시작/끝 (리타게팅 후 그리퍼 끝 평균)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_path", required=True)
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=360)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.device = "cuda"
    policy = get_policy_class(cfg.type).from_pretrained(args.policy_path, config=cfg).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=args.policy_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"},
                                "rename_observations_processor": {"rename_map": RENAME}})
    env = BottleEnv()
    m, d = env.model, env.data
    home_ee = None
    rng = np.random.default_rng(EVAL_SEED)
    eps = []
    for ep in range(args.n_episodes):
        spec = env.sample_spec(rng)
        obs = env.reset(spec)
        if home_ee is None:
            home_ee = d.site_xpos[env.site].copy()
        policy.reset()
        start = {c: env.bottle_pos(c) for c in COLORS}
        log = {"ee": [], "grip_cmd": [], "target": []}
        lifted_any = {c: False for c in COLORS}
        for t in range(args.max_steps):
            with torch.inference_mode():
                a = post(policy.select_action(pre(to_batch(obs, spec.instruction, "cuda"))))
            a = a.squeeze(0).float().cpu().numpy()
            obs = env.step(a)
            log["ee"].append(d.site_xpos[env.site].round(4).tolist())
            log["grip_cmd"].append(round(float(a[5]), 1))
            log["target"].append(env.bottle_pos(spec.target).round(4).tolist())
            for c in COLORS:
                lifted_any[c] |= bool(env.bottle_pos(c)[2] - start[c][2] > 0.03)
            if env.success():
                break
        ee = np.array(log["ee"])
        tgt = np.array(log["target"])
        lifted = tgt[:, 2] - start[spec.target][2] > 0.03
        over_tray = np.all(np.abs(tgt[:, :2] - TRAY_CENTER) < TRAY_HALF + 0.02, axis=1)
        if env.success():
            kind = "success"
        elif not lifted.any():
            kind = "wrong_pick" if any(lifted_any[c] for c in COLORS if c != spec.target) else "no_pick"
        elif tgt[-1, 2] - start[spec.target][2] > 0.02:
            kind = "held_to_end"
        elif not env.in_tray(spec.target):
            kind = "dropped_outside"
        else:
            kind = "other"
        held_over_tray = bool(np.any(lifted & over_tray))
        # 병을 든 뒤 가장 낮게 내린 높이 (놓는 높이)
        low_carry = float(tgt[lifted, 2].min()) if lifted.any() else None
        end = ee[-1]
        r = {"episode": ep, "instruction": spec.instruction, "kind": kind,
             "held_over_tray": held_over_tray, "lowest_carry_z": low_carry,
             "max_grip_cmd_over_tray_held": float(np.max(np.array(log["grip_cmd"])[lifted & over_tray]))
             if held_over_tray else None,
             "end_near": "human_rest" if np.linalg.norm(end - HUMAN_REST) < np.linalg.norm(end - home_ee) else "robot_home",
             "end_ee": end.round(3).tolist(), "steps": len(ee)}
        eps.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        (out / f"ep{ep:03d}.json").write_text(json.dumps({**r, **log}))
    summary = {"kinds": Counter(e["kind"] for e in eps),
               "end_near": Counter(e["end_near"] for e in eps),
               "held_over_tray": sum(e["held_over_tray"] for e in eps)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in eps))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
