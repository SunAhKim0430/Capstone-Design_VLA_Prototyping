"""같은 장면에서 지시문만 바꿔 정책이 다른 병으로 가는지 본다 (언어를 실제로 쓰는지 확인).
사용: python lang_probe.py <policy_path> [장면 수]
"""
import sys
from collections import Counter

import numpy as np
import torch

from bottle_env import COLORS, BottleEnv
from eval_policy import RENAME, to_batch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.factory import get_policy_class

path = sys.argv[1]
n_scenes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
human_mode = len(sys.argv) > 3 and sys.argv[3] == "human"  # 사람 데이터처럼 입력: 손목 검은 화면 + [human] 태그
cfg = PreTrainedConfig.from_pretrained(path)
cfg.device = "cuda"
policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={
    "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": RENAME}})
env = BottleEnv()
rng = np.random.default_rng(777)
slots = {"leftmost": "left", "middle": "middle", "rightmost": "right"}
res = Counter()
for s in range(n_scenes):
    spec = env.sample_spec(rng)
    by_slot = {}
    ys = sorted(COLORS, key=lambda c: -spec.positions[c][1])
    by_slot = {"leftmost": ys[0], "middle": ys[1], "rightmost": ys[2]}
    instrs = [(f"put the {c} bottle in the box", c, "color") for c in COLORS] + \
             [(f"put the {w} bottle in the box", by_slot[w], "position") for w in slots]
    for text, target, mode in instrs:
        spec.instruction, spec.target = text, target
        obs = env.reset(spec)
        policy.reset()
        best = (9, None)
        for t in range(150):
            with torch.inference_mode():
                o = dict(obs, wrist_cam=np.zeros_like(obs["wrist_cam"])) if human_mode else obs
                a = post(policy.select_action(pre(to_batch(o, ("[human] " if human_mode else "") + text, "cuda"))))
                a = a.squeeze(0).float().cpu().numpy()
            obs = env.step(a)
            p = env.data.site_xpos[env.site]
            if p[2] < 0.06:
                for c in COLORS:
                    dist = np.linalg.norm(p[:2] - np.array(spec.positions[c]))
                    if dist < best[0]:
                        best = (dist, c)
        res[(mode, "target" if best[1] == target else ("none" if best[1] is None else "other"))] += 1
    print(s, dict(res), flush=True)
for mode in ["color", "position"]:
    tot = sum(v for k, v in res.items() if k[0] == mode)
    print(mode, "정답 병으로 내려감", res[(mode, "target")], "/", tot)
