"""지시문을 바꿔도 정책이 잘 하는지 본다 (학습 때는 'put the leftmost/middle/rightmost bottle in the box' 세 문장만 사용).

같은 평가 장면(seed 10000)에서 지시문 변형만 바꿔 실행한다. 장면 i의 목표 위치는 left/middle/right를 번갈아 쓴다.

  source env.sh
  CUDA_VISIBLE_DEVICES=1 python demo/instruction_probe.py --variants exact,paraphrase_place --n 60 --out outputs/sim/instr_probe
  python demo/instruction_probe.py --summarize outputs/sim/instr_probe
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sim_runner import COLORS, DEFAULT_POLICY, SLOTS, BottleEnv, Policy, slot_colors  # noqa: E402

POS = {"left": "leftmost", "middle": "middle", "right": "rightmost"}
SIDE = {"left": "on the left", "middle": "in the middle", "right": "on the right"}
KO = {"left": "왼쪽", "middle": "가운데", "right": "오른쪽"}
MED = {"left": "blood pressure medicine", "middle": "diabetes medicine", "right": "painkiller"}

VARIANTS = {
    "exact":        ("학습 문장 그대로",       lambda s, c: f"put the {POS[s]} bottle in the box"),
    "place_into":   ("동사 바꿈",              lambda s, c: f"place the {POS[s]} bottle into the box"),
    "pick_and_put": ("문장 길게",              lambda s, c: f"pick up the {POS[s]} bottle and put it in the box"),
    "side_phrase":  ("위치 표현 바꿈",          lambda s, c: f"put the bottle {SIDE[s]} in the box"),
    "tray":         ("box → tray",             lambda s, c: f"put the {POS[s]} bottle in the tray"),
    "bring_me":     ("요청형",                 lambda s, c: f"bring me the {POS[s]} bottle"),
    "short":        ("짧게",                   lambda s, c: f"{POS[s]} bottle"),
    "color":        ("색으로 지시",             lambda s, c: f"put the {c} bottle in the box"),
    "korean":       ("한국어",                 lambda s, c: f"{KO[s]} 병을 상자에 넣어줘"),
    "medicine":     ("약 이름으로 지시",         lambda s, c: f"bring me the {MED[s]}"),
}
# 학습에 한 번도 안 쓴 문장 (scripts/instr_aug.py의 TEST, MED_TEST). 증강 모델이 '처음 보는 말'도 알아듣는지 본다.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from instr_aug import MED_TEST, TEST, render  # noqa: E402

for _i, _t in enumerate(TEST + MED_TEST):
    VARIANTS[f"unseen{_i + 1}"] = ("처음 보는 문장", lambda s, c, t=_t: render(t, POS[s]))


def run(policy, env, spec, max_steps=360):
    start = {c: env.bottle_pos(c) for c in COLORS}
    lifted = {c: False for c in COLORS}
    obs = env.reset(spec)
    policy.reset()
    success, steps = False, 0
    for steps in range(1, max_steps + 1):
        action, *_ = policy.act(obs, spec.instruction)
        obs = env.step(action)
        for c in COLORS:
            lifted[c] |= bool(env.bottle_pos(c)[2] - start[c][2] > 0.03)
        if env.success():
            for _ in range(15):
                action, *_ = policy.act(obs, spec.instruction)
                obs = env.step(action)
            success = env.success()
            break
    wrong = [c for c in COLORS if c != spec.target]
    return {"success": bool(success), "steps": steps, "lifted_target": lifted[spec.target],
            "lifted_wrong": any(lifted[c] for c in wrong), "wrong_in_tray": any(env.in_tray(c) for c in wrong)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(out: Path):
    rows = []
    for name, (desc, fn) in VARIANTS.items():
        f = out / f"{name}.jsonl"
        if not f.exists():
            continue
        rs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        n = len(rs)
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, n)
        by_slot = {s: [r["success"] for r in rs if r["slot"] == s] for s in SLOTS}
        rows.append({
            "variant": name, "desc": desc, "example": fn("left", "red"), "n": n,
            "success": k / n, "ci": [round(lo, 3), round(hi, 3)],
            "wrong_pick": sum(r["lifted_wrong"] for r in rs) / n,
            "by_slot": {s: round(float(np.mean(v)), 3) if v else None for s, v in by_slot.items()},
        })
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"{'변형':<14}{'성공률':>8}  {'95% CI':<14}{'오답 병':>7}   L / M / R   예시")
    for r in rows:
        bs = " / ".join(f"{r['by_slot'][s] * 100:.0f}" for s in SLOTS)
        print(f"{r['variant']:<14}{r['success'] * 100:7.1f}%  [{r['ci'][0] * 100:.0f}–{r['ci'][1] * 100:.0f}]%"
              f"{r['wrong_pick'] * 100:9.1f}%   {bs:<12}  {r['example']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_path", default=str(DEFAULT_POLICY))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--n", type=int, default=60, help="변형당 에피소드 수 (위치 3개를 번갈아)")
    ap.add_argument("--out", default="outputs/sim/instr_probe")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--seed", type=int, default=10_000, help="장면 seed (10000 = eval_policy.py 평가 장면)")
    args = ap.parse_args()
    if args.summarize:
        return summarize(Path(args.summarize))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = Policy(args.policy_path, "cuda", 10)
    env = BottleEnv()
    for name in args.variants.split(","):
        desc, fn = VARIANTS[name]
        path = out / f"{name}.jsonl"
        done = len(path.read_text().splitlines()) if path.exists() else 0
        rng = np.random.default_rng(args.seed)  # 기본값은 eval_policy.py와 같은 평가 장면
        with path.open("a") as fh:
            for i in range(args.n):
                spec = env.sample_spec(rng)
                if i < done:
                    continue
                slot = SLOTS[i % 3]
                color = slot_colors(spec)[slot]
                spec.target, spec.instruction = color, fn(slot, color)
                r = {"i": i, "slot": slot, "instruction": spec.instruction, **run(policy, env, spec)}
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                print(name, i, slot, "SUCCESS" if r["success"] else "fail", flush=True)


if __name__ == "__main__":
    main()
