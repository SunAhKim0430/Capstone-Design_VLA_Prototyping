"""여러 조건의 평가 결과(eval_policy.py 출력)를 모아 비교한다.

사용: python scripts/compare.py outputs/sim/r50_s1000/eval outputs/sim/r150_s1000/eval [...]
첫 번째 조건을 기준선으로 삼아 나머지 조건과 성공률 차이를 Fisher 정확 검정(양측)으로 비교한다.
"""

import json
import math
import re
import sys
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2x2 표 [[a, b], [c, d]] 의 양측 Fisher 정확 검정 p값."""
    r1, c1, n = a + b, a + c, a + b + c + d

    def prob(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)

    p_obs = prob(a)
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def load(d: Path) -> list[dict]:
    return [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines() if line]


def main():
    dirs = [Path(a) for a in sys.argv[1:]]
    if not dirs:
        sys.exit(__doc__)
    rows = []
    for d in dirs:
        res = load(d)
        n = len(res)
        k = sum(r["success"] for r in res)
        rows.append({
            "name": d.parent.name if d.name == "eval" else f"{d.parent.name}/{d.name}", "n": n, "k": k,
            "pick": sum(r["lifted_target"] for r in res) / n,
            "wrong": sum(r["lifted_wrong"] for r in res) / n,
        })
    table("시드별", rows)
    # 같은 조건(이름에서 _s<seed> 앞부분)의 시드를 합친 결과
    pooled: dict[str, dict] = {}
    for r in rows:
        key = re.sub(r"_s\d+(?=/|$)", "", r["name"])
        g = pooled.setdefault(key, {"name": key, "n": 0, "k": 0, "pick_n": 0.0, "wrong_n": 0.0})
        g["n"] += r["n"]
        g["k"] += r["k"]
        g["pick_n"] += r["pick"] * r["n"]
        g["wrong_n"] += r["wrong"] * r["n"]
    if len(pooled) < len(rows):
        groups = [{**g, "pick": g["pick_n"] / g["n"], "wrong": g["wrong_n"] / g["n"]} for g in pooled.values()]
        table("조건별 (시드 합산)", groups)


def table(title: str, rows: list[dict]):
    base = rows[0]
    print(f"\n== {title} (기준: {base['name']})")
    print(f"{'조건':<42}{'성공':>9}{'성공률':>8}{'95% CI':>16}{'정답병 집기':>11}{'오답병 집기':>11}{'p (vs 기준)':>13}")
    for r in rows:
        lo, hi = wilson(r["k"], r["n"])
        p = "-" if r is base else f"{fisher_two_sided(r['k'], r['n'] - r['k'], base['k'], base['n'] - base['k']):.4f}"
        print(f"{r['name']:<42}{r['k']:>4}/{r['n']:<4}{r['k'] / r['n']:>8.0%}  [{lo:.2f}, {hi:.2f}]"
              f"{r['pick']:>11.0%}{r['wrong']:>11.0%}{p:>13}")


if __name__ == "__main__":
    main()
