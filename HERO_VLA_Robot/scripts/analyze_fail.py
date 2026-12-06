"""실패 원인 진단: eval_policy.py --diag 결과(diag/epXXX.npz)를 읽어 실패를 유형별로 나눈다.

사용: python analyze_fail.py <eval dir> [<eval dir> ...]   (각 dir 아래 part*/diag/*.npz 또는 diag/*.npz)

닫기 순간 = 그리퍼 명령이 열림(>0.5 rad)에서 닫힘(<=0.5)으로 처음 바뀐 step.
이상적인 쥐는 점 = 전문가 시연과 같은 규칙 (병 중심에서 반지름 방향 8mm 안쪽, 높이 0.038m).
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOP = 0.06
GRASP_Z = TOP - 0.022
BASE_X = 0.0388


def ideal(b):
    r = np.array([b[0] - BASE_X, b[1]]); r /= np.linalg.norm(r)
    return np.array([b[0] - 0.008 * r[0], b[1] - 0.008 * r[1], GRASP_Z]), r


def one(f):
    d = np.load(f)
    tgt = int(d["target"]); start = d["start"]; bot = d["bottles"]; up = d["bottle_up"]
    site = d["site"]; cmd = d["grip_cmd"]; nas = int(d["n_action_steps"]); T = len(cmd)
    lifted = [bool((bot[:, c, 2] - start[c, 2] > 0.03).any()) for c in range(3)]
    closes = [t for t in range(1, T) if cmd[t - 1] > 0.5 >= cmd[t]]
    r = {"file": f, "success": bool(d["success"]), "target": tgt, "n_close": len(closes), "nas": nas,
         "lift_t": bool(lifted[tgt]), "lift_w": any(lifted[c] for c in range(3) if c != tgt)}
    # 첫 닫기 전 목표 병이 밀렸거나 넘어졌나
    t0 = closes[0] if closes else T
    disp = np.linalg.norm(bot[:t0, tgt, :2] - start[tgt, :2], axis=1).max() if t0 > 0 else 0.0
    r["pre_disp_mm"] = float(disp * 1000)
    r["pre_tilt"] = bool((up[:t0, tgt] < 0.9).any()) if t0 > 0 else False
    if closes:
        t = closes[0]
        p, rad = ideal(bot[t, tgt])
        e = site[t] - p
        tan = np.array([-rad[1], rad[0]])
        r.update(err_rad_mm=float(e[:2] @ rad * 1000), err_tan_mm=float(e[:2] @ tan * 1000),
                 err_z_mm=float(e[2] * 1000), close_t=t, phase=t % nas)
        dists = [np.linalg.norm(site[t, :2] - ideal(bot[t, c])[0][:2]) for c in range(3)]
        r["nearest"] = int(np.argmin(dists))
    return r


def classify(r, tol_xy, tol_z):
    if r["success"]:
        return "성공"
    if r["lift_w"]:
        return "다른 병을 듦"
    if r["lift_t"]:
        return "들었지만 실패 (떨어뜨림/상자 밖)"
    if r["pre_tilt"] or r["pre_disp_mm"] > 15:
        return "닫기 전에 병을 밀거나 넘어뜨림"
    if r["n_close"] == 0:
        return "한 번도 닫지 않음"
    if r["nearest"] != r["target"]:
        return "다른 병 근처에서 닫음"
    exy = np.hypot(r["err_rad_mm"], r["err_tan_mm"])
    if exy > tol_xy and r["err_z_mm"] > tol_z:
        return "빗나감: 위치+높이"
    if exy > tol_xy:
        return "빗나감: 수평 위치"
    if r["err_z_mm"] > tol_z:
        return "빗나감: 너무 높음"
    return "제자리에서 닫았는데 못 듦 (미끄러짐)"


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    for root in sys.argv[1:]:
        files = sorted(glob.glob(f"{root}*/diag/ep*.npz")) or sorted(glob.glob(f"{root}/diag/ep*.npz"))
        rs = [one(f) for f in files]
        ok = [r for r in rs if r["success"] and "err_rad_mm" in r]
        # 허용 오차: 성공한 에피소드 닫기 오차의 95 백분위
        exy_ok = [np.hypot(r["err_rad_mm"], r["err_tan_mm"]) for r in ok]
        tol_xy, tol_z = pct(exy_ok, 95), pct([r["err_z_mm"] for r in ok], 95)
        cats = Counter(classify(r, tol_xy, tol_z) for r in rs)
        n = len(rs); nf = n - cats["성공"]
        print(f"\n=== {root}  (n={n}, 성공 {cats['성공']} = {cats['성공'] / max(n, 1):.1%})")
        print(f"성공 시 닫기 오차 95%: 수평 {tol_xy:.1f}mm, 높이 {tol_z:+.1f}mm  "
              f"(중앙값 반지름 {pct([r['err_rad_mm'] for r in ok], 50):+.1f}, "
              f"좌우 {pct([r['err_tan_mm'] for r in ok], 50):+.1f}, 높이 {pct([r['err_z_mm'] for r in ok], 50):+.1f})")
        for c, k in cats.most_common():
            if c != "성공":
                print(f"  {c:30s} {k:4d}  (실패의 {k / max(nf, 1):.0%})")
        fails = [r for r in rs if not r["success"] and "err_rad_mm" in r and r["nearest"] == r["target"]
                 and not r["lift_t"]]
        if fails:
            print(f"  [못 든 실패의 닫기 오차 중앙값] 반지름 {pct([r['err_rad_mm'] for r in fails], 50):+.1f}mm, "
                  f"좌우 {pct([r['err_tan_mm'] for r in fails], 50):+.1f}mm, 높이 {pct([r['err_z_mm'] for r in fails], 50):+.1f}mm, "
                  f"|좌우| {pct([abs(r['err_tan_mm']) for r in fails], 50):.1f}mm")
        nas = rs[0]["nas"] if rs else 0
        if nas > 1:
            # 닫기 직전 몇 step 안에 새 묶음으로 바뀌었나 (묶음 전환 가설)
            def near_switch(r, w=5):
                return r["phase"] < w
            for name, grp in (("성공", ok), ("못 든 실패", fails)):
                if grp:
                    print(f"  {name}: 닫기가 묶음 전환 후 5 step 이내 {np.mean([near_switch(r) for r in grp]):.0%}, "
                          f"닫기 횟수 평균 {np.mean([r['n_close'] for r in grp]):.2f}")
        out = Path(root.rstrip("/") + "_failcats.json")
        out.write_text(json.dumps({"tol_xy_mm": tol_xy, "tol_z_mm": tol_z, "counts": dict(cats),
                                   "episodes": [{**{k: v for k, v in r.items() if k != "file"},
                                                 "ep": Path(r["file"]).stem, "cat": classify(r, tol_xy, tol_z)}
                                                for r in rs]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
