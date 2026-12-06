"""나눠 돌린 평가(--ep_start/--ep_end) 결과를 하나로 합친다.  사용: python merge_eval.py <out_dir> <part_dir> [<part_dir> ...]"""
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rs = sorted((json.loads(l) for d in sys.argv[2:] for l in (Path(d) / "results.jsonl").read_text().splitlines() if l),
            key=lambda r: r["episode"])
assert len({r["episode"] for r in rs}) == len(rs), "duplicate episodes"
m = lambda k: float(np.mean([r[k] for r in rs]))
s = {"parts": sys.argv[2:], "n_episodes": len(rs), "success_rate": m("success"), "target_pick_rate": m("lifted_target"),
     "wrong_pick_rate": m("lifted_wrong"), "wrong_in_box_rate": m("wrong_in_box")}
(out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs))
(out / "summary.json").write_text(json.dumps(s, indent=2))
print(json.dumps(s))
