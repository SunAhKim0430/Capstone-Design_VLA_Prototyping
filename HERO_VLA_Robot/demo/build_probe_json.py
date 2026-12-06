"""문장 입력 탭의 예시 목록 데이터 만들기 (web/media/instr_probe.json).

지금 사이트가 쓰는 모델의 문장별 성공률 + 이전 모델(F) 성공률 + 그 문장이 학습에 쓰였는지를 합친다.

  python demo/build_probe_json.py --probe outputs/sim/instr_probe_aug_v2 --base outputs/sim/instr_probe \
      --model "지시문 확장 학습 (F + 50k)"
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "scripts"))
from instr_aug import render, train_templates  # noqa: E402
from instruction_probe import VARIANTS, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, help="사이트 모델의 instruction_probe 출력 폴더")
    ap.add_argument("--base", default="outputs/sim/instr_probe", help="비교용 이전 모델(F) 출력 폴더")
    ap.add_argument("--model", default="", help="사이트에 보여 줄 모델 이름")
    ap.add_argument("--out", default=str(Path(__file__).parent / "web" / "media" / "instr_probe.json"))
    a = ap.parse_args()

    def rows(d):
        d = ROOT / d
        if not (d / "summary.json").exists():
            summarize(d)
        return {r["variant"]: r for r in json.loads((d / "summary.json").read_text())}

    cur, base = rows(a.probe), rows(a.base)
    trained = {render(t, "middle") for t in train_templates(med=True, v2=True)}
    trained.add("put the middle bottle in the box")
    out = []
    for name, (desc, fn) in VARIANTS.items():
        if name not in cur:
            continue
        r = cur[name]
        text = fn("middle", "red")
        out.append({
            "variant": name, "desc": desc, "text": text, "n": r["n"], "success": r["success"], "ci": r["ci"],
            "wrong_pick": r["wrong_pick"], "by_slot": r["by_slot"],
            "base_success": base[name]["success"] if name in base else None,
            # 색 지시는 학습 데이터에 병 색이 없어 증강하지 않았다
            "trained": name != "color" and text in trained,
        })
    Path(a.out).write_text(json.dumps({"model": a.model, "probe": a.probe, "rows": out}, ensure_ascii=False, indent=1))
    for r in out:
        print(f"{r['variant']:<13} {'학습' if r['trained'] else '처음':<3} {r['success'] * 100:5.1f}%  "
              f"(이전 {'-' if r['base_success'] is None else round(r['base_success'] * 100)})  {r['text']}")


if __name__ == "__main__":
    main()
