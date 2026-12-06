r"""
HOT3D 클립 여러 개 -> O / H-nogrip LAPA 입력 JSON (배치)

규칙 (샘플 클립에서 손으로 정한 것을 자동화)
  1) 조작 물체  : 5Hz step 위치 변화가 가장 큰(경로 길이 최대) 물체.
                 --move-thr(기본 5mm/step) 넘는 step 이 2개 미만이거나 총 경로가 --min-path(기본 5cm) 미만이면 클립 제외
  2) 조작 구간  : 그 물체가 움직이는 첫~마지막 step 에서 앞 2칸/뒤 1칸 여유
                 (앞 여유 2 = "움직이기 직전 샘플" + 1칸.  keyboard 샘플 클립에서 24~84 와 일치)
  3) 조작 손    : 구간 안에서 물체의 [위치+회전] 변화와 방향이 더 비슷한 손 (cosine 평균)
  4) 지시문     : --instructions-csv (clip,instruction) 가 있으면 사용, 없으면 "move the <물체이름>" 임시 문구.
                 O 와 H-nogrip 은 같은 클립에서 반드시 같은 지시문.

입력  --clips-root : 아래 중 하나
        - 클립 폴더들이 들어 있는 폴더 (각 폴더에 *.info.json 등)
        - *.tar 클립 파일들이 들어 있는 폴더 (자동으로 out-root\_extracted 에 풀어서 사용)
        - 클립 하나의 폴더 자체 (예: C:\HOT3D\extracted)
출력  out-root\
        hot3d_O.json, hot3d_Hnogrip.json     (전체 합본)
        O\<clip>.json, Hnogrip\<clip>.json   (클립별)  + 각 images\<clip>\step_XXX.jpg
        actions\<clip>.csv                   (v2 5Hz 6D 중간 산출물)
        summary.csv, skipped.csv

사용
  python C:\HOT3D\export_clips.py --clips-root C:\HOT3D\extracted --out-root C:\HOT3D\output\batch_test
"""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import numpy as np

import build_actions_v2 as B
import make_lapa_json as M

KEYS = ["dx", "dy", "dz", "droll", "dpitch", "dyaw"]


def find_clip_dirs(root: Path, extract_to: Path):
    """(clip_name, dir) 목록"""
    if list(root.glob("*.info.json")):  # root 자체가 클립
        first = sorted(root.glob("*.info.json"))[0]
        with open(first, encoding="utf-8") as f:
            name = str(json.load(f).get("sequence_id", root.name))
        return [(f"{name}_{root.name}" if name == root.name else name, root)]
    clips = []
    for t in sorted(root.glob("*.tar")):
        dst = extract_to / t.stem
        if not dst.exists():
            dst.mkdir(parents=True)
            with tarfile.open(t) as tf:
                tf.extractall(dst)
        # tar 안에 하위 폴더가 있을 수 있음
        hits = sorted(dst.rglob("*.info.json"))
        if hits:
            clips.append((t.stem, hits[0].parent))
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name == "_extracted":
            continue
        hits = sorted(d.glob("*.info.json"))
        if hits:
            clips.append((d.name, d))
    return clips


def object_names(clip_dir: Path):
    f = sorted(clip_dir.glob("*.objects.json"))[0]
    with open(f, encoding="utf-8") as fh:
        objs = json.load(fh)
    names = {}
    for oid, lst in objs.items():
        if lst:
            names[str(oid)] = str(lst[0].get("object_name", f"object_{oid}"))
    return names


def entity_matrix(rows, etype, eid):
    rs = sorted((r for r in rows if r["type"] == etype and r["id"] == eid), key=lambda r: int(r["frame"]))
    return np.array([[float(r[k]) for k in KEYS] for r in rs]), [int(r["frame"]) for r in rs]


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 0 else 0.0


"""def select(rows, move_thr, min_path):"""
def select(rows, move_thr, min_path, pre_pad=2, post_pad=1):
    """-> (info dict) 또는 (None, 제외 사유)"""
    obj_ids = sorted({r["id"] for r in rows if r["type"] == "object"})
    hand_ids = sorted({r["id"] for r in rows if r["type"] == "hand"})
    if not obj_ids or not hand_ids:
        return None, "물체 또는 손이 없음"

    best = None
    for oid in obj_ids:
        M_, frames = entity_matrix(rows, "object", oid)
        mag = np.linalg.norm(M_[:, :3], axis=1)
        mag[0] = 0.0
        moving = np.where(mag > move_thr)[0]
        path = float(mag.sum())
        if len(moving) >= 2 and path >= min_path and (best is None or path > best["path"]):
            best = dict(oid=oid, path=path, moving=moving, frames=frames, M=M_)
    if best is None:
        return None, f"조작된 물체 없음 (임계 {move_thr*1000:.0f}mm/step 초과 step 2개 이상 & 경로 {min_path*100:.0f}cm 이상 없음)"

    n = len(best["frames"])
    a, b = int(best["moving"].min()), int(best["moving"].max())
    """s_idx, e_idx = max(0, a - 2), min(n - 1, b + 1)"""
    s_idx, e_idx = max(0, a - pre_pad), min(n - 1, b + post_pad)
    seg_rows = slice(a, b + 1)  # 물체가 움직이는 행

    hands = []
    for hid in hand_ids:
        H, hf = entity_matrix(rows, "hand", hid)
        if len(hf) != n:
            continue
        sp = cos(best["M"][seg_rows, :3], H[seg_rows, :3])
        sr = cos(best["M"][seg_rows, 3:], H[seg_rows, 3:])
        hands.append((hid, (sp + sr) / 2, sp, sr))
    if not hands:
        return None, "손 궤적 없음"
    hands.sort(key=lambda x: -x[1])
    hid, score, sp, sr = hands[0]
    return dict(
        object_id=best["oid"], path=best["path"], n_moving=len(best["moving"]),
        start=best["frames"][s_idx], end=best["frames"][e_idx],
        hand_id=hid, hand_score=score, hand_pos_cos=sp, hand_rot_cos=sr,
        hand_gap=(hands[0][1] - hands[1][1]) if len(hands) > 1 else float("nan"),
    ), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--move-thr", type=float, default=0.005, help="물체가 '움직인다'고 보는 step 이동량(m)")
    ap.add_argument("--min-path", type=float, default=0.05, help="조작 물체 최소 총 이동 경로(m)")
    ap.add_argument("--instructions-csv", help="clip,instruction 열을 가진 CSV")
    ap.add_argument("--data-prefix", default="data/hot3d")
    ap.add_argument("--camera", default="214-1")
    ap.add_argument("--pre-pad", type=int, default=2)
    ap.add_argument("--post-pad", type=int, default=1)
    args = ap.parse_args()

    root, out_root = Path(args.clips_root), Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "actions").mkdir(exist_ok=True)

    instr = {}
    if args.instructions_csv:
        with open(args.instructions_csv, encoding="utf-8-sig", newline="") as f:
            instr = {r["clip"]: r["instruction"] for r in csv.DictReader(f)}

    clips = find_clip_dirs(root, out_root / "_extracted")
    print(f"클립 {len(clips)}개 발견")

    all_O, all_H, summary, skipped = [], [], [], []
    for clip, cdir in clips:
        print(f"\n[{clip}]")
        try:
            rows, sampled = B.compute_rows(cdir, args.sigma, verbose=False)
            with open(out_root / "actions" / f"{clip}.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["frame", "type", "id"] + KEYS)
                w.writeheader()
                w.writerows(rows)

            info, why = select(rows, args.move_thr, args.min_path, args.pre_pad, args.post_pad)
            if info is None:
                print("  제외:", why)
                skipped.append({"clip": clip, "reason": why})
                continue

            names = object_names(cdir)
            oname = names.get(info["object_id"], f"object_{info['object_id']}")
            text = instr.get(clip) or f"move the {oname.replace('_', ' ')}"
            rng = (info["start"], info["end"])

            recO = M.build_records([r for r in rows if r["type"] == "object" and r["id"] == info["object_id"]],
                                   cdir, args.camera, clip, text, out_root / "O", args.data_prefix, rng)
            recH = M.build_records([r for r in rows if r["type"] == "hand" and r["id"] == info["hand_id"]],
                                   cdir, args.camera, clip, text, out_root / "Hnogrip", args.data_prefix, rng)
            assert len(recO) == len(recH)
            for sub, rec in (("O", recO), ("Hnogrip", recH)):
                with open(out_root / sub / f"{clip}.json", "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=1)
            all_O += recO
            all_H += recH

            summary.append({"clip": clip, "object_id": info["object_id"], "object_name": oname,
                            "hand": info["hand_id"], "start": rng[0], "end": rng[1], "steps": len(recO),
                            "obj_path_m": round(info["path"], 3), "moving_steps": info["n_moving"],
                            "hand_score": round(info["hand_score"], 2),
                            "hand_pos_cos": round(info["hand_pos_cos"], 2),
                            "hand_rot_cos": round(info["hand_rot_cos"], 2),
                            "hand_gap": round(info["hand_gap"], 2) if info["hand_gap"] == info["hand_gap"] else "",
                            "instruction": text})
            print(f"  물체 {info['object_id']}({oname}), 손 {info['hand_id']}, 구간 {rng[0]}~{rng[1]}, {len(recO)} step,"
                  f" 손 일치도 {info['hand_score']:.2f} (차이 {info['hand_gap']:.2f})")
        except Exception as e:  # 클립 하나가 깨져도 배치 계속
            print("  오류:", repr(e))
            skipped.append({"clip": clip, "reason": f"오류: {e!r}"})

    with open(out_root / "hot3d_O.json", "w", encoding="utf-8") as f:
        json.dump(all_O, f, ensure_ascii=False, indent=1)
    with open(out_root / "hot3d_Hnogrip.json", "w", encoding="utf-8") as f:
        json.dump(all_H, f, ensure_ascii=False, indent=1)
    for name, data, cols in (("summary.csv", summary, list(summary[0].keys()) if summary else ["clip"]),
                             ("skipped.csv", skipped, ["clip", "reason"])):
        with open(out_root / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)

    print("\n==================== 요약 ====================")
    print(f"사용 클립 {len(summary)}개 / 제외 {len(skipped)}개 / 총 step O={len(all_O)} Hnogrip={len(all_H)}")
    print("저장:", out_root)


if __name__ == "__main__":
    main()
