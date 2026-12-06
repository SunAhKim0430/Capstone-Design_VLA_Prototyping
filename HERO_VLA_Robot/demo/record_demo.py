"""데모 사이트용 녹화본을 만든다.

같은 병 배치(seed)에서 왼쪽/가운데/오른쪽 지시를 각각 실행해 세 번 모두 성공한 장면을 찾고,
front / wrist 영상과 텔레메트리(json)를 demo/web/media/robot/ 에 저장한다.
사람 시연 영상(실물 D435I 녹화, 시뮬레이션 손 시연)도 같이 복사한다.

  source env.sh
  CUDA_VISIBLE_DEVICES=0 python demo/record_demo.py              # 기본: F 모델, 10 step 재관측
  python demo/record_demo.py --seed 20000 --max_tries 20
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import av

sys.path.insert(0, str(Path(__file__).parent))
from sim_runner import DEFAULT_POLICY, ROOT, SLOTS, BottleEnv, Episode, Policy, scene_spec  # noqa: E402

WEB = Path(__file__).parent / "web"
HUMAN_SESSION = ROOT / "session_20261124_192319"
HUMAN_SIM = ROOT / "data/local/sim_pos_h500_previews"


class Writer:
    def __init__(self, path, fps=30):
        self.c = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.s = self.c.add_stream("libx264", rate=fps)
        self.s.pix_fmt = "yuv420p"
        self.s.options = {"crf": "22", "preset": "medium"}
        self.first = True

    def add(self, frame):
        if self.first:
            self.s.height, self.s.width = frame.shape[:2]
            self.first = False
        for p in self.s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.c.mux(p)

    def close(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()


def run_slot(env, policy, seed, slot, tmp):
    ep = Episode(env, policy, scene_spec(seed, slot))
    info = ep.scene_info()
    wf, ww = Writer(tmp / f"{slot}_front.mp4"), Writer(tmp / f"{slot}_wrist.mp4")
    frames = []
    while (r := ep.next()) is not None:
        front, wrist, tel = r
        wf.add(front)
        ww.add(wrist)
        frames.append(tel)
    wf.close()
    ww.close()
    info.update(seed=seed, success=ep.success, success_time=ep.success_at / 30 if ep.success_at else None,
                n_infer=ep.n_infer, frames=frames)
    return info


def copy_human(n_per_slot):
    out = WEB / "media" / "human"
    out.mkdir(parents=True, exist_ok=True)
    real = []
    for ep_dir in sorted(HUMAN_SESSION.glob("episode_*")):
        meta = json.loads((ep_dir / "meta.json").read_text())
        if sum(r["slot"] == meta["target"] for r in real) >= n_per_slot:
            continue
        name = f"real_{meta['target']}_{len([r for r in real if r['slot'] == meta['target']])}.mp4"
        shutil.copy(ep_dir / "color.mp4", out / name)
        real.append({"file": f"media/human/{name}", "slot": meta["target"], "instruction": meta["instruction"],
                     "duration": round(meta["duration_s"], 1), "source": f"{HUMAN_SESSION.name}/{ep_dir.name}"})
    sim = []
    for i, f in enumerate(sorted(HUMAN_SIM.glob("ep*.mp4"))[:3]):
        shutil.copy(f, out / f"sim_hand_{i}.mp4")
        sim.append({"file": f"media/human/sim_hand_{i}.mp4", "source": str(f.relative_to(ROOT))})
    return {"real": real, "sim": sim}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_path", default=str(DEFAULT_POLICY))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=31_000, help="장면 탐색 시작 seed (학습 seed와 겹치지 않게)")
    ap.add_argument("--max_tries", type=int, default=15)
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--human_per_slot", type=int, default=2)
    args = ap.parse_args()

    out = WEB / "media" / "robot"
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    policy = Policy(args.policy_path, args.device, args.n_action_steps)
    env = BottleEnv()

    for seed in range(args.seed, args.seed + args.max_tries):
        runs = {}
        for slot in SLOTS:
            runs[slot] = run_slot(env, policy, seed, slot, tmp)
            print(f"seed {seed} {slot}: {'SUCCESS' if runs[slot]['success'] else 'FAIL'} "
                  f"({runs[slot]['success_time']} s, 추론 {runs[slot]['n_infer']}회)", flush=True)
            if not runs[slot]["success"]:
                break
        if len(runs) == 3 and all(r["success"] for r in runs.values()):
            break
    else:
        sys.exit("세 위치 모두 성공한 장면을 찾지 못했습니다. --max_tries를 늘려 보세요.")

    for slot, r in runs.items():
        for cam in ["front", "wrist"]:
            shutil.move(tmp / f"{slot}_{cam}.mp4", out / f"{slot}_{cam}.mp4")
        r["video"] = {"front": f"media/robot/{slot}_front.mp4", "wrist": f"media/robot/{slot}_wrist.mp4"}
        (out / f"{slot}.json").write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")))
    shutil.rmtree(tmp)

    manifest = {
        "policy": str(Path(args.policy_path).relative_to(ROOT)) if Path(args.policy_path).is_relative_to(ROOT)
        else args.policy_path,
        "n_action_steps": args.n_action_steps,
        "seed": seed,
        "robot": {s: f"media/robot/{s}.json" for s in SLOTS},
        "human": copy_human(args.human_per_slot),
    }
    (WEB / "media" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("저장:", WEB / "media")


if __name__ == "__main__":
    main()
