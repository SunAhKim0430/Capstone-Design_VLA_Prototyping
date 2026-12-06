"""Does the policy follow the instruction, also when it is phrased differently?

    python scripts/eval_language.py <ckpt dir> [more ...] --data real_viewB_te9 \
        --out outputs/real/language_te9.json

Held-out episodes only (a training episode's scene alone could tell the model the target).
For the first `--secs` seconds of each episode (every `--stride` frames) the same observation
is given with different instructions, and the predicted 50-step chunk is compared:

  * MAE to the recorded actions (degrees, arm joints) for
      exact      - the training sentence of the true target
      wrong      - the training sentence of another target (shows how much language matters)
      train_para - the augmentation phrasings (scripts/instr_aug.py TRAIN, minus the original)
      test_para  - phrasings never used in training (TEST)
  * target choice: the chunk for a phrasing is assigned to whichever of the three exact-sentence
    chunks (leftmost / middle / rightmost) it is closest to; accuracy = assigned to the true target.

Noise seed is fixed, so every instruction and every checkpoint sees identical inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_heldout import load  # noqa: E402
from instr_aug import SLOTS, TEST, TRAIN, render  # noqa: E402

from lerobot.datasets import LeRobotDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="real_viewB_te9")
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = LeRobotDataset(f"local/{args.data}", root=ROOT / "data" / "local" / args.data)
    actions = np.stack(ds.hf_dataset["action"]).astype(np.float32)
    frames = []  # (obs, true slot, gt chunk)
    for e in range(ds.meta.total_episodes):
        lo, hi = int(ds.meta.episodes[e]["dataset_from_index"]), int(ds.meta.episodes[e]["dataset_to_index"])
        slot = ds.meta.episodes[e]["tasks"][0].split()[2]
        for t in range(lo, min(hi - 50, lo + int(args.secs * 30)), args.stride):
            f = ds[t]
            obs = {k: f[k] for k in ("observation.images.front", "observation.images.wrist", "observation.state")}
            frames.append((obs, slot, actions[t:t + 50]))
    print(f"{args.data}: {len(frames)} frames from the first {args.secs}s of {ds.meta.total_episodes} episodes", flush=True)

    sets = {"train_para": TRAIN[1:], "test_para": TEST}
    results = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    for ck in args.ckpts:
        policy, pre, post = load(ck, args.device)

        def predict(obs, text):
            torch.manual_seed(0)
            b = {k: v.unsqueeze(0).to(args.device) for k, v in obs.items()} | {"task": [text]}
            policy.reset()
            with torch.no_grad():
                return post(policy.predict_action_chunk(pre(b))).squeeze(0).float().cpu().numpy()

        mae = {"exact": [], "wrong": [], "train_para": [], "test_para": []}
        spread = []  # mean |difference| between the exact-sentence chunks of two targets
        choice = {"exact": [], "train_para": [], "test_para": []}
        per_template = {}
        for obs, slot, gt in frames:
            ex = {s: predict(obs, render(TRAIN[0], s)) for s in SLOTS}

            def pick(chunk):
                return min(SLOTS, key=lambda s: np.abs(chunk[:, :5] - ex[s][:, :5]).mean())

            spread += [np.abs(ex[a][:, :5] - ex[b][:, :5]).mean() for a in SLOTS for b in SLOTS if a < b]
            mae["exact"].append(np.abs(ex[slot][:, :5] - gt[:, :5]).mean())
            mae["wrong"] += [np.abs(ex[s][:, :5] - gt[:, :5]).mean() for s in SLOTS if s != slot]
            choice["exact"].append(True)
            for name, temps in sets.items():
                for tp in temps:
                    c = predict(obs, render(tp, slot))
                    m = float(np.abs(c[:, :5] - gt[:, :5]).mean())
                    ok = pick(c) == slot
                    mae[name].append(m)
                    choice[name].append(ok)
                    per_template.setdefault(tp, {"mae": [], "choice": []})
                    per_template[tp]["mae"].append(m)
                    per_template[tp]["choice"].append(ok)
        r = {"mae": {k: float(np.mean(v)) for k, v in mae.items()}, "target_spread": float(np.mean(spread)),
             "choice_acc": {k: float(np.mean(v)) for k, v in choice.items() if k != "exact"},
             "per_template": {tp: {"mae": float(np.mean(v["mae"])), "choice_acc": float(np.mean(v["choice"]))}
                              for tp, v in per_template.items()}}
        results[ck] = r
        print(f"{ck}\n  MAE exact {r['mae']['exact']:.2f} | wrong {r['mae']['wrong']:.2f} | "
              f"train_para {r['mae']['train_para']:.2f} | test_para {r['mae']['test_para']:.2f}"
              f" | spread {r['target_spread']:.2f}  || choice acc train_para {r['choice_acc']['train_para']:.0%} test_para {r['choice_acc']['test_para']:.0%}",
              flush=True)
        Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False))
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
