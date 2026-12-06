"""Open-loop action error of a policy checkpoint on held-out real episodes.

    python scripts/eval_heldout.py <checkpoint pretrained_model dir> [more dirs ...] \
        --data real_viewB_te9 --stride 10 --out outputs/real/heldout_eval.json

For every `stride`-th frame t of each held-out episode, the policy sees the recorded
observation (front + wrist image, state, task) and predicts a 50-step action chunk.
That chunk is compared with the recorded actions t .. t+49 (cut at the episode end).
Units are the dataset's (joint degrees, gripper 0-100). The flow-matching noise uses
the same seed for every checkpoint, so all checkpoints see identical inputs.

Reported: mean absolute error over the whole chunk, at the first step, and at steps
1-10 / 11-25 / 26-50, per joint and per task. This is not closed-loop success: errors
do not compound here the way they do on the robot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.factory import get_policy_class

ROOT = Path(__file__).resolve().parent.parent
RENAME = {"observation.images.front": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SPANS = {"step1": (0, 1), "s1-10": (0, 10), "s11-25": (10, 25), "s26-50": (25, 50), "all": (0, 50)}


def load(path, device):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device},
                                "rename_observations_processor": {"rename_map": RENAME}})
    return policy, pre, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="real_viewB_te9")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = LeRobotDataset(f"local/{args.data}", root=ROOT / "data" / "local" / args.data)
    actions = np.stack(ds.hf_dataset["action"]).astype(np.float32)
    ep_idx = np.array(ds.hf_dataset["episode_index"])
    # (frame index, episode end, task) for each query
    queries = []
    for e in range(ds.meta.total_episodes):
        lo, hi = int(ds.meta.episodes[e]["dataset_from_index"]), int(ds.meta.episodes[e]["dataset_to_index"])
        assert (ep_idx[lo:hi] == e).all()
        task = ds.meta.episodes[e]["tasks"][0]
        queries += [(t, hi, task, e) for t in range(lo, hi, args.stride)]
    print(f"{args.data}: {ds.meta.total_episodes} episodes, {len(queries)} queries", flush=True)

    # decode the observations once, reuse for every checkpoint
    obs = []
    for t, _, task, _ in queries:
        f = ds[t]
        obs.append({k: f[k] for k in ("observation.images.front", "observation.images.wrist", "observation.state")}
                   | {"task": task})

    results = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    for ck in args.ckpts:
        policy, pre, post = load(ck, args.device)
        err = np.full((len(queries), 50, 6), np.nan, np.float32)
        torch.manual_seed(0)
        with torch.no_grad():
            for i, ((t, hi, _, _), o) in enumerate(zip(queries, obs)):
                b = {k: v.unsqueeze(0).to(args.device) for k, v in o.items() if k != "task"} | {"task": [o["task"]]}
                policy.reset()
                chunk = policy.predict_action_chunk(pre(b))          # (1, 50, 6) normalized
                pred = post(chunk).squeeze(0).float().cpu().numpy()   # (50, 6) dataset units
                n = min(50, hi - t)
                err[i, :n] = np.abs(pred[:n] - actions[t:t + n])
        tasks = np.array([q[2] for q in queries])
        r = {}
        for name, (a, b_) in SPANS.items():
            e = err[:, a:b_]
            r[name] = {"mean_arm": float(np.nanmean(e[..., :5])), "gripper": float(np.nanmean(e[..., 5])),
                       "per_joint": {j: float(np.nanmean(e[..., k])) for k, j in enumerate(JOINTS)}}
        r["per_task_all_arm"] = {tk.split()[2]: float(np.nanmean(err[tasks == tk][..., :5])) for tk in sorted(set(tasks))}
        eps = np.array([q[3] for q in queries])
        r["per_episode_all_arm"] = {int(e): float(np.nanmean(err[eps == e][..., :5])) for e in sorted(set(eps))}
        results[ck] = r
        print(f"{ck}\n  arm MAE all {r['all']['mean_arm']:.2f} | step1 {r['step1']['mean_arm']:.2f} | "
              f"1-10 {r['s1-10']['mean_arm']:.2f} | 11-25 {r['s11-25']['mean_arm']:.2f} | 26-50 {r['s26-50']['mean_arm']:.2f}"
              f" | gripper all {r['all']['gripper']:.2f} | per task {r['per_task_all_arm']}", flush=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
