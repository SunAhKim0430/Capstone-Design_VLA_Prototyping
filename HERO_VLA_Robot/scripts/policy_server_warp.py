"""lerobot-policy-server that first warps camera images back to the training-demo viewpoint,
and (GRIP_LATCH=1) keeps the gripper closed on a held bottle until the arm is over the box.

    CAM_WARP=outputs/real/robot_eval/cam_warp.json python scripts/policy_server_warp.py --config_path=...
    GRIP_LATCH=1 python scripts/policy_server_warp.py --config_path=...   (CAM_WARP optional)

Grip latch (shoot2_r72 calibration, all 72 demos): holding a bottle = gripper state 85.7..90.6
(empty closed 81.6, open 99.7); grasps at pan +2..+52, releases over the box at pan -21..-49.
Latched when the gripper state is in HOLD, pan > PAN_BOX and the model commands closed; while latched
and pan > PAN_BOX the gripper action is clamped to <= G_CLOSE (the model sometimes reopened).
Unlatched when the bottle is lost (state < 84) or the arm is over the box. Chunk mode only.

Why: on 12-04 the front and wrist cameras were not where they were for the 12-03 robot demos
(front image ~25-33 px to the right, wrist ~60 px), so the policy grasped right of the bottle.
cam_warp.json: {feature name: 3x3 H mapping demo pixel -> live pixel}. Also saves a live/warped
image pair every 20 s to outputs/real/robot_eval/warp_debug/ for checking.
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

import lerobot.remote_inference.server as srv
from lerobot.scripts.lerobot_policy_server import main

WARP = ({k: np.asarray(v, np.float64) for k, v in json.load(open(os.environ["CAM_WARP"])).items()
         if not k.startswith("_")} if os.environ.get("CAM_WARP") else {})
DBG = Path(os.environ.get("CAM_WARP_DEBUG", Path(__file__).resolve().parent.parent
                          / "outputs/real/robot_eval/warp_debug"))
DBG.mkdir(parents=True, exist_ok=True)
_Orig = srv.ObservationSnapshot
_last = [0.0]


def _warp(name, img):
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, WARP[name], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


# WROLL_FIX=1: the wrist_roll state never moves in the robot demos (action fixed at -168) but its
# reading drifted between recording sessions, and the sessions were recorded per target, so the
# policy uses it as a target cue (leftmost 136.4, rightmost 135.2, middle 134.8; eval reads ~135
# once the arm moves -> pulled to the right). Overwrite it with the training mean of the
# instructed target.
WROLL = {"leftmost": 136.4, "middle": 134.8, "rightmost": 135.2}
WROLL_FIX = os.environ.get("WROLL_FIX") == "1"


def _fix_state(features, task):
    st = features.get("observation.state")
    slot = next((k for k in WROLL if k in (task or "")), None)
    if not WROLL_FIX or st is None or slot is None:
        return features
    st = np.array(st, copy=True)
    st.reshape(-1)[4] = WROLL[slot]
    return {**features, "observation.state": st}


def _snapshot(features, *a, **k):
    task = a[1] if len(a) > 1 else k.get("task")
    features = _fix_state(features, task)
    out = {n: (_warp(n, v) if n in WARP and getattr(v, "ndim", 0) == 3 else v) for n, v in features.items()}
    if WARP and time.time() - _last[0] > 20:
        _last[0] = time.time()
        t = time.strftime("%H%M%S")
        for n in WARP:
            if n in features:
                pair = np.hstack([features[n], out[n]])[:, :, ::-1]
                cv2.imwrite(str(DBG / f"{t}_{n.split('.')[-1]}.jpg"), pair)
    return _Orig(out, *a, **k)


srv.ObservationSnapshot = _snapshot
print(f"camera warp active for {list(WARP)}; wrist_roll fix {WROLL_FIX}", flush=True)

HOLD = (84.5, 95.0)
PAN_BOX = -15.0
G_CLOSE = 81.3


class GripLatch:
    def __init__(self):
        self.on = False
        self.clamped = 0

    def update(self, state, g_cmd):
        """state: observed joints; g_cmd: gripper action at the start of the new chunk."""
        pan, g = float(state[0]), float(state[5])
        if not self.on and HOLD[0] <= g <= HOLD[1] and pan > PAN_BOX and g_cmd < 86:
            self.on = True
            print(f"grip latch ON (pan {pan:.0f}, grip {g:.1f})", flush=True)
        if self.on and (g < 84.0 or pan <= PAN_BOX):
            self.on = False
            print(f"grip latch OFF (pan {pan:.0f}, grip {g:.1f}, clamped {self.clamped} steps)", flush=True)
            self.clamped = 0
        return self.on

    def apply(self, actions):
        """actions: (..., T, 6) canonical; clamp gripper while latched (pan along the chunk)."""
        a = actions.clone()
        g = a[..., 5]
        m = (a[..., 0] > PAN_BOX) & (g > 84.0)   # a real "open" command
        self.clamped += int(m.sum())
        g[m] = G_CLOSE
        return a


if os.environ.get("GRIP_LATCH") == "1":
    import dataclasses

    from lerobot.inference.policy_runner import PolicyRunner

    _latch = GripLatch()
    _predict = PolicyRunner.predict

    def _predict_latched(self, observation, *a, **k):
        chunk = _predict(self, observation, *a, **k)
        st = observation.features.get("observation.state")
        if st is None or chunk.model_actions is not None:   # RTC: leave alone
            return chunk
        ca = chunk.canonical_actions
        if _latch.update(np.asarray(st).reshape(-1), float(ca.reshape(-1, ca.shape[-1])[0, 5])):
            chunk = dataclasses.replace(chunk, canonical_actions=_latch.apply(chunk.canonical_actions))
        return chunk

    PolicyRunner.predict = _predict_latched
    print("grip latch active", flush=True)

if __name__ == "__main__":
    main()
