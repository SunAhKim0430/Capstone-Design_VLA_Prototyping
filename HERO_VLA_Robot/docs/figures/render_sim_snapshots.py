import sys, numpy as np, mujoco
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "sim"))
from bottle_env import BottleEnv
from PIL import Image
out = sys.argv[1]
env = BottleEnv()
m = env.model
m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1200
env.renderer = mujoco.Renderer(m, 1200, 1600)
rng = np.random.default_rng(3)
spec = env.sample_spec(rng, mode="position")
env.reset(spec)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
def shot(name, az, el, dist, look):
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = look
    env.renderer.update_scene(env.data, camera=cam)
    Image.fromarray(env.renderer.render()).save(f"{out}/{name}.png")
for az in [135, 160, 200]:
    shot(f"env_az{az}", az, -28, 0.62, [0.12, 0.07, 0.06])
plan = env.expert_plan(rng)
import itertools
for i, q in enumerate(plan):
    env.data.ctrl[:] = q
    for _ in range(env.n_sub): mujoco.mj_step(m, env.data)
    p = env.bottle_pos(spec.target)
    if i % 10 == 0: print(i, len(plan), np.round(p, 3))
    if i in (int(len(plan)*f) for f in (0.5, 0.58, 0.65)):
        shot(f"carry_{i}", 150, -25, 0.55, [0.15, 0.1, 0.08])
print(spec, env.success())
