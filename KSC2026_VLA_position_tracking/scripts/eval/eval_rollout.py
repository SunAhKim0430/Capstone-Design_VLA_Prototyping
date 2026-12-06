"""LIBERO evaluation with per-step simulator logging, optionally with one object moved in the initial state.

The rollout loop, observation preprocessing, model client, seeds, initial states and step limits are the same as
examples/LIBERO/eval_libero.py (the upstream client, left unchanged). Additions:
  * every step: EE pose, gripper qpos, the executed action, the pose of every movable object, the position of every
    goal entity and the full MuJoCo state -> <log_dir>/steps/<episode>.npz
  * one summary line per episode -> <log_dir>/episodes.jsonl
  * --args.shift-cm d: move the target object by d cm before the episode (scripts/tracking/object_shift.py);
    --args.shift-object distractor | twin: move a non-target object instead (scripts/tracking/distractor_shift.py);
    --args.shift-relation true: libero_spatial, keep the instruction's spatial relation (scripts/tracking/spatial_relations.py)
The first gripper close and tau are computed offline from these logs (scripts/tracking/compute_tau.py).
"""
import collections
import dataclasses
import json
import logging
import pathlib
import time

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark

from examples.LIBERO.eval_libero import (
    LIBERO_DUMMY_ACTION,
    LIBERO_ENV_RESOLUTION,
    _binarize_gripper_open,
    _get_libero_env,
    _quat2axisangle,
    short_name,
)
from examples.LIBERO.model2libero_interface import M1Inference
from scripts.tracking.object_shift import placement_bbox, shift_and_settle

MAX_STEPS = {
    "libero_spatial": 250,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size = [224, 224]

    task_suite_name: str = "libero_goal"
    num_steps_wait: int = 10
    num_trials_per_task: int = 10
    task_ids: str = ""  # comma-separated task ids (default: all tasks)

    seed: int = 7
    pretrained_path: str = ""
    with_state: str = "true"

    log_dir: str = "results/logged"
    model_tag: str = ""  # free-form label stored in every summary line (e.g. first7_s42)
    save_video: str = "all"  # all | none

    # move the grasp target by this many cm in the initial state (scripts/tracking/object_shift.py); 0 = off
    shift_cm: float = 0.0
    # libero_spatial: also require that the instruction's spatial relation still holds after the shift
    # (scripts/tracking/spatial_relations.py, rule: protocols/README.md)
    shift_relation: str = "false"
    # control conditions (scripts/tracking/distractor_shift.py, rule: protocols/README.md):
    # "target" = target shift (default); "distractor" = move the nearest valid non-goal object instead;
    # "twin" = libero_spatial, move the other black bowl (relation rule always applied)
    shift_object: str = "target"


def _task_ids(args, n_tasks):
    if args.task_ids:
        return [int(t) for t in args.task_ids.split(",")]
    return list(range(n_tasks))


def _goal_info(inner):
    """Goal predicates of the task, grasp targets and the movable objects that are not part of the goal."""
    goal = [list(p) for p in inner.parsed_problem["goal_state"]]
    entities = []
    for pred in goal:
        for name in pred[1:]:
            if name not in entities:
                entities.append(name)
    # objects to be moved: first argument of on/in predicates that is a movable object (BDDL order)
    grasp_targets = [p[1] for p in goal if p[0] in ("on", "in") and p[1] in inner.objects_dict]
    # entities involved in the goal, including the parents of goal sites (e.g. basket_1 for basket_1_contain_region)
    involved = set(entities)
    for name in entities:
        site = inner.object_sites_dict.get(name)
        if site is not None and getattr(site, "parent_name", None):
            involved.add(site.parent_name)
    objects = list(inner.objects_dict.keys())
    others = [o for o in objects if o not in involved]
    return dict(goal=goal, entities=entities, grasp_targets=grasp_targets, objects=objects, other_objects=others)


def _entity_pos(inner, name):
    return np.array(inner.object_states_dict[name].get_geom_state()["pos"], dtype=np.float64)


class EpisodeRecorder:
    def __init__(self, inner, info):
        self.inner, self.info = inner, info
        self.obj_ids = [inner.obj_body_id[o] for o in info["objects"]]
        self.rows = collections.defaultdict(list)

    def record_state(self, obs):
        sim = self.inner.sim
        r = self.rows
        r["eef_pos"].append(np.array(obs["robot0_eef_pos"], dtype=np.float64))
        r["eef_quat"].append(np.array(obs["robot0_eef_quat"], dtype=np.float64))
        r["gripper_qpos"].append(np.array(obs["robot0_gripper_qpos"], dtype=np.float64))
        r["obj_pos"].append(np.array(sim.data.body_xpos[self.obj_ids], dtype=np.float64))
        r["obj_quat"].append(np.array(sim.data.body_xquat[self.obj_ids], dtype=np.float64))
        r["entity_pos"].append(np.stack([_entity_pos(self.inner, e) for e in self.info["entities"]]))
        r["sim_state"].append(np.array(sim.get_state().flatten(), dtype=np.float64))

    def record_action(self, action, raw_open):
        self.rows["action"].append(np.asarray(action, dtype=np.float64))
        self.rows["raw_open_gripper"].append(float(raw_open))

    def arrays(self):
        out = {k: np.stack(v) if k != "raw_open_gripper" else np.asarray(v) for k, v in self.rows.items()}
        if "action" not in out:
            out["action"] = np.zeros((0, 7))
            out["raw_open_gripper"] = np.zeros((0,))
        return out


def _quick_metrics(arr, info):
    """A few raw (threshold-free) numbers for the summary line; the full classification is offline."""
    m = {}
    obj_pos = arr["obj_pos"]  # (T+1, N, 3); row 0 = first policy step (after the wait steps)
    eef = arr["eef_pos"]
    for tgt in info["grasp_targets"]:
        k = info["objects"].index(tgt)
        d = np.linalg.norm(eef - obj_pos[:, k], axis=1)
        m[f"min_dist/{tgt}"] = float(d.min())
        m[f"max_lift/{tgt}"] = float((obj_pos[:, k, 2] - obj_pos[0, k, 2]).max())
    disp = np.linalg.norm(obj_pos - obj_pos[:1], axis=2).max(axis=0)
    m["max_disp"] = {o: float(disp[i]) for i, o in enumerate(info["objects"])}
    closed = arr["action"][:, 6] > 0 if len(arr["action"]) else np.zeros(0, bool)  # +1 = close in LIBERO
    onsets = np.flatnonzero(closed & ~np.concatenate([[False], closed[:-1]]))
    m["close_onsets"] = onsets.tolist()
    return m


def eval_libero_logged(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")
    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    max_steps = MAX_STEPS[args.task_suite_name]

    log_dir = pathlib.Path(args.log_dir)
    (log_dir / "steps").mkdir(parents=True, exist_ok=True)
    if args.save_video != "none":
        (log_dir / "videos").mkdir(parents=True, exist_ok=True)
    summary_path = log_dir / "episodes.jsonl"
    done_keys = set()
    if summary_path.exists():  # resume: skip episodes that are already logged
        for line in summary_path.read_text().splitlines():
            rec = json.loads(line)
            done_keys.add((rec["task_id"], rec["trial"]))

    model = M1Inference(
        policy_ckpt_path=args.pretrained_path,
        host=args.host,
        port=args.port,
        image_size=args.resize_size,
    )

    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(_task_ids(args, task_suite.n_tasks)):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        inner = env.env
        info = _goal_info(inner)

        instruction = task_description

        bbox = None
        n_trials = args.num_trials_per_task
        if args.shift_cm > 0:
            if not info["grasp_targets"]:
                env.close()
                continue
            bbox = placement_bbox(env, initial_states, info["objects"])
            relation, rel_ref = None, None
            if args.shift_object not in ("target", "distractor", "twin"):
                raise ValueError(f"unknown shift_object {args.shift_object}")
            if args.shift_object == "twin" and args.task_suite_name != "libero_spatial":
                raise ValueError("--args.shift-object twin is defined for libero_spatial only")
            if args.shift_relation.lower() == "true" or args.shift_object == "twin":
                from scripts.tracking import spatial_relations as rel

                if args.task_suite_name != "libero_spatial":
                    raise ValueError("--args.shift-relation is defined for libero_spatial only")
                ref = rel.task_reference(env, initial_states, task_id)
                relation = lambda inner, ref=ref: rel.check(inner, ref)
                rel_ref = ref
                logging.info(f"spatial relation rule for task {task_id}: {ref}")

        task_episodes, task_successes = 0, 0
        for episode_idx in range(n_trials):
            if (task_id, episode_idx) in done_keys:
                continue
            ep_name = f"{args.task_suite_name}_t{task_id:04d}_e{episode_idx:02d}"
            logging.info(f"\nTask: {task_description} | instruction given: {instruction!r}")

            # model.reset() is keyed on the instruction string; reset explicitly so that every episode starts clean
            model.reset(task_description=instruction)
            t, extra = 0, {}
            if args.shift_cm > 0 and args.shift_object != "target":  # control conditions: move a non-target object
                from scripts.tracking.distractor_shift import shift_other_and_settle

                target = info["grasp_targets"][0]  # same target as the target shift (one grasp target in object / spatial)
                obs, shift = shift_other_and_settle(env, initial_states[episode_idx], target, info["objects"], info["other_objects"],
                                                    args.shift_cm / 100.0, args.shift_object, args.num_steps_wait, bbox,
                                                    relation, rel_ref)
                if not shift["valid"]:
                    with open(log_dir / "discarded.jsonl", "a") as f:
                        f.write(json.dumps(dict(suite=args.task_suite_name, task_id=task_id, trial=episode_idx,
                                                shift_cm=args.shift_cm, shift=shift)) + "\n")
                    logging.info(f"Discarded initial state (no valid {args.shift_object} shift): task {task_id} trial {episode_idx}")
                    continue
                t = args.num_steps_wait
                extra = dict(shift_cm=args.shift_cm, shift_object=args.shift_object,
                             shift=dict(orig_pos=shift["orig_pos"], target_pos=shift["target_pos"], n_tried=shift["n_tried"],
                                        **shift["chosen"]))
            elif args.shift_cm > 0:  # target shift
                obs, shift = shift_and_settle(env, initial_states[episode_idx], info["grasp_targets"][0],
                                              info["objects"], args.shift_cm / 100.0, args.num_steps_wait, bbox, relation)
                if not shift["valid"]:
                    with open(log_dir / "discarded.jsonl", "a") as f:
                        f.write(json.dumps(dict(suite=args.task_suite_name, task_id=task_id, trial=episode_idx,
                                                shift_cm=args.shift_cm, shift=shift)) + "\n")
                    logging.info(f"Discarded initial state (no valid shift direction): task {task_id} trial {episode_idx}")
                    continue
                t = args.num_steps_wait  # the wait steps were done inside shift_and_settle
                extra = dict(shift_cm=args.shift_cm, shift=dict(orig_pos=shift["orig_pos"], n_tried=shift["n_tried"],
                                                                 **shift["chosen"]))
            else:
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
            rec = EpisodeRecorder(inner, info)

            step, done = 0, False
            replay_images = []
            start = time.time()
            while t < max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, reward, done, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue
                if step == 0:
                    rec.record_state(obs)

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                replay_images.append(img)
                state = np.concatenate(
                    (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                )
                obs_input = {"images": [img, wrist_img], "task_description": instruction, "step": step}
                if args.with_state == "true":
                    obs_input["state"] = np.expand_dims(state, axis=0)

                response = model.step(**obs_input)
                raw_action = response["raw_action"]
                world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
                rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
                open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
                gripper = _binarize_gripper_open(open_gripper)
                delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)

                obs, reward, done, _ = env.step(delta_action.tolist())
                rec.record_action(delta_action, open_gripper[0])
                rec.record_state(obs)
                if done:
                    break
                t += 1
                step += 1

            arr = rec.arrays()
            np.savez_compressed(log_dir / "steps" / f"{ep_name}.npz", **arr)
            video_path = None
            if args.save_video != "none":
                suffix = "success" if done else "failure"
                video_path = log_dir / "videos" / f"{ep_name}_{short_name(task_description.replace(' ', '_'), 60)}_{suffix}.mp4"
                imageio.mimwrite(video_path, [np.asarray(x) for x in replay_images], fps=10)

            summary = dict(
                model_tag=args.model_tag,
                ckpt=args.pretrained_path,
                suite=args.task_suite_name,
                task_id=task_id,
                trial=episode_idx,
                task_language=task_description,
                bddl_file=str(task.bddl_file),
                instruction=instruction,
                success=bool(done),
                n_policy_steps=int(len(arr["action"])),
                seconds=round(time.time() - start, 1),
                goal=info["goal"],
                entities=info["entities"],
                grasp_targets=info["grasp_targets"],
                objects=info["objects"],
                other_objects=info["other_objects"],
                steps_file=f"steps/{ep_name}.npz",
                video_file=str(video_path.relative_to(log_dir)) if video_path else None,
                **extra,
                **_quick_metrics(arr, info),
            )
            with open(summary_path, "a") as f:
                f.write(json.dumps(summary) + "\n")

            task_episodes += 1
            total_episodes += 1
            task_successes += int(done)
            total_successes += int(done)
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        if task_episodes:
            logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        env.close()

    if total_episodes:
        logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(eval_libero_logged)
