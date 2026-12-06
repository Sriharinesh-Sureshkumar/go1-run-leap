"""Evaluate a policy and optionally render / record a video.

Usage:
    python src/evaluate.py --random --episodes 5
    python src/evaluate.py --random --record media/videos/random_policy.mp4
    python src/evaluate.py --random --render          # live viewer (needs a screen)
    python src/evaluate.py --checkpoint models/<run_id>_<steps>_steps.zip
    MUJOCO_GL=egl python src/evaluate.py --checkpoint models/<run_id>_final.zip --record --slowmo 0.25

A checkpoint is loaded together with its VecNormalize statistics
(models/<run_id>_vecnormalize_<steps>_steps.pkl or ..._vecnormalize_final.pkl).
Without --config, the env is built from the run's own results/<run_id>/config.yaml.
Checkpoint results are written to results/<run_id>/eval/<run_id>_<steps>_steps.json;
a bare --record saves the first 3 episodes to media/videos/<run_id>/<run_id>_<steps>_steps.mp4.
--tag <name> adds "_<name>" to both names (e.g. <run_id>_final_<name>.json), so a second
evaluation of the same checkpoint does not overwrite the first. Existing files are never
overwritten silently: a warning names them.

Videos are rendered at every physics sub-step (250 Hz) where needed, so slow motion stays
smooth: --slowmo 1 gives 50 fps, --slowmo 0.25 gives 62.5 fps. --video-seconds caps how
much of each episode goes into the video; the statistics always use full episodes.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import yaml

from envs import env_class
from envs.quadruped_env import QuadrupedEnv, evaluation_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/train_config.yaml"
AUTO = "auto"            # value of a bare --record
VIDEO_EPISODES = 3       # a checkpoint video holds the first 3 episodes
CHECKPOINT_NAME = re.compile(r"^(?P<run_id>.+)_(?P<tag>\d+_steps|final)$")
MIN_VIDEO_FPS = 50       # render often enough to reach at least this frame rate


class SubstepRecorder:
    """Record video frames at physics sub-step resolution, without changing the env.

    The env runs frame_skip physics steps inside env.step(). Before each env.step()
    this recorder copies the simulation state into a shadow MjData, applies the same
    joint targets the env will apply, and renders the shadow's sub-steps. MuJoCo is
    deterministic, so the shadow ends in the same state as the env; this is checked
    after every step. The env itself, and therefore every statistic, is untouched.
    """

    def __init__(self, env, path, slowmo, max_seconds):
        import imageio

        physics_hz = 1.0 / env.model.opt.timestep
        # Render every `stride` physics steps: the largest stride that still gives
        # at least MIN_VIDEO_FPS at this playback speed (but no more than once per control step).
        self.stride = int(min(env.frame_skip, max(1, physics_hz * slowmo // MIN_VIDEO_FPS)))
        self.fps = physics_hz / self.stride * slowmo
        self.max_substeps = int(round(max_seconds * physics_hz))
        self.env = env
        self.shadow = mujoco.MjData(env.model)
        self.renderer = mujoco.Renderer(env.model, height=env.render_height, width=env.render_width)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(path, fps=self.fps)
        self.frames = 0
        self.mismatches = 0
        self.active = False

    def _frame(self, data):
        self.renderer.update_scene(data, camera="tracking")
        self.writer.append_data(self.renderer.render())
        self.frames += 1

    def start_episode(self):
        self.active, self.substeps = True, 0
        self._frame(self.env.data)

    def stop_episode(self):
        self.active = False

    def before_step(self, action):
        if not self.active or self.substeps >= self.max_substeps:
            return
        env = self.env
        mujoco.mj_copyData(self.shadow, env.model, env.data)
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)  # as in QuadrupedEnv.step
        self.shadow.ctrl[:] = np.clip(env.default_joint_pos + env.action_scale * action,
                                      env.ctrl_low, env.ctrl_high)
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, self.shadow)
            self.substeps += 1
            if self.substeps % self.stride == 0 and self.substeps <= self.max_substeps:
                self._frame(self.shadow)
        self._check = True

    def after_step(self):
        if getattr(self, "_check", False):
            self._check = False
            if not np.array_equal(self.shadow.qpos, self.env.data.qpos):
                self.mismatches += 1

    def close(self):
        self.writer.close()
        self.renderer.close()


def run_episode(env, policy, seed, recorder=None, realtime=False):
    """Run one episode and return its statistics."""
    obs, info = env.reset(seed=seed)
    if recorder is not None:
        recorder.start_episode()
    total_reward, forward_vels, yaw_rates = 0.0, [], []
    while True:
        start = time.perf_counter()
        action = policy(obs)
        if recorder is not None:
            recorder.before_step(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if recorder is not None:
            recorder.after_step()
        total_reward += reward
        forward_vels.append(info["forward_vel"])
        yaw_rates.append(env.base_velocity()[1][2])  # body-frame turning rate (rad/s)
        if realtime:
            time.sleep(max(0.0, env.dt - (time.perf_counter() - start)))
        if terminated or truncated:
            if recorder is not None:
                recorder.stop_episode()
            return {
                "return": total_reward,
                "duration_s": env.step_count * env.dt,
                "length_steps": env.step_count,
                "command_vx": env.command[0],
                "mean_forward_vel": float(np.mean(forward_vels)),
                "mean_abs_yaw_rate": float(np.mean(np.abs(yaw_rates))),
                "fell": terminated,
            }


def parse_checkpoint(path):
    """Return (zip path, VecNormalize path, run_id, tag) for a checkpoint .zip."""
    path = Path(path)
    if path.suffix == "":
        path = path.with_name(path.name + ".zip")
    if path.suffix != ".zip":
        sys.exit(f"Checkpoint must be a .zip file from models/, got: {path.name}")
    match = CHECKPOINT_NAME.match(path.stem)
    if match is None:
        sys.exit(f"Checkpoint name not understood: {path.name}\n"
                 "Expected <run_id>_<steps>_steps.zip or <run_id>_final.zip (as saved by src/train.py).")
    if not path.exists():
        sys.exit(f"Checkpoint not found: {path}")
    run_id, tag = match["run_id"], match["tag"]
    stats = path.with_name(f"{run_id}_vecnormalize_{tag}.pkl")
    if not stats.exists():
        sys.exit(f"VecNormalize statistics not found: {stats}\n"
                 "The policy was trained on normalised observations and cannot be evaluated without them.")
    return path, stats, run_id, tag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None,
                        help=f"default: the run's results/<run_id>/config.yaml for --checkpoint, "
                             f"else {DEFAULT_CONFIG}")
    parser.add_argument("--checkpoint", default=None, help="models/<run_id>_<steps>_steps.zip or <run_id>_final.zip")
    parser.add_argument("--random", action="store_true", help="use random actions (baseline)")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions as in training (default: deterministic mean action)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record", nargs="?", const=AUTO, default=None,
                        help="path to save an mp4 video; with --checkpoint a bare --record saves to "
                             "media/videos/<run_id>/<run_id>_<steps>_steps.mp4")
    parser.add_argument("--slowmo", type=float, default=1.0,
                        help="video playback speed factor, e.g. 0.25 = four times slower")
    parser.add_argument("--tag", default=None,
                        help="added to checkpoint output names, e.g. <run_id>_final_<tag>.json / .mp4")
    parser.add_argument("--leap-time", type=float, default=None,
                        help="for runs trained with leap_command: give every episode one leap command at this time (s); "
                             "use with --tag, e.g. --tag n20_leap5")
    parser.add_argument("--video-seconds", type=float, default=10.0,
                        help="simulated seconds of each episode to put in the video (statistics use full episodes)")
    args = parser.parse_args()

    if args.random == (args.checkpoint is not None):
        parser.error("give exactly one of --checkpoint <path> or --random")
    if args.slowmo <= 0:
        parser.error("--slowmo must be positive")
    if args.video_seconds <= 0:
        parser.error("--video-seconds must be positive")
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may only contain letters, digits, '_' and '-'")
    if args.tag is not None and args.random:
        parser.error("--tag names checkpoint outputs; with --random, choose the --record path yourself")
    suffix = f"_{args.tag}" if args.tag else ""
    if args.random and args.record == AUTO:
        parser.error("with --random, give the video path: --record <path>.mp4")

    ckpt = None
    if args.checkpoint is not None:
        zip_path, stats_path, run_id, tag = parse_checkpoint(args.checkpoint)
        ckpt = {"zip": zip_path, "stats": stats_path, "run_id": run_id, "tag": tag}
        run_config = ROOT / "results" / run_id / "config.yaml"
        if args.config is None:
            args.config = str(run_config) if run_config.exists() else DEFAULT_CONFIG
        if args.record == AUTO:
            args.record = str(ROOT / "media" / "videos" / run_id / f"{run_id}_{tag}{suffix}.mp4")
    elif args.config is None:
        args.config = DEFAULT_CONFIG

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["env"] = evaluation_config(cfg["env"], leap_time=args.leap_time)  # no random offsets or leaps in evaluation

    render_mode = "human" if args.render else None  # videos use their own renderer
    env = env_class(cfg["env"]).from_config(cfg["env"], render_mode=render_mode)
    env.action_space.seed(args.seed)

    if ckpt is None:
        def policy(obs):
            return env.action_space.sample()
    else:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        stats = VecNormalize.load(str(ckpt["stats"]), DummyVecEnv([lambda: env_class(cfg["env"]).from_config(cfg["env"])]))
        stats.training = False      # do not update the running statistics
        stats.norm_reward = False   # report raw rewards
        model = PPO.load(str(ckpt["zip"]), device="cpu")
        model.set_random_seed(args.seed)
        deterministic = not args.stochastic

        def policy(obs):
            action, _ = model.predict(stats.normalize_obs(obs), deterministic=deterministic)
            return action

        print(f"Checkpoint {ckpt['zip'].name} with {ckpt['stats'].name}; config {args.config}; "
              f"{'deterministic' if deterministic else 'stochastic'} actions")

    if args.record and Path(args.record).exists():
        print(f"WARNING: overwriting existing video {args.record}")
    recorder = SubstepRecorder(env, args.record, args.slowmo, args.video_seconds) if args.record else None
    video_episodes = VIDEO_EPISODES if ckpt is not None else args.episodes

    results = []
    try:
        for ep in range(args.episodes):
            r = run_episode(env, policy, seed=args.seed + ep,
                            recorder=recorder if ep < video_episodes else None, realtime=args.render)
            results.append(r)
            print(
                f"episode {ep + 1}: return {r['return']:7.2f} | lasted {r['duration_s']:5.2f} s | "
                f"command vx {r['command_vx']:.2f} m/s | mean vx {r['mean_forward_vel']:+.2f} m/s | "
                f"{'fell' if r['fell'] else 'did not fall'} | mean |yaw rate| {r['mean_abs_yaw_rate']:.3f} rad/s"
            )
    finally:
        if recorder is not None:
            recorder.close()
        env.close()

    averages = {
        "return": float(np.mean([r["return"] for r in results])),
        "episode_length_s": float(np.mean([r["duration_s"] for r in results])),
        "episode_length_steps": float(np.mean([r["length_steps"] for r in results])),
        "forward_velocity": float(np.mean([r["mean_forward_vel"] for r in results])),
        "fall_rate": float(np.mean([r["fell"] for r in results])),
        "abs_yaw_rate": float(np.mean([r["mean_abs_yaw_rate"] for r in results])),
    }
    print("\nAverage over", len(results), "episodes")
    print(f"  return:           {averages['return']:.2f}")
    print(f"  episode length:   {averages['episode_length_s']:.2f} s")
    print(f"  forward velocity: {averages['forward_velocity']:+.3f} m/s")
    print(f"  fall rate:        {averages['fall_rate'] * 100:.0f} %")
    print(f"  mean |yaw rate|:  {averages['abs_yaw_rate']:.3f} rad/s")
    if args.record:
        print(f"Saved video to {args.record}: {recorder.frames} frames at {recorder.fps:g} fps "
              f"({recorder.frames / recorder.fps:.1f} s), up to {args.video_seconds:g} s of each of the first "
              f"{min(video_episodes, len(results))} episodes")
        if recorder.mismatches:
            print(f"WARNING: video frames differed from the simulation at {recorder.mismatches} steps; "
                  "the video is not exact.")

    if ckpt is not None:
        rel = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)
        out = ROOT / "results" / ckpt["run_id"] / "eval" / f"{ckpt['run_id']}_{ckpt['tag']}{suffix}.json"
        if out.exists():
            print(f"WARNING: overwriting existing results file {rel(out)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "checkpoint": rel(ckpt["zip"]),
            "vecnormalize": rel(ckpt["stats"]),
            "config": rel(args.config),
            "evaluated": datetime.now().isoformat(timespec="seconds"),
            "seed": args.seed,
            "actions": "stochastic" if args.stochastic else "deterministic",
            "episodes": len(results),
            "averages": {k: round(v, 4) for k, v in averages.items()},
            "per_episode": [
                {"seed": args.seed + i, "return": round(float(r["return"]), 4),
                 "length_steps": int(r["length_steps"]), "duration_s": round(float(r["duration_s"]), 2),
                 "command_vx": round(float(r["command_vx"]), 3),
                 "mean_forward_vel": round(r["mean_forward_vel"], 4), "fell": bool(r["fell"]),
                 "mean_abs_yaw_rate": round(r["mean_abs_yaw_rate"], 4)}
                for i, r in enumerate(results)
            ],
            "video": rel(args.record) if args.record else None,
        }
        with open(out, "w") as f:
            json.dump(record, f, indent=2)
        print(f"Saved results to {rel(out)}")


if __name__ == "__main__":
    main()
