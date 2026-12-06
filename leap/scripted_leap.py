"""Timed scripted leap on top of a trained running policy. Read-only: changes no model and no env code.

Usage (from the repository root):
    python leap/scripted_leap.py [--checkpoint models/<run_id>_final.zip] [--episodes 20] [--leap-time 5.0]
                                    [--record] [--tag name]

The running policy is loaded as in src/evaluate.py: with its VecNormalize statistics, the run's own
results/<run_id>/config.yaml (evaluation_config: start heading as target, no leap commands),
deterministic actions, episode i seeded with seed + i (so the same forward commands as the n20
evaluation). Default checkpoint: Run R final, the final running model (the copy in running/model/).

In every episode the policy runs until --leap-time seconds, and then on until the gait clock is in a
good phase for a leap (within --phase-width of one of --phase-centers; at most about 0.2 s more with the
defaults; --phase-width 0 starts exactly at --leap-time). Then a fixed pattern takes over, the same for
all four legs (hips at 0; actions are offsets from the standing pose, times action_scale):
  1. crouch: thigh +1,   calf -1   for --crouch-steps control steps (default 8 = 0.16 s),
  2. push:   thigh -0.5, calf +1   for --push-steps steps (default 8 = 0.16 s),
  3. hold:   thigh 0,    calf -0.5 (knees a little bent, to land) for --hold-steps steps (default 50 = 1.0 s),
and then the policy takes over again. The pattern and the phases were found by read-only searches from
Run R running (see results/SETTINGS_CHANGES.md, "Timed scripted leap").

Terms:
- airborne: no part of the robot touches the floor.
- flight: the longest airborne stretch that starts during the scripted part.
- leap length: how far the trunk moves forward (along the heading at take-off) during that flight.
- peak rise: highest trunk height during the scripted part, minus the mean trunk height in the 1 s before it.
- lowest uprightness: smallest z-component of the trunk's up axis during the scripted part (1 = upright).
- after: the 1 s that starts 1 s after the policy takes over again (speed and trot score there).
- success: flight of at least --min-flight seconds and no fall in the whole episode.
Results are printed and written to results/<run_id>/eval/<run_id>_<steps>_scripted_leap.json
(or ..._scripted_leap_<tag>.json with --tag); --record saves a video in media/videos/<run_id>/.
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from envs.quadruped_env import QuadrupedEnv, evaluation_config  # noqa: E402
from evaluate import SubstepRecorder, parse_checkpoint  # noqa: E402

DEFAULT_CHECKPOINT = "running/model/ppo_flat_terrain_20261204-201155_final.zip"  # Run R final


class TimedLeap:
    """Policy for the running part, a fixed crouch-push-hold pattern from leap_step on."""

    def __init__(self, policy, leap_step, crouch_steps, push_steps, hold_steps, crouch, push, hold):
        self.policy = policy
        self.poses = {"crouch": np.tile([0.0, *crouch], 4), "push": np.tile([0.0, *push], 4),
                      "hold": np.tile([0.0, *hold], 4)}  # (hip, thigh, calf) for each of the four legs
        self.start = leap_step
        self.ends = np.cumsum([crouch_steps, push_steps, hold_steps]) + leap_step

    def stage(self, step):
        """Stage of control step `step` (0 = the first step of the episode)."""
        if step < self.start or step >= self.ends[2]:
            return "policy"
        return ("crouch", "push", "hold")[int(np.searchsorted(self.ends, step, side="right"))]

    def action(self, obs, step):
        st = self.stage(step)
        return self.policy(obs) if st == "policy" else self.poses[st]


def phase_of(step, dt, period):
    """Gait-clock phase at control step `step`, as QuadrupedEnv.gait_phase() computes it."""
    return round(step * dt / period, 9) % 1.0


def start_step(args, dt, period):
    """First control step at or after --leap-time whose gait phase is within --phase-width of a centre."""
    first = round(args.leap_time / dt)
    if args.phase_width <= 0:
        return first
    for step in range(first, first + 2 * round(period / dt) + 2):
        ph = phase_of(step, dt, period)
        if any(min(abs(ph - c), 1 - abs(ph - c)) <= args.phase_width + 1e-9 for c in args.phase_centers):
            return step
    sys.exit("no control step within two gait cycles matches --phase-centers / --phase-width")


def run_episode(env, ctrl, seed, recorder=None):
    """Run one episode with the timed leap; return per-step records."""
    obs, _ = env.reset(seed=seed)
    if recorder is not None:
        recorder.start_episode()
    rec = {k: [] for k in ("stage", "airborne", "z", "xy", "heading", "fwd", "trot", "up")}
    step = 0
    while True:
        action = ctrl.action(obs, step)
        rec["stage"].append(ctrl.stage(step))
        if recorder is not None:
            recorder.before_step(action)
        obs, _, terminated, truncated, info = env.step(action)
        if recorder is not None:
            recorder.after_step()
        rec["airborne"].append(not env._touching_floor())
        rec["z"].append(env.data.qpos[2]); rec["xy"].append(env.data.qpos[0:2].copy())
        rec["heading"].append(env.base_heading()); rec["fwd"].append(info["forward_vel"])
        rec["trot"].append(env._trot_timing_term(info["foot_contacts"], env.gait_phase()))
        rec["up"].append(env._body_rotation()[2, 2])
        step += 1
        if terminated or truncated:
            break
    if recorder is not None:
        recorder.stop_episode()
    rec = {k: np.array(v) for k, v in rec.items()}
    rec.update(command_vx=float(env.command[0]), fell=bool(terminated), steps=step)
    return rec


def leap_numbers(rec, ctrl, dt):
    """Flight, length, rise, landing and recovery numbers for one episode."""
    n, start = rec["steps"], ctrl.start
    scripted = rec["stage"] != "policy"
    scripted[ctrl.ends[2]:] = False
    best, best_range, k = 0, None, 0
    while k < n:  # longest airborne stretch that starts during the scripted part
        if rec["airborne"][k] and scripted[k]:
            j = k
            while j < n and rec["airborne"][j]:
                j += 1
            if j - k > best:
                best, best_range = j - k, (k, j)
            k = j
        else:
            k += 1
    length = 0.0
    if best_range:
        a, b = best_range
        h = rec["heading"][max(a - 1, 0)]
        length = float((rec["xy"][b - 1] - rec["xy"][max(a - 1, 0)]) @ np.array([np.cos(h), np.sin(h)]))
    second = round(1 / dt)
    before = slice(max(start - second, 0), min(start, n))
    idx = np.where(scripted[:n])[0]
    after = slice(int(ctrl.ends[2]) + second, int(ctrl.ends[2]) + 2 * second)
    reached_after = n >= int(ctrl.ends[2]) + 2 * second
    last = n - 1
    return {
        "command_vx": round(rec["command_vx"], 3),
        "fell": rec["fell"],
        "fell_at_s": round(n * dt, 2) if rec["fell"] else None,
        "fell_stage": ("before" if last < start else "scripted" if scripted[last] else "after") if rec["fell"] else None,
        "flight_s": round(best * dt, 2),
        "leap_length_m": round(length, 3),
        "peak_rise_m": round(float(rec["z"][idx].max() - rec["z"][before].mean()), 3) if len(idx) else None,
        "lowest_uprightness": round(float(rec["up"][idx].min()), 3) if len(idx) else None,
        "speed_before": round(float(rec["fwd"][before].mean()), 3),
        "speed_after": round(float(rec["fwd"][after].mean()), 3) if reached_after else None,
        "trot_before": round(float(rec["trot"][before].mean()), 3),
        "trot_after": round(float(rec["trot"][after].mean()), 3) if reached_after else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="running policy (default: Run R final)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--leap-time", type=float, default=5.0, help="earliest time (s) of the scripted leap")
    parser.add_argument("--phase-centers", type=float, nargs="+", default=[0.143, 0.6],
                        help="gait-clock phases (0-1) at which a leap may start")
    parser.add_argument("--phase-width", type=float, default=0.06,
                        help="allowed distance from a phase centre; 0 = start exactly at --leap-time")
    parser.add_argument("--crouch", type=float, nargs=2, default=[1.0, -1.0], metavar=("THIGH", "CALF"))
    parser.add_argument("--crouch-steps", type=int, default=8)
    parser.add_argument("--push", type=float, nargs=2, default=[-0.5, 1.0], metavar=("THIGH", "CALF"))
    parser.add_argument("--push-steps", type=int, default=8)
    parser.add_argument("--hold", type=float, nargs=2, default=[0.0, -0.5], metavar=("THIGH", "CALF"),
                        help="landing pose held after the push")
    parser.add_argument("--hold-steps", type=int, default=50)
    parser.add_argument("--min-flight", type=float, default=0.2, help="flight (s) that counts as a successful leap")
    parser.add_argument("--tag", default=None, help="added to the output names: ..._scripted_leap_<tag>")
    parser.add_argument("--record", action="store_true",
                        help="save a video of the first 3 episodes in media/videos/<run_id>/")
    parser.add_argument("--slowmo", type=float, default=0.25, help="video playback speed factor")
    parser.add_argument("--video-seconds", type=float, default=10.0, help="simulated seconds of each episode in the video")
    args = parser.parse_args()
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may only contain letters, digits, '_' and '-'")

    zip_path, stats_path, run_id, steps_tag = parse_checkpoint(ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else args.checkpoint)
    config_path = ROOT / "results" / run_id / "config.yaml"
    with open(config_path) as f:
        env_cfg = evaluation_config(yaml.safe_load(f)["env"])

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = QuadrupedEnv.from_config(env_cfg)
    env.action_space.seed(args.seed)
    norm = VecNormalize.load(str(stats_path), DummyVecEnv([lambda: QuadrupedEnv.from_config(env_cfg)]))
    norm.training = False
    model = PPO.load(str(zip_path), device="cpu")
    model.set_random_seed(args.seed)

    def policy(obs):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        return action

    ctrl = TimedLeap(policy, start_step(args, env.dt, env.gait_period), args.crouch_steps, args.push_steps, args.hold_steps,
                     args.crouch, args.push, args.hold)
    suffix = f"_{args.tag}" if args.tag else ""
    video = ROOT / "media" / "videos" / run_id / f"{run_id}_{steps_tag}_scripted_leap{suffix}.mp4"
    recorder = SubstepRecorder(env, str(video), args.slowmo, args.video_seconds) if args.record else None
    try:
        episodes = [leap_numbers(run_episode(env, ctrl, args.seed + i, recorder if i < 3 else None), ctrl, env.dt)
                    for i in range(args.episodes)]
    finally:
        if recorder is not None:
            recorder.close()
        env.close()

    def mean(key):
        vals = [r[key] for r in episodes if r[key] is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    ok = [r for r in episodes if r["flight_s"] >= args.min_flight - 1e-9 and not r["fell"]]
    record = {
        "checkpoint": str(zip_path.resolve().relative_to(ROOT)),
        "config": str(config_path.relative_to(ROOT)),
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed, "episodes": len(episodes), "leap_time_s": args.leap_time, "min_flight_s": args.min_flight,
        "phase_centers": args.phase_centers, "phase_width": args.phase_width,
        "leap_start_s": round(ctrl.start * env.dt, 2), "leap_start_phase": round(phase_of(ctrl.start, env.dt, env.gait_period), 3),
        "pattern": {"crouch": {"thigh": args.crouch[0], "calf": args.crouch[1], "steps": args.crouch_steps},
                    "push": {"thigh": args.push[0], "calf": args.push[1], "steps": args.push_steps},
                    "hold": {"thigh": args.hold[0], "calf": args.hold[1], "steps": args.hold_steps}, "hips": 0.0},
        "success_rate": round(len(ok) / len(episodes), 3),
        "falls": sum(r["fell"] for r in episodes),
        "falls_during_script": sum(r["fell_stage"] == "scripted" for r in episodes),
        "falls_after_handover": sum(r["fell_stage"] == "after" for r in episodes),
        "flight_s_mean": mean("flight_s"), "flight_s_min": min(r["flight_s"] for r in episodes),
        "flight_s_max": max(r["flight_s"] for r in episodes),
        "leap_length_m_mean": mean("leap_length_m"), "peak_rise_m_mean": mean("peak_rise_m"),
        "lowest_uprightness_mean": mean("lowest_uprightness"),
        "speed_before_mean": mean("speed_before"), "speed_after_mean": mean("speed_after"),
        "trot_before_mean": mean("trot_before"), "trot_after_mean": mean("trot_after"),
        "video": str(video.relative_to(ROOT)) if args.record else None,
        "per_episode": [{"seed": args.seed + i, **r} for i, r in enumerate(episodes)],
    }

    print(f"{run_id} {steps_tag} with a scripted leap at {record['leap_start_s']} s (gait phase "
          f"{record['leap_start_phase']}; earliest {args.leap_time} s): {len(episodes)} episodes")
    print("  seed  command  flight  length   rise  upright  speed before/after  trot before/after  fell")
    for row in record["per_episode"]:
        nan = float("nan")
        print(f"  {row['seed']:4d}  {row['command_vx']:6.3f}  {row['flight_s']:5.2f} s  {row['leap_length_m']:+5.2f} m"
              f"  {row['peak_rise_m']:+5.3f} m  {row['lowest_uprightness']:6.3f}"
              f"  {row['speed_before']:+.2f} / {row['speed_after'] if row['speed_after'] is not None else nan:+.2f}"
              f"  {row['trot_before']:.2f} / {row['trot_after'] if row['trot_after'] is not None else nan:.2f}"
              + (f"  FELL at {row['fell_at_s']} s ({row['fell_stage']})" if row["fell"] else ""))
    print(f"  success (flight >= {args.min_flight} s, no fall): {record['success_rate'] * 100:.0f} % | falls {record['falls']}"
          f" ({record['falls_during_script']} during the script, {record['falls_after_handover']} after the hand-over)")
    print(f"  flight mean {record['flight_s_mean']} s ({record['flight_s_min']}-{record['flight_s_max']}) | length "
          f"{record['leap_length_m_mean']} m | rise {record['peak_rise_m_mean']} m | speed {record['speed_before_mean']}"
          f" -> {record['speed_after_mean']} m/s | trot {record['trot_before_mean']} -> {record['trot_after_mean']}")
    if args.record:
        print(f"Saved video to {video.relative_to(ROOT)}: {recorder.frames} frames at {recorder.fps:g} fps")
        if recorder.mismatches:
            print(f"WARNING: video frames differed from the simulation at {recorder.mismatches} steps")

    out = ROOT / "results" / run_id / "eval" / f"{run_id}_{steps_tag}_scripted_leap{suffix}.json"
    if out.exists():
        print(f"WARNING: overwriting existing results file {out.relative_to(ROOT)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved scripted-leap statistics to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
