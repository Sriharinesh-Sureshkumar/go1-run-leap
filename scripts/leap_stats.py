"""Measure commanded leaps of a policy trained with leap_command. Read-only: changes no model.

Usage (from the repository root):
    python scripts/leap_stats.py --checkpoint models/<run_id>_final.zip [--episodes 20] [--leap-time 5.0] [--tag name]

The checkpoint is loaded as in src/evaluate.py: with its VecNormalize statistics, the run's own
results/<run_id>/config.yaml, deterministic actions, episode i seeded with seed + i (so the same
forward commands as the n20 evaluation). Every episode gets one leap command at --leap-time
seconds (evaluation_config); the target heading is the start heading. Results are printed and
written to results/<run_id>/eval/<run_id>_<steps>_leap.json (or ..._leap_<tag>.json with --tag).

Terms:
- airborne: no part of the robot touches the floor.
- flight: the longest stretch of airborne steps that starts in the leap window or the recovery time.
- leap length: how far the trunk moves forward (along the heading at the start of the flight) during that flight.
- peak rise: highest trunk height in the window and recovery time, minus the mean trunk height in the 1 s before the window.
- trot after: mean trot_timing score (0-1) in the 1 s after the recovery time.
- success: flight of at least --min-flight seconds and no fall in the whole episode.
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
from evaluate import parse_checkpoint  # noqa: E402


def run_episode(env, policy, seed):
    """Run one episode with a leap command; return per-step records."""
    obs, _ = env.reset(seed=seed)
    rec = {k: [] for k in ("phase", "airborne", "z", "xy", "heading", "fwd", "trot")}
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        rec["phase"].append(info["leap_phase"]); rec["airborne"].append(info["airborne"])
        rec["z"].append(env.data.qpos[2]); rec["xy"].append(env.data.qpos[0:2].copy())
        rec["heading"].append(env.base_heading()); rec["fwd"].append(info["forward_vel"])
        rec["trot"].append(env._trot_timing_term(info["foot_contacts"], env.gait_phase()))
        if terminated or truncated:
            break
    rec = {k: np.array(v) for k, v in rec.items()}
    rec.update(command_vx=float(env.command[0]), fell=bool(terminated), steps=len(rec["z"]),
               start=env.leap_start_step)
    return rec


def leap_numbers(rec, dt):
    """Flight, length, peak rise, landing and trot numbers for one episode."""
    n, start = rec["steps"], rec["start"] - 1  # record index of the first step in the window
    in_leap = np.isin(rec["phase"], ["window", "recovery"])
    best, best_range, k = 0, None, 0
    while k < n:  # longest airborne stretch that starts in the window or recovery time
        if rec["airborne"][k] and in_leap[k]:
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
    before = slice(max(start - round(1 / dt), 0), start)
    leap_idx = np.where(in_leap)[0]
    after_rec = np.where(rec["phase"] == "after")[0][: round(1 / dt)]
    reached_after = len(after_rec) > 0
    return {
        "command_vx": round(rec["command_vx"], 3),
        "fell": rec["fell"],
        "fell_at_s": round(rec["steps"] * dt, 2) if rec["fell"] else None,
        "fell_during_leap": bool(rec["fell"] and in_leap[-1]),  # the last step was in the window or recovery time
        "flight_s": round(best * dt, 2),
        "airborne_in_window_s": round(float(np.sum(rec["airborne"][rec["phase"] == "window"])) * dt, 2),
        "leap_length_m": round(length, 3),
        "peak_rise_m": round(float(rec["z"][leap_idx].max() - rec["z"][before].mean()), 3) if len(leap_idx) else None,
        "speed_before": round(float(rec["fwd"][before].mean()), 3),
        "speed_after": round(float(rec["fwd"][after_rec].mean()), 3) if reached_after else None,
        "trot_before": round(float(rec["trot"][before].mean()), 3),
        "trot_after": round(float(rec["trot"][after_rec].mean()), 3) if reached_after else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="models/<run_id>_<steps>_steps.zip or <run_id>_final.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--leap-time", type=float, default=5.0, help="time (s) of the leap command in every episode")
    parser.add_argument("--min-flight", type=float, default=0.2, help="flight (s) that counts as a successful leap")
    parser.add_argument("--tag", default=None, help="added to the output name: ..._leap_<tag>.json")
    args = parser.parse_args()
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may only contain letters, digits, '_' and '-'")

    zip_path, stats_path, run_id, steps_tag = parse_checkpoint(args.checkpoint)
    config_path = ROOT / "results" / run_id / "config.yaml"
    with open(config_path) as f:
        env_cfg = yaml.safe_load(f)["env"]
    if not env_cfg.get("leap_command"):
        sys.exit(f"{run_id} was not trained with leap_command: true")
    env_cfg = evaluation_config(env_cfg, leap_time=args.leap_time)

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

    episodes = [leap_numbers(run_episode(env, policy, args.seed + i), env.dt) for i in range(args.episodes)]
    env.close()

    def mean(key, rows=episodes):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    ok = [r for r in episodes if r["flight_s"] >= args.min_flight - 1e-9 and not r["fell"]]
    record = {
        "checkpoint": str(zip_path.resolve().relative_to(ROOT)),
        "config": str(config_path.relative_to(ROOT)),
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed, "episodes": len(episodes), "leap_time_s": args.leap_time, "min_flight_s": args.min_flight,
        "success_rate": round(len(ok) / len(episodes), 3),
        "falls": sum(r["fell"] for r in episodes),
        "falls_during_leap": sum(r["fell_during_leap"] for r in episodes),
        "leaps_with_any_flight": sum(r["flight_s"] > 0 for r in episodes),
        "flight_s_mean": mean("flight_s"), "flight_s_max": max(r["flight_s"] for r in episodes),
        "leap_length_m_mean": mean("leap_length_m"), "peak_rise_m_mean": mean("peak_rise_m"),
        "speed_before_mean": mean("speed_before"), "speed_after_mean": mean("speed_after"),
        "trot_before_mean": mean("trot_before"), "trot_after_mean": mean("trot_after"),
        "per_episode": [{"seed": args.seed + i, **r} for i, r in enumerate(episodes)],
    }

    print(f"{run_id} {steps_tag}: {len(episodes)} episodes, leap command at {args.leap_time} s")
    print("  seed  command  flight  length   rise   speed before/after  trot before/after  fell")
    for row in record["per_episode"]:
        print(f"  {row['seed']:4d}  {row['command_vx']:6.3f}  {row['flight_s']:5.2f} s  {row['leap_length_m']:+5.2f} m"
              f"  {row['peak_rise_m'] if row['peak_rise_m'] is not None else float('nan'):+5.3f} m"
              f"  {row['speed_before']:+.2f} / {row['speed_after'] if row['speed_after'] is not None else float('nan'):+.2f}"
              f"  {row['trot_before']:.2f} / {row['trot_after'] if row['trot_after'] is not None else float('nan'):.2f}"
              + (f"  FELL at {row['fell_at_s']} s" if row["fell"] else ""))
    print(f"  success (flight >= {args.min_flight} s, no fall): {record['success_rate'] * 100:.0f} % | falls {record['falls']}"
          f" ({record['falls_during_leap']} during the leap) | any flight in {record['leaps_with_any_flight']} episodes")
    print(f"  flight mean {record['flight_s_mean']} s (max {record['flight_s_max']}) | length {record['leap_length_m_mean']} m"
          f" | rise {record['peak_rise_m_mean']} m | speed {record['speed_before_mean']} -> {record['speed_after_mean']} m/s"
          f" | trot {record['trot_before_mean']} -> {record['trot_after_mean']}")

    suffix = f"_{args.tag}" if args.tag else ""
    out = ROOT / "results" / run_id / "eval" / f"{run_id}_{steps_tag}_leap{suffix}.json"
    if out.exists():
        print(f"WARNING: overwriting existing results file {out.relative_to(ROOT)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved leap statistics to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
