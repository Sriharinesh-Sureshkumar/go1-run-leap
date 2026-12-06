"""Measure how straight a trained policy runs (heading drift and wobble). Read-only: changes no model.

Usage (from the repository root):
    python scripts/heading_stats.py --checkpoint models/<run_id>_final.zip [--episodes 20] [--tag name]

The checkpoint is loaded as in src/evaluate.py: with its VecNormalize statistics, the
run's own results/<run_id>/config.yaml, deterministic actions, episode i seeded with
seed + i (so the same commands as the n20 evaluation). Results are printed and written to
results/<run_id>/eval/<run_id>_<steps>_heading.json (or ..._heading_<tag>.json with --tag).

Terms:
- heading: the trunk's yaw angle in the world, from its orientation quaternion, unwrapped
  so it can pass +-180 deg. Heading change = heading at the end - heading at reset (+ = left).
- sideways drift: distance of the final position from the straight line along the start
  heading (+ = left of the line).
- slow part of the yaw rate: its centred 1 s moving average (steady turning, "drift");
  fast part: the rest (wobble within each step). The first and last 1 s of each episode
  are left out of this split (start-up and the edge of the average).
- RMS: root mean square, the typical size of a signal that goes both ways.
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

SLOW_WINDOW_S = 1.0  # moving-average window that separates drift (slow) from wobble (fast)


def run_episode(env, policy, seed):
    """Run one episode; return the per-step world heading, yaw rate, position and forward speed."""
    obs, _ = env.reset(seed=seed)
    headings, rates, xys, fwd = [env.base_heading()], [], [env.data.qpos[0:2].copy()], []
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        headings.append(env.base_heading())
        rates.append(env.base_velocity()[1][2])  # body-frame yaw rate (rad/s)
        xys.append(env.data.qpos[0:2].copy())
        fwd.append(info["forward_vel"])
        if terminated or truncated:
            break
    headings = np.unwrap(np.array(headings))
    xys = np.array(xys)
    d = xys[-1] - xys[0]
    side = -np.sin(headings[0]) * d[0] + np.cos(headings[0]) * d[1]  # > 0: ended left of the start line
    rates = np.array(rates)
    return {
        "command_vx": float(env.command[0]),
        "fell": bool(terminated),
        "steps": len(rates),
        "heading_change_rad": float(headings[-1] - headings[0]),
        "heading_change_yaw_rate_integral_rad": float(rates.sum() * env.dt),  # old metric, for comparison
        "sideways_drift_m": float(side),
        "mean_abs_yaw_rate": float(np.abs(rates).mean()),
        "mean_forward_vel": float(np.mean(fwd)),
        "rates": rates,
    }


def drift_and_wobble(episodes, dt, gait_period):
    """Split each yaw-rate trace into slow (drift) and fast (wobble) parts; return their sizes."""
    window = int(round(SLOW_WINDOW_S / dt))
    cycle = int(round(gait_period / dt))  # steps per gait cycle
    slow_all, fast_all, p2p_rate, p2p_head = [], [], [], []
    for ep in episodes:
        r = ep["rates"]
        if len(r) <= 2 * window + cycle:  # too short (e.g. an early fall) to split
            continue
        slow = np.convolve(r, np.ones(window) / window, mode="same")
        keep = slice(window, len(r) - window)
        s, f = slow[keep], (r - slow)[keep]
        slow_all.append(s)
        fast_all.append(f)
        head_fast = np.cumsum(f) * dt  # heading swing from the fast part alone (rad)
        head_fast -= np.convolve(head_fast, np.ones(cycle) / cycle, mode="same")  # remove leftover trend
        for k in range(0, len(f) - cycle, cycle):
            p2p_rate.append(f[k:k + cycle].max() - f[k:k + cycle].min())
            p2p_head.append(head_fast[k:k + cycle].max() - head_fast[k:k + cycle].min())
    if not slow_all:
        return {}
    slow_c, fast_c = np.concatenate(slow_all), np.concatenate(fast_all)
    n = min(len(f) for f in fast_all)
    spec = np.mean([np.abs(np.fft.rfft(f[:n] - f[:n].mean())) ** 2 for f in fast_all], axis=0)
    freqs = np.fft.rfftfreq(n, dt)
    top3 = np.argsort(spec[1:])[::-1][:3] + 1
    return {
        "episodes_used": len(slow_all),
        "slow_drift_rms_rad_s": round(float(np.sqrt(np.mean(slow_c ** 2))), 4),
        "wobble_rms_rad_s": round(float(np.sqrt(np.mean(fast_c ** 2))), 4),
        "wobble_share_of_power": round(float(np.mean(fast_c ** 2) / (np.mean(fast_c ** 2) + np.mean(slow_c ** 2))), 3),
        "wobble_p2p_per_cycle_rate_rad_s": round(float(np.mean(p2p_rate)), 3),
        "wobble_p2p_per_cycle_heading_deg": round(float(np.degrees(np.mean(p2p_head))), 2),
        "wobble_fft_top3_hz": [round(float(freqs[j]), 2) for j in top3],
        "foot_rhythm_hz": round(1.0 / gait_period, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="models/<run_id>_<steps>_steps.zip or <run_id>_final.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="added to the output name: ..._heading_<tag>.json")
    args = parser.parse_args()
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may only contain letters, digits, '_' and '-'")

    zip_path, stats_path, run_id, steps_tag = parse_checkpoint(args.checkpoint)
    config_path = ROOT / "results" / run_id / "config.yaml"
    with open(config_path) as f:
        env_cfg = evaluation_config(yaml.safe_load(f)["env"])  # target heading = start heading

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = QuadrupedEnv.from_config(env_cfg)
    env.action_space.seed(args.seed)
    norm = VecNormalize.load(str(stats_path), DummyVecEnv([lambda: QuadrupedEnv.from_config(env_cfg)]))
    norm.training = False  # do not update the running statistics
    model = PPO.load(str(zip_path), device="cpu")
    model.set_random_seed(args.seed)

    def policy(obs):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        return action

    episodes = [run_episode(env, policy, args.seed + i) for i in range(args.episodes)]
    env.close()

    dyaw = np.array([ep["heading_change_rad"] for ep in episodes])
    cmds = np.array([ep["command_vx"] for ep in episodes])
    sides = np.array([ep["sideways_drift_m"] for ep in episodes])
    corr = float(np.corrcoef(cmds, dyaw)[0, 1]) if len(episodes) > 1 and np.std(dyaw) > 0 else None
    record = {
        "checkpoint": str(zip_path.resolve().relative_to(ROOT)),
        "config": str(config_path.relative_to(ROOT)),
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "episodes": len(episodes),
        "fall_rate": float(np.mean([ep["fell"] for ep in episodes])),
        "heading_change_rad_mean": round(float(dyaw.mean()), 3),
        "heading_change_rad_std": round(float(dyaw.std()), 3),
        "episodes_left": int((dyaw > 0).sum()),
        "episodes_right": int((dyaw < 0).sum()),
        "heading_change_abs_rad_mean": round(float(np.abs(dyaw).mean()), 3),
        "heading_change_abs_deg_mean": round(float(np.degrees(np.abs(dyaw).mean())), 1),
        "biggest_turn_deg": round(float(np.degrees(np.abs(dyaw).max())), 1),
        "heading_change_yaw_rate_integral_rad_mean": round(
            float(np.mean([ep["heading_change_yaw_rate_integral_rad"] for ep in episodes])), 3),
        "sideways_drift_m_mean": round(float(sides.mean()), 2),
        "sideways_drift_abs_m_mean": round(float(np.abs(sides).mean()), 2),
        "mean_abs_yaw_rate_rad_s": round(float(np.mean([ep["mean_abs_yaw_rate"] for ep in episodes])), 3),
        "corr_command_heading_change": None if corr is None else round(corr, 3),
        **drift_and_wobble(episodes, env.dt, env.gait_period),
        "per_episode": [
            {"seed": args.seed + i, "command_vx": round(ep["command_vx"], 3), "fell": ep["fell"], "steps": ep["steps"],
             "heading_change_deg": round(float(np.degrees(ep["heading_change_rad"])), 1),
             "sideways_drift_m": round(ep["sideways_drift_m"], 2),
             "mean_abs_yaw_rate": round(ep["mean_abs_yaw_rate"], 3),
             "mean_forward_vel": round(ep["mean_forward_vel"], 3)}
            for i, ep in enumerate(episodes)
        ],
    }

    print(f"{run_id} {steps_tag}: {record['episodes']} episodes, fall rate {record['fall_rate'] * 100:.0f} %")
    print("  seed  command  heading change  sideways drift  mean |yaw rate|  forward speed")
    for row in record["per_episode"]:
        print(f"  {row['seed']:4d}  {row['command_vx']:6.3f}  {row['heading_change_deg']:+10.1f} deg"
              f"  {row['sideways_drift_m']:+10.2f} m  {row['mean_abs_yaw_rate']:10.3f} rad/s"
              f"  {row['mean_forward_vel']:+8.3f} m/s" + ("  FELL" if row["fell"] else ""))
    print(f"  heading change: mean {np.degrees(record['heading_change_rad_mean']):+.1f} deg, "
          f"std {np.degrees(record['heading_change_rad_std']):.1f} deg | left {record['episodes_left']} / "
          f"right {record['episodes_right']}")
    print(f"  mean |heading change| {record['heading_change_abs_deg_mean']:.1f} deg | biggest turn "
          f"{record['biggest_turn_deg']:.1f} deg | old yaw-rate integral mean "
          f"{record['heading_change_yaw_rate_integral_rad_mean']:+.3f} rad")
    print(f"  sideways drift: mean {record['sideways_drift_m_mean']:+.2f} m, mean |drift| "
          f"{record['sideways_drift_abs_m_mean']:.2f} m | mean |yaw rate| {record['mean_abs_yaw_rate_rad_s']:.3f} rad/s")
    if "slow_drift_rms_rad_s" in record:
        print(f"  slow drift RMS {record['slow_drift_rms_rad_s']:.4f} rad/s | wobble RMS "
              f"{record['wobble_rms_rad_s']:.4f} rad/s | wobble per gait cycle "
              f"{record['wobble_p2p_per_cycle_heading_deg']:.2f} deg | wobble FFT top 3 {record['wobble_fft_top3_hz']} Hz")
    print(f"  correlation of command with heading change: {record['corr_command_heading_change']}")

    suffix = f"_{args.tag}" if args.tag else ""
    out = ROOT / "results" / run_id / "eval" / f"{run_id}_{steps_tag}_heading{suffix}.json"
    if out.exists():
        print(f"WARNING: overwriting existing results file {out.relative_to(ROOT)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved heading statistics to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
