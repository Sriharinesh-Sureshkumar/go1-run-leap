"""Measure the gait (foot pattern) of a trained policy. Read-only: changes no model.

Usage (from the repository root):
    python scripts/gait_stats.py --checkpoint models/<run_id>_final.zip [--episodes 20] [--tag name]

The checkpoint is loaded as in src/evaluate.py: with its VecNormalize statistics, the
run's own results/<run_id>/config.yaml, deterministic actions, episode i seeded with
seed + i. Results are printed and written to
results/<run_id>/eval/<run_id>_<steps>_gait.json (or ..._gait_<tag>.json with --tag).

The stepping reward terms (and the base_height and feet_stance_time terms) are reported
with the planned starting weights below, even if the run itself used weight 0. Also
reported: the mean trunk height and the mean roll angle (left/right tilt), the share of time
with all four feet in the air (flight), and the mean peak foot height per swing for each foot
(above the foot's resting height in the standing pose). The reward does not change what the robot does, so
the episodes are the same either way.

Heading change = world heading at the end minus world heading at reset (+ = turned left), with
the heading taken from the trunk's orientation quaternion and unwrapped so it can pass +-180 deg.
Older gait files (before this change) stored the sum of the body-frame yaw rate times dt under
"heading_change_rad". With the trunk slightly tilted that is not exactly the world heading, so it
is still reported, as "heading_change_yaw_rate_integral_rad", to compare with old reports.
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

from envs.quadruped_env import DIAGONAL_PAIRS, FOOT_NAMES, QuadrupedEnv, evaluation_config  # noqa: E402
from evaluate import parse_checkpoint  # noqa: E402

# Planned starting weights of the stepping terms (also noted in configs/train_config.yaml).
PLANNED_WEIGHTS = {
    "feet_air_time": 1.0,
    "diagonal_mismatch": -0.2,
    "feet_support": -0.5,
    "feet_slip": -0.04,
    "default_pose": -0.05,
    "base_height": -3.0,
    "feet_stance_time": -0.1,
    "trot_timing": 1.0,
    "foot_clearance": 0.5,
    "heading_hold": 0.5,
}


def run_episode(env, policy, seed):
    """Run one episode; return per-step foot contacts, reward terms and turning/position data."""
    obs, _ = env.reset(seed=seed)
    contacts = [env.foot_contact.copy()]  # state at reset, so the first lift-off is counted
    foot_heights = [env.foot_heights().copy()]
    terms, yaw_rates, heights, rolls = [], [], [], []
    headings = [env.base_heading()]  # world heading at reset, then one per step
    start_xy = env.data.qpos[0:2].copy()
    path_length, last_xy = 0.0, start_xy.copy()
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        contacts.append(info["foot_contacts"])
        foot_heights.append(env.foot_heights().copy())
        terms.append(info["reward_terms"])
        yaw_rates.append(env.base_velocity()[1][2])
        headings.append(env.base_heading())
        heights.append(env.data.qpos[2])  # trunk height above the floor (m)
        w, x, y, z = env.data.qpos[3:7]   # trunk orientation quaternion
        rolls.append(np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))))  # > 0: left side up
        xy = env.data.qpos[0:2].copy()
        path_length += np.linalg.norm(xy - last_xy)
        last_xy = xy
        if terminated or truncated:
            return {
                "contacts": np.array(contacts),  # (steps + 1, 4): reset state, then one row per step
                "foot_heights": np.array(foot_heights),  # (steps + 1, 4), m above resting height
                "terms": terms,
                "fell": bool(terminated),
                "heading_change_rad": float(np.unwrap(headings)[-1] - headings[0]),  # world heading, end - start
                "heading_change_yaw_rate_integral_rad": float(np.sum(yaw_rates) * env.dt),  # old metric
                "distance_travelled_m": float(path_length),
                "start_to_end_m": float(np.linalg.norm(last_xy - start_xy)),
                "command_vx": float(env.command[0]),
                "heights": heights,
                "rolls": rolls,
            }


def foot_stats(episodes, dt):
    """Per-foot ground time, lifts per second and air time per landing, over all episodes."""
    steps = sum(len(ep["contacts"]) - 1 for ep in episodes)
    stats = {}
    for k, name in enumerate(FOOT_NAMES):
        on_ground, lifts, air_times, peaks = 0, 0, [], []
        for ep in episodes:
            c = ep["contacts"][:, k]
            h = ep["foot_heights"][:, k]
            on_ground += int(c[1:].sum())
            lifts += int(np.sum(c[:-1] & ~c[1:]))  # on the ground, then in the air
            air, peak = 0.0, 0.0
            for before, now, height in zip(c[:-1], c[1:], h[1:]):
                if not now:
                    air += dt
                    peak = max(peak, float(height))
                elif not before:  # landed this step
                    air_times.append(air)
                    peaks.append(peak)
                    air, peak = 0.0, 0.0
        stats[name] = {
            "on_ground_pct": round(100 * on_ground / steps, 2),
            "lifts_per_s": round(lifts / (steps * dt), 3),
            "mean_air_time_per_landing_s": round(float(np.mean(air_times)), 4) if air_times else None,
            "landings": len(air_times),
            "mean_peak_height_per_swing_m": round(float(np.mean(peaks)), 4) if peaks else None,
        }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="models/<run_id>_<steps>_steps.zip or <run_id>_final.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="added to the output name: ..._gait_<tag>.json")
    args = parser.parse_args()
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may only contain letters, digits, '_' and '-'")

    zip_path, stats_path, run_id, steps_tag = parse_checkpoint(args.checkpoint)
    config_path = ROOT / "results" / run_id / "config.yaml"
    with open(config_path) as f:
        env_cfg = evaluation_config(yaml.safe_load(f)["env"])  # no random target-heading offsets
    # Report the stepping terms with the planned weights (does not change the episodes).
    env_cfg["reward_scales"] = {**env_cfg.get("reward_scales", {}), **PLANNED_WEIGHTS}

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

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

    all_contacts = np.concatenate([ep["contacts"][1:] for ep in episodes])  # one row per step
    feet_down = all_contacts.sum(axis=1)
    pairs_agree = np.all([all_contacts[:, a] == all_contacts[:, b] for a, b in DIAGONAL_PAIRS], axis=0)
    all_terms = [t for ep in episodes for t in ep["terms"]]
    record = {
        "checkpoint": str(zip_path.resolve().relative_to(ROOT)),
        "config": str(config_path.relative_to(ROOT)),
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "episodes": len(episodes),
        "steps": int(len(all_contacts)),
        "fall_rate": float(np.mean([ep["fell"] for ep in episodes])),
        "feet": foot_stats(episodes, env.dt),
        "feet_down_pct": {str(n): round(100 * float(np.mean(feet_down == n)), 2) for n in (4, 3, 2, 1, 0)},
        "flight_all_feet_up_pct": round(100 * float(np.mean(feet_down == 0)), 2),
        "both_diagonal_pairs_agree_pct": round(100 * float(np.mean(pairs_agree)), 2),
        "planned_weights": PLANNED_WEIGHTS,
        "mean_weighted_term_per_step": {k: round(float(np.mean([t[k] for t in all_terms])), 4) for k in all_terms[0]},
        "heading_change_rad_mean": round(float(np.mean([ep["heading_change_rad"] for ep in episodes])), 3),
        "heading_change_abs_rad_mean": round(float(np.mean([abs(ep["heading_change_rad"]) for ep in episodes])), 3),
        "heading_change_yaw_rate_integral_rad_mean": round(
            float(np.mean([ep["heading_change_yaw_rate_integral_rad"] for ep in episodes])), 3),
        "start_to_end_m_mean": round(float(np.mean([ep["start_to_end_m"] for ep in episodes])), 3),
        "distance_travelled_m_mean": round(float(np.mean([ep["distance_travelled_m"] for ep in episodes])), 3),
        "trunk_height_m_mean": round(float(np.mean([h for ep in episodes for h in ep["heights"]])), 4),
        "roll_deg_mean": round(float(np.mean([r for ep in episodes for r in ep["rolls"]])), 2),  # < 0: left side down
        "per_episode": [
            {"seed": args.seed + i, "command_vx": round(ep["command_vx"], 3), "fell": ep["fell"],
             "steps": len(ep["contacts"]) - 1, "heading_change_rad": round(ep["heading_change_rad"], 2),
             "heading_change_yaw_rate_integral_rad": round(ep["heading_change_yaw_rate_integral_rad"], 2),
             "distance_travelled_m": round(ep["distance_travelled_m"], 2),
             "start_to_end_m": round(ep["start_to_end_m"], 2)}
            for i, ep in enumerate(episodes)
        ],
    }

    print(f"{run_id} {steps_tag}: {record['episodes']} episodes, {record['steps']} steps, "
          f"fall rate {record['fall_rate'] * 100:.0f} %")
    for name, s in record["feet"].items():
        air, peak = s["mean_air_time_per_landing_s"], s["mean_peak_height_per_swing_m"]
        print(f"  {name}: on the ground {s['on_ground_pct']:5.1f} % | lifts {s['lifts_per_s']:.2f}/s | "
              f"air time per landing {air if air is None else f'{air:.3f}'} s | "
              f"peak height per swing {peak if peak is None else f'{peak:.3f}'} m")
    print("  feet down (% of time): " + ", ".join(f"{n}: {p:.1f}" for n, p in record["feet_down_pct"].items()))
    print(f"  flight (all four feet in the air): {record['flight_all_feet_up_pct']:.1f} % of the time")
    print(f"  both diagonal pairs agree: {record['both_diagonal_pairs_agree_pct']:.1f} % of the time")
    print("  mean weighted term per step: " + ", ".join(
        f"{k} {v:+.3f}" for k, v in record["mean_weighted_term_per_step"].items()))
    print(f"  heading change (world heading) {record['heading_change_rad_mean']:+.2f} rad, "
          f"mean |heading change| {record['heading_change_abs_rad_mean']:.2f} rad "
          f"({np.degrees(record['heading_change_abs_rad_mean']):.1f} deg) | old yaw-rate integral "
          f"{record['heading_change_yaw_rate_integral_rad_mean']:+.2f} rad")
    print(f"  start-to-end {record['start_to_end_m_mean']:.2f} m"
          f" | distance travelled {record['distance_travelled_m_mean']:.2f} m (means per episode)")
    print(f"  trunk height {record['trunk_height_m_mean']:.3f} m (standing pose 0.27 m) | "
          f"roll {record['roll_deg_mean']:+.2f} deg (negative = left side down)")

    suffix = f"_{args.tag}" if args.tag else ""
    out = ROOT / "results" / run_id / "eval" / f"{run_id}_{steps_tag}_gait{suffix}.json"
    if out.exists():
        print(f"WARNING: overwriting existing results file {out.relative_to(ROOT)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved gait statistics to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
