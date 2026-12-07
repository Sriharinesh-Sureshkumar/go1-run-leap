"""Measure how big the leap reward terms are (no training), to choose their weights (Step C.0).

Usage (from the repository root, venv active):
    python scripts/measure_leap_rewards.py --name leap_clone_L2

Rolls a policy in the RL env (configs/leap_rl_config.yaml, leap weights set to 1.0 so logged values are raw) for 20
episodes (seeds 3000-3019, never used in recording or evaluation) and sums the reward terms over the leap window
(the 66 leap steps), the recovery time (1 s after), and the rest, for two controllers:
  leap     the clone with the env's leap clock (it leaps)
  control  the same clone with the clock forced to 0 (it just keeps running; the leap window still happens)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "leap"))

from envs.quadruped_env import QuadrupedEnv  # noqa: E402
from eval_leap_policy import load_learner  # noqa: E402

LEAP_TERMS = ["leap_flight", "leap_height", "leap_landing"]
RUN_TERMS = ["tracking_lin_vel", "tracking_ang_vel", "lin_vel_z", "ang_vel_xy", "orientation", "torques",
             "action_rate", "trot_timing", "foot_clearance"]


def rollout(env, learner, seed, use_clock):
    obs, _ = env.reset(seed=seed)
    sums = {ph: {} for ph in ("before", "window", "recovery", "after")}
    steps = {ph: 0 for ph in sums}
    total, airborne_window, fell = 0.0, 0, False
    while True:
        obs, reward, term, trunc, info = env.step(learner(obs[:50], obs[50] if use_clock else 0.0))
        ph = info["leap_phase"]
        steps[ph] += 1
        total += reward
        for k, v in info["reward_terms"].items():
            sums[ph][k] = sums[ph].get(k, 0.0) + v
        fell = fell or term
        if term or trunc:
            break
    return {"sums": sums, "steps": steps, "total": total, "fell": fell, "flight_steps": env.leap_flight_steps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="leap_clone_L2")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    with open(ROOT / "configs/leap_rl_config.yaml") as f:
        env_cfg = yaml.safe_load(f)["env"]
    env_cfg["reward_scales"].update({t: 1.0 for t in LEAP_TERMS})  # raw values
    env = QuadrupedEnv.from_config(env_cfg)
    learner = load_learner(args.name)
    out = {}
    for label, use_clock in (("leap", True), ("control", False)):
        eps = [rollout(env, learner, 3000 + i, use_clock) for i in range(args.episodes)]
        mean = lambda f: float(np.mean([f(e) for e in eps]))
        win = lambda t: mean(lambda e: e["sums"]["window"].get(t, 0.0))
        out[label] = {
            "falls": sum(e["fell"] for e in eps),
            "window_steps": mean(lambda e: e["steps"]["window"]),
            "leap_flight_sum": win("leap_flight"), "leap_height_sum": win("leap_height"),
            "leap_landing_sum": mean(lambda e: sum(p.get("leap_landing", 0.0) for p in e["sums"].values())),
            "window_reward_without_leap_terms": mean(lambda e: sum(v for k, v in e["sums"]["window"].items() if k not in LEAP_TERMS)),
            "window_tracking_lin_vel": win("tracking_lin_vel"),
            "episode_reward_total": mean(lambda e: e["total"]),
            "episode_steps": mean(lambda e: sum(e["steps"].values())),
            "per_episode_flight_steps": [e["flight_steps"] for e in eps],
            "per_episode_height_sum": [round(e["sums"]["window"].get("leap_height", 0.0), 3) for e in eps],
        }
    with open(ROOT / "results" / args.name / "reward_sizes.json", "w") as f:
        json.dump({"name": args.name, "seeds": [3000, 3000 + args.episodes - 1], "weights": "leap terms 1.0 (raw)", **out}, f, indent=1)
    print(f"{'(means over ' + str(args.episodes) + ' episodes, seeds 3000+)':50s}{'leap':>10s}{'control':>10s}")
    for k, lab in [("falls", "falls"), ("window_steps", "steps in the leap window"),
                   ("leap_flight_sum", "leap_flight  (airborne steps in window)"), ("leap_height_sum", "leap_height  (sum of m above 0.30)"),
                   ("leap_landing_sum", "leap_landing (paid once)"),
                   ("window_tracking_lin_vel", "tracking_lin_vel sum in window"),
                   ("window_reward_without_leap_terms", "all other terms, sum in window"),
                   ("episode_reward_total", "episode reward (leap weights = 1)"), ("episode_steps", "episode steps")]:
        print(f"{lab:50s}{out['leap'][k]:10.3f}{out['control'][k]:10.3f}")
    print("airborne steps in window, per episode: leap", out["leap"]["per_episode_flight_steps"])
    print("                                      control", out["control"]["per_episode_flight_steps"])


if __name__ == "__main__":
    main()
