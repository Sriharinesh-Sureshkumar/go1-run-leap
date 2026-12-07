"""Does a leap network still run like Run R when no leap happens (leap clock = 0)?

Usage (from the repository root, venv active):
    python scripts/check_running_drift.py leap_clone_L2 leap_rl_L4_20261206-220815 leap_rl_L5_20261206-223120

For Run R and each named model (models/<name>_final.zip), runs 20 episodes of 20 s (seeds 0-19, the same
forward commands as the Run R evaluation, no leap, deterministic actions) and reports the mean forward speed,
the mean speed error against the command, falls and the heading change over 20 s.
Run R's row must reproduce the baseline (+1.359 m/s, 0 falls, 1.7 degrees; running/README.md).
Results go to results/running_drift.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "leap"))

from envs.quadruped_env import wrap_angle  # noqa: E402
from eval_leap_policy import load_learner  # noqa: E402
from record_leap_demos import load_run_r  # noqa: E402


def run(env, act, seeds):
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        heading0, fwd = env.base_heading(), []
        while True:
            obs, _, terminated, truncated, info = env.step(act(obs))
            fwd.append(info["forward_vel"])
            if terminated or truncated:
                break
        rows.append({"seed": seed, "command": float(env.command[0]), "speed": float(np.mean(fwd)), "fell": bool(terminated),
                     "heading_change_deg": float(np.degrees(abs(wrap_angle(env.base_heading() - heading0))))})
    return rows


def summarize(rows):
    return {"speed_mean": round(float(np.mean([r["speed"] for r in rows])), 3),
            "speed_error_mean": round(float(np.mean([abs(r["speed"] - r["command"]) for r in rows])), 3),
            "falls": sum(r["fell"] for r in rows), "episodes": len(rows),
            "heading_change_deg_mean": round(float(np.mean([r["heading_change_deg"] for r in rows])), 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    env, run_r = load_run_r()
    seeds = range(20)
    out = {"Run R": summarize(run(env, run_r, seeds))}
    for name in args.names:
        learner = load_learner(name)
        out[name] = summarize(run(env, lambda obs: learner(obs, 0.0), seeds))
    with open(ROOT / "results" / "running_drift.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'model (clock = 0, no leap)':40s}{'speed':>8s}{'|error|':>9s}{'falls':>7s}{'heading':>9s}")
    for name, s in out.items():
        print(f"{name:40s}{s['speed_mean']:8.3f}{s['speed_error_mean']:9.3f}{s['falls']:5d}/{s['episodes']}{s['heading_change_deg_mean']:8.2f}")


if __name__ == "__main__":
    main()
