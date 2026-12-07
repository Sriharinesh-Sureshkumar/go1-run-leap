"""Checks of the leap-clock options of QuadrupedEnv (leap_clock, leap_phase_windows).

Usage (from the repository root, venv active):
    python scripts/check_leap_env.py

  (1) the leap-clock env has 51 observation values and its first 50 equal the plain env's, step by step
  (2) the clock input is 0 outside the 66-step leap and (k+1)/66 inside it, as in the recorded demos
  (3) every random trigger lands in a valid gait-phase window; no random draw changes the forward commands
  (4) L2 driven by the env's own clock reproduces its stored E2 leaps (results/leap_clone_L2/eval/E2.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "leap"))

from envs.quadruped_env import QuadrupedEnv, evaluation_config  # noqa: E402
from eval_leap_policy import load_learner  # noqa: E402
from train_leap_clone import leap_clock  # noqa: E402

results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main():
    with open(ROOT / "configs/leap_rl_config.yaml") as f:
        leap_cfg = yaml.safe_load(f)["env"]
    plain_cfg = {k: v for k, v in leap_cfg.items() if not k.startswith("leap_")}
    plain_cfg["max_episode_steps"] = leap_cfg["max_episode_steps"]
    plain_cfg["reward_scales"] = {k: v for k, v in leap_cfg["reward_scales"].items() if not k.startswith("leap_")}

    # (1) first 50 values equal the plain env's
    a, b = QuadrupedEnv.from_config(leap_cfg), QuadrupedEnv.from_config(plain_cfg)
    rng, worst = np.random.default_rng(0), 0.0
    for seed in range(3):
        oa, _ = a.reset(seed=seed); ob, _ = b.reset(seed=seed)
        for _ in range(60):
            act = rng.uniform(-1, 1, 12)
            oa, _, ta, _, _ = a.step(act); ob, _, tb, _, _ = b.step(act)
            worst = max(worst, float(np.abs(oa[:50] - ob).max()))
            if ta or tb:
                break
    report("(1) 51 values, first 50 equal the plain env", a.observation_space.shape == (51,) and worst == 0.0,
           f"obs size {a.observation_space.shape[0]}, max difference {worst}")

    # (2) + (3) clock values and trigger phases
    bad_clock, starts, phases, cmd_same = 0, [], [], True
    for seed in range(40):
        oa, _ = a.reset(seed=seed); b.reset(seed=seed)
        cmd_same &= bool(np.array_equal(a.command, b.command))
        s = a.leap_start_step
        starts.append(s); phases.append(a._phase_at(s))
        for k in range(s + 80):
            obs, _, term, trunc, _ = a.step(np.zeros(12))
            # obs returned after step k is the observation for step k + 1
            if abs(obs[50] - float(leap_clock((k + 1) - s))) > 1e-9:
                bad_clock += 1
            if term or trunc:
                break
    in_win = all(any(lo - 1e-9 <= p <= hi + 1e-9 for lo, hi in leap_cfg["leap_phase_windows"]) for p in phases)
    report("(2) clock = 0 outside, (k+1)/66 inside the 66-step leap", bad_clock == 0, f"{bad_clock} wrong values over 40 episodes")
    report("(3) triggers in the valid windows, commands unchanged", in_win and cmd_same,
           f"40 triggers at {min(starts) * 0.02:.2f}-{max(starts) * 0.02:.2f} s, phases {min(phases):.3f}-{max(phases):.3f}, "
           f"forward commands identical to the plain env: {cmd_same}")

    # (4) L2 with the env's clock reproduces the stored E2 leaps
    # (the RL config ends episodes at 500 steps; E2 triggers go up to 10.7 s, so use the full 1000-step episodes here)
    a = QuadrupedEnv.from_config({**leap_cfg, "max_episode_steps": 1000})
    learner = load_learner("leap_clone_L2")
    E2 = json.load(open(ROOT / "results/leap_clone_L2/eval/E2.json"))["combined"]["per_episode"]
    # The stored flight is the longest airborne stretch that starts in the 66 leap steps (leap_numbers). The env's
    # leap_flight reward counts ALL airborne steps in the window (landing bounces too), so it can be larger.
    stored, longest, counted = [], [], []
    for row in E2:
        obs, _ = a.reset(seed=row["seed"])
        a.leap_start_step = row["trigger_step"]
        obs = a._get_obs()
        air = []
        for _ in range(row["trigger_step"] + 66 + 100):
            obs, _, term, trunc, info = a.step(learner(obs[:50], obs[50]))
            air.append(bool(info["airborne"]))
            if term or trunc:
                break
        s0, best, k = row["trigger_step"], 0, 0
        while k < len(air):
            if air[k] and s0 <= k < s0 + 66:
                j = k
                while j < len(air) and air[j]:
                    j += 1
                best, k = max(best, j - k), j
            else:
                k += 1
        stored.append(row["flight_s"]); longest.append(round(best * a.dt, 2)); counted.append(a.leap_flight_steps * a.dt)
    ok = longest == stored
    report("(4) L2 with the env's clock reproduces E2", ok,
           f"longest airborne stretch identical to the stored flight in {sum(l == t for l, t in zip(longest, stored))}/20 episodes "
           f"(mean {np.mean(longest):.3f} s vs stored {np.mean(stored):.3f} s); the env's leap_flight counts all airborne steps in the "
           f"window: mean {np.mean(counted):.3f} s")
    # (5) flag-only env: leap input is 1.0 on the first leap step only, and F1 reproduces its stored E2 leaps
    with open(ROOT / "configs/leap_flag_rl_config.yaml") as f:
        flag_cfg = yaml.safe_load(f)["env"]
    p_env = QuadrupedEnv.from_config({**flag_cfg, "max_episode_steps": 1000})
    bad, ones = 0, 0
    for seed in range(40):
        p_env.reset(seed=seed)
        s = p_env.leap_start_step
        for k in range(s + 80):
            obs, _, term, trunc, _ = p_env.step(np.zeros(12))
            want = 1.0 if (k + 1) == s else 0.0
            ones += int(obs[50] == 1.0)
            bad += int(abs(obs[50] - want) > 1e-9)
            if term or trunc:
                break
    F1 = json.load(open(ROOT / "results/leap_flag_F1/eval/E2.json"))["combined"]["per_episode"]
    f1 = load_learner("leap_flag_F1")
    same = 0
    for row in F1:
        obs, _ = p_env.reset(seed=row["seed"])
        p_env.leap_start_step = row["trigger_step"]
        obs = p_env._get_obs()
        air = []
        for _ in range(row["trigger_step"] + 66 + 100):
            obs, _, term, trunc, info = p_env.step(f1(obs[:50], obs[50]))
            air.append(bool(info["airborne"]))
            if term or trunc:
                break
        s0, best, k = row["trigger_step"], 0, 0
        while k < len(air):
            if air[k] and s0 <= k < s0 + 66:
                j = k
                while j < len(air) and air[j]:
                    j += 1
                best, k = max(best, j - k), j
            else:
                k += 1
        same += int(round(best * p_env.dt, 2) == row["flight_s"])
    report("(5) flag-only env: pulse values and F1 reproduces E2", bad == 0 and ones > 0 and same == len(F1),
           f"{bad} wrong pulse values over 40 episodes ({ones} ones); F1's longest airborne stretch identical to the stored flight in {same}/{len(F1)}")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
