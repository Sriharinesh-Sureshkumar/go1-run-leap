"""Record expert data from the scripted leap (Step A of the learned-leap plan).

Usage (from the repository root, venv active):
    python scripts/record_leap_demos.py --mode baseline          # re-run the stored baseline (seeds 0-19), compare
    python scripts/record_leap_demos.py --mode record            # record the dataset

What it records
- Run R runs. At a trigger step the scripted crouch-push-hold pattern takes over for 66 control steps
  (8 + 8 + 50), then Run R takes over again. The pattern comes from leap/scripted_leap.py (imported, not copied).
- In `record` mode the trigger step is random: a time between --t-min and --t-max seconds, then a random step
  whose gait phase lies in the valid windows (0.09-0.20 or 0.51-0.69, leap/README.md). Speeds differ per seed.
- Small Gaussian noise (std = sigma, in action units; 1 unit = 0.25 rad) is added to the action that is
  APPLIED to the robot. The label that is SAVED is the clean expert action: Run R's own action while running,
  the script's pose during the leap. So a learner sees slightly off states and learns to correct them.
- Saved per control step, from --before steps before the trigger to --after steps after the script ends:
  obs (the 50 raw values Run R sees), label (clean expert action), applied (action actually applied),
  stage (0 run, 1 crouch, 2 push, 3 hold), rel_step (control step minus trigger step; the "leap clock" can be
  derived from it: (rel_step + 1) / 66 for 0 <= rel_step < 66, else 0), step, phase (gait phase of the observation),
  episode (index into the episode table).
- Per episode: seed, command, sigma, trigger step/phase, flight, leap length, rise, uprightness, fell, success.

Seeds: record mode uses seeds from --seed0 (default 1000) on, so the data never overlaps the evaluation
seeds 0-19 (and 40-59) used in the baseline.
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

from envs.quadruped_env import QuadrupedEnv, evaluation_config  # noqa: E402
from evaluate import parse_checkpoint  # noqa: E402
from scripted_leap import DEFAULT_CHECKPOINT, TimedLeap, leap_numbers, phase_of, start_step  # noqa: E402

# The baseline pattern (leap/scripted_leap.py defaults)
CROUCH, PUSH, HOLD = (1.0, -1.0), (-0.5, 1.0), (0.0, -0.5)
CROUCH_STEPS, PUSH_STEPS, HOLD_STEPS = 8, 8, 50
SCRIPT_STEPS = CROUCH_STEPS + PUSH_STEPS + HOLD_STEPS
VALID_WINDOWS = [(0.09, 0.20), (0.51, 0.69)]
STAGE_ID = {"policy": 0, "crouch": 1, "push": 2, "hold": 3}
BASELINE_JSON = ROOT / "leap/eval/ppo_flat_terrain_20261204-201155_final_scripted_leap_n20.json"


def load_run_r():
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    zip_path, stats_path, run_id, _ = parse_checkpoint(ROOT / DEFAULT_CHECKPOINT)
    with open(ROOT / "results" / run_id / "config.yaml") as f:
        env_cfg = evaluation_config(yaml.safe_load(f)["env"])
    env = QuadrupedEnv.from_config(env_cfg)
    norm = VecNormalize.load(str(stats_path), DummyVecEnv([lambda: QuadrupedEnv.from_config(env_cfg)]))
    norm.training = False
    model = PPO.load(str(zip_path), device="cpu")

    def policy(obs):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        return action

    return env, policy


def in_valid_window(phase):
    return any(lo - 1e-9 <= phase <= hi + 1e-9 for lo, hi in VALID_WINDOWS)


def random_trigger(env, rng, t_min, t_max):
    """A random control step at or after a random time in [t_min, t_max] whose gait phase is in a valid window."""
    first = round(rng.uniform(t_min, t_max) / env.dt)
    span = 2 * round(env.gait_period / env.dt) + 2
    cands = [s for s in range(first, first + span) if in_valid_window(phase_of(s, env.dt, env.gait_period))]
    return int(rng.choice(cands))


def run_episode(env, policy, seed, start, sigma, rng, before, after, ctrl=None):
    """One episode. Returns (per-step samples within the kept window, rec for leap_numbers, ctrl).

    `ctrl` (optional) replaces the scripted controller, e.g. a learned one; it needs .start, .ends,
    .stage(step) and .action(obs, step), like TimedLeap.
    """
    if ctrl is None:
        ctrl = TimedLeap(policy, start, CROUCH_STEPS, PUSH_STEPS, HOLD_STEPS, CROUCH, PUSH, HOLD)
    stop = int(ctrl.ends[2]) + after
    obs, _ = env.reset(seed=seed)
    rec = {k: [] for k in ("stage", "airborne", "z", "xy", "heading", "fwd", "trot", "up")}
    keep = {k: [] for k in ("obs", "label", "applied", "stage", "rel_step", "step", "phase")}
    step = 0
    while True:
        clean = np.asarray(ctrl.action(obs, step), dtype=np.float64)
        stage = ctrl.stage(step)
        applied = np.clip(clean + rng.normal(0.0, sigma, clean.shape), -1.0, 1.0) if sigma > 0 else clean
        if step >= start - before:
            keep["obs"].append(obs.copy()); keep["label"].append(clean); keep["applied"].append(applied)
            keep["stage"].append(STAGE_ID[stage]); keep["rel_step"].append(step - start); keep["step"].append(step)
            keep["phase"].append(phase_of(step, env.dt, env.gait_period))
        rec["stage"].append(stage)
        obs, _, terminated, truncated, info = env.step(applied)
        rec["airborne"].append(not env._touching_floor())
        rec["z"].append(env.data.qpos[2]); rec["xy"].append(env.data.qpos[0:2].copy())
        rec["heading"].append(env.base_heading()); rec["fwd"].append(info["forward_vel"])
        rec["trot"].append(env._trot_timing_term(info["foot_contacts"], env.gait_phase()))
        rec["up"].append(env._body_rotation()[2, 2])
        step += 1
        if terminated or truncated or step >= stop:
            break
    rec = {k: np.array(v) for k, v in rec.items()}
    rec.update(command_vx=float(env.command[0]), fell=bool(terminated), steps=step)
    return keep, rec, ctrl


def baseline_mode(env, policy):
    """Re-run the stored baseline (default windows, leap at >= 5.0 s, seeds 0-19, no noise) and compare per episode."""
    args = argparse.Namespace(leap_time=5.0, phase_width=0.06, phase_centers=[0.143, 0.6])
    start = start_step(args, env.dt, env.gait_period)
    with open(BASELINE_JSON) as f:
        base = json.load(f)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        _, rec, ctrl = run_episode(env, policy, i, start, 0.0, rng, 0, 100)
        rows.append(leap_numbers(rec, ctrl, env.dt))
    keys = ["flight_s", "leap_length_m", "peak_rise_m", "lowest_uprightness", "fell"]
    mism = [(i, k, r[k], b[k]) for i, (r, b) in enumerate(zip(rows, base["per_episode"])) for k in keys if r[k] != b[k]]
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    ok = [r for r in rows if r["flight_s"] >= 0.2 - 1e-9 and not r["fell"]]
    print(f"baseline re-run: success {len(ok)}/20 | flight mean {mean('flight_s')} s (stored {base['flight_s_mean']}) | "
          f"rise mean {mean('peak_rise_m')} m (stored {base['peak_rise_m_mean']}) | "
          f"length mean {mean('leap_length_m')} m (stored {base['leap_length_m_mean']})")
    print(f"per-episode fields compared with {BASELINE_JSON.relative_to(ROOT)}: "
          f"{'ALL IDENTICAL' if not mism else f'{len(mism)} DIFFER, first: {mism[:3]}'}")
    return not mism


def record_mode(env, policy, args):
    rng_master = np.random.default_rng(args.seed0)
    sigmas = args.sigmas
    arrays = {k: [] for k in ("obs", "label", "applied", "stage", "rel_step", "step", "phase", "episode")}
    table = []
    for ep in range(args.episodes):
        seed = args.seed0 + ep
        sigma = sigmas[ep % len(sigmas)]
        rng = np.random.default_rng([args.seed0, ep])
        start = random_trigger(env, rng, args.t_min, args.t_max)
        keep, rec, ctrl = run_episode(env, policy, seed, start, sigma, rng, args.before, args.after)
        nums = leap_numbers(rec, ctrl, env.dt)
        n = len(keep["step"])
        for k in keep:
            arrays[k].append(np.array(keep[k]))
        arrays["episode"].append(np.full(n, ep))
        table.append({"episode": ep, "seed": seed, "sigma": sigma, "trigger_step": start,
                      "trigger_phase": round(phase_of(start, env.dt, env.gait_period), 3), "samples": n,
                      "success": bool(nums["flight_s"] >= 0.2 - 1e-9 and not nums["fell"]), **nums})
        if (ep + 1) % 50 == 0:
            print(f"  recorded {ep + 1}/{args.episodes} episodes", flush=True)
    dtype = {"obs": np.float32, "label": np.float32, "applied": np.float32, "stage": np.int8,
             "rel_step": np.int16, "step": np.int16, "phase": np.float32, "episode": np.int32}
    data = {k: np.concatenate(v).astype(dtype[k]) for k, v in arrays.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    with open(out.with_suffix(".episodes.json"), "w") as f:
        json.dump(table, f, indent=1)
    print(f"saved {len(data['obs'])} samples from {args.episodes} episodes to {out} "
          f"({out.stat().st_size / 1e6:.1f} MB) and {out.with_suffix('.episodes.json').name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "record"], required=True)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.05, 0.10],
                        help="action-noise std (action units), cycled over episodes")
    parser.add_argument("--seed0", type=int, default=1000)
    parser.add_argument("--t-min", type=float, default=4.0, help="earliest trigger time (s)")
    parser.add_argument("--t-max", type=float, default=10.0, help="latest time (s) from which a trigger is picked")
    parser.add_argument("--before", type=int, default=100, help="control steps kept before the trigger")
    parser.add_argument("--after", type=int, default=100, help="control steps kept after the script ends")
    parser.add_argument("--out", default="data/leap_demos/demos_v1.npz")
    args = parser.parse_args()
    env, policy = load_run_r()
    if args.mode == "baseline":
        sys.exit(0 if baseline_mode(env, policy) else 1)
    record_mode(env, policy, args)


if __name__ == "__main__":
    main()
