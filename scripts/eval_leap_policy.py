"""Paired simulator evaluation of a cloned leap network against the script (Step B.3).

Usage (from the repository root, venv active):
    python scripts/eval_leap_policy.py --name leap_clone_L1

Two evaluation sets of 20 episodes, deterministic actions, no action noise:
  E1  baseline set: seeds 0-19, leap triggered at 5.1 s, gait phase 0.571 (as the stored baseline)
  E2  held-out set: seeds 2000-2019, random trigger time (4-10 s) and random phase in the valid windows
      (never used in recording, which used seeds 1000-1599)
Three controllers on the SAME seeds and the SAME trigger step of each episode:
  script    Run R + the scripted leap (the reference)
  chained   Run R outside the 66 leap steps, the cloned network only inside them
  combined  the cloned network everywhere (clock = 0 outside the leap)
The leap clock fed to the network is (steps since trigger + 1) / 66 during the 66 steps, else 0.
Numbers come from leap/scripted_leap.py's leap_numbers(). Results go to results/<name>/eval/.

Success criteria (proposed in Step B.1), per set and mode, compared with the script on the same episodes:
  1 no fall and a leap of at least 0.2 s in all 20 episodes   2 mean airborne time >= 90 % of the script's
  3 mean trunk rise >= 90 % of the script's                    4 no fall in the 100 control steps after the script ends
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "leap"))

from record_leap_demos import (CROUCH, CROUCH_STEPS, HOLD, HOLD_STEPS, PUSH, PUSH_STEPS,  # noqa: E402
                               load_run_r, random_trigger, run_episode)
from scripted_leap import TimedLeap, leap_numbers, start_step  # noqa: E402
from train_leap_clone import DummyEnv, leap_clock, leap_input  # noqa: E402


def load_learner(name, tag="final"):
    """Load models/<name>_<tag>.zip with models/<name>_vecnormalize_<tag>.pkl (tag: final or <steps>_steps)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(str(ROOT / "models" / f"{name}_{tag}.zip"), device="cpu")
    norm = VecNormalize.load(str(ROOT / "models" / f"{name}_vecnormalize_{tag}.pkl"), DummyVecEnv([lambda: DummyEnv(51)]))
    norm.training = False

    mode = "clock"
    cfg_json, cfg_yaml = ROOT / "results" / name / "config.json", None
    if cfg_json.exists():  # imitation runs (train_leap_clone.py)
        mode = json.load(open(cfg_json)).get("input_mode", "clock")
    else:  # RL runs (src/train.py) save config.yaml; leap_pulse: true there means the flag-only input
        import yaml
        cfg_yaml = ROOT / "results" / name / "config.yaml"
        if cfg_yaml.exists():
            mode = "pulse" if yaml.safe_load(open(cfg_yaml)).get("env", {}).get("leap_pulse") else "clock"

    def act(obs, clock):
        x = np.concatenate([obs, [clock]]).astype(np.float32)
        action, _ = model.predict(norm.normalize_obs(x), deterministic=True)
        return action

    act.input_mode = mode
    return act


class LearnedCtrl:
    """Same interface as TimedLeap. chained: Run R outside the clock steps; combined: the network everywhere."""

    def __init__(self, learner, run_r, start, mode):
        self._t = TimedLeap(None, start, CROUCH_STEPS, PUSH_STEPS, HOLD_STEPS, CROUCH, PUSH, HOLD)
        self.start, self.ends, self.learner, self.run_r, self.mode = start, self._t.ends, learner, run_r, mode

    def stage(self, step):
        return self._t.stage(step)

    def action(self, obs, step):
        clock = float(leap_clock(step - self.start))  # defines the leap window (66 steps), whatever the network input is
        if clock == 0.0 and self.mode == "chained":
            return self.run_r(obs)
        value = float(leap_input(step - self.start, getattr(self.learner, "input_mode", "clock"))) if clock != 0.0 else 0.0
        return self.learner(obs, value)


def summarize(rows):
    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return round(float(np.mean(v)), 3) if v else None
    ok = [r for r in rows if r["flight_s"] >= 0.2 - 1e-9 and not r["fell"]]
    return {"n": len(rows), "success": len(ok), "falls": sum(r["fell"] for r in rows),
            "falls_during": sum(r["fell_stage"] == "scripted" for r in rows),
            "falls_after": sum(r["fell_stage"] == "after" for r in rows),
            "flight_s": mean("flight_s"), "rise_m": mean("peak_rise_m"), "length_m": mean("leap_length_m"),
            "upright_min": round(min(r["lowest_uprightness"] for r in rows), 3), "upright_mean": mean("lowest_uprightness"),
            "speed_before": mean("speed_before"), "speed_after": mean("speed_after"), "trot_after": mean("trot_after")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="leap_clone_L1")
    parser.add_argument("--tag", default="final", help="final, or <steps>_steps for a saved checkpoint (e.g. 300000_steps)")
    parser.add_argument("--modes", nargs="+", default=["chained", "combined"], choices=["chained", "combined"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--label", default="", help="added to the output file names, e.g. n100 (so the 20-episode files are kept)")
    parser.add_argument("--sets", nargs="+", default=["E1", "E2"], choices=["E1", "E2", "T"], help="evaluation sets to run (T = final test set, seeds 5000+, never used for any decision)")
    args = parser.parse_args()
    env, run_r = load_run_r()
    learner = load_learner(args.name, args.tag)
    base_args = argparse.Namespace(leap_time=5.0, phase_width=0.06, phase_centers=[0.143, 0.6])
    rng0 = np.random.default_rng(0)
    out_dir = ROOT / "results" / args.name / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ok = {}
    for set_name, seed0 in [x for x in (("E1", 0), ("E2", 2000), ("T", 5000)) if x[0] in args.sets]:
        starts = []
        for i in range(args.episodes):
            if set_name == "E1":
                starts.append(start_step(base_args, env.dt, env.gait_period))
            else:
                starts.append(random_trigger(env, np.random.default_rng([seed0, i]), 4.0, 10.0))
        results = {}
        for mode in ["script"] + args.modes:
            rows = []
            for i in range(args.episodes):
                ctrl = None if mode == "script" else LearnedCtrl(learner, run_r, starts[i], mode)
                _, rec, c = run_episode(env, run_r, seed0 + i, starts[i], 0.0, rng0, 0, 100, ctrl=ctrl)
                rows.append(leap_numbers(rec, c, env.dt))
            results[mode] = {"summary": summarize(rows), "per_episode": [{"seed": seed0 + i, "trigger_step": starts[i], **r}
                                                                         for i, r in enumerate(rows)]}
        with open(out_dir / (f"{set_name}{'' if args.tag == 'final' else '_' + args.tag}{'_' + args.label if args.label else ''}.json"), "w") as f:
            json.dump({"name": args.name, "tag": args.tag, "set": set_name, "seeds": [seed0, seed0 + args.episodes - 1], **results}, f, indent=1)
        print(f"\n=== {set_name}: seeds {seed0}-{seed0 + args.episodes - 1}, {args.episodes} episodes, same seeds and triggers for all ===")
        keys = ["success", "falls", "falls_during", "falls_after", "flight_s", "rise_m", "length_m", "upright_min",
                "speed_before", "speed_after", "trot_after"]
        modes = ["script"] + args.modes
        print(f"{'':14s}" + "".join(f"{m:>11s}" for m in modes))
        for k in keys:
            print(f"{k:14s}" + "".join(f"{results[m]['summary'][k]!s:>11}" for m in modes))
        ref = results["script"]["summary"]
        for m in args.modes:
            s = results[m]["summary"]
            c1 = s["success"] == s["n"] and s["falls"] == 0
            c2 = s["flight_s"] >= 0.9 * ref["flight_s"]
            c3 = s["rise_m"] >= 0.9 * ref["rise_m"]
            c4 = s["falls_after"] == 0
            all_ok[(set_name, m)] = c1 and c2 and c3 and c4
            print(f"  {m}: (1) all leaps OK, no falls: {'PASS' if c1 else 'FAIL'} | (2) airborne {s['flight_s']} vs 90 % of "
                  f"{ref['flight_s']} = {0.9 * ref['flight_s']:.3f}: {'PASS' if c2 else 'FAIL'} | (3) rise {s['rise_m']} vs "
                  f"{0.9 * ref['rise_m']:.3f}: {'PASS' if c3 else 'FAIL'} | (4) no fall after: {'PASS' if c4 else 'FAIL'}")
    print("\nALL CRITERIA MET:", all(all_ok.values()), {f"{k[0]}/{k[1]}": v for k, v in all_ok.items()})
    env.close()


if __name__ == "__main__":
    main()
