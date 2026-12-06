"""Step D: run -> leap -> run chain evaluation, with a long window after the leap.

Usage (from the repository root, venv active):
    python scripts/eval_leap_chain.py --name leap_rl_L4_20261206-220815 --episodes 100

Seeds 2000+ (same as E2), leap trigger at a random valid gait phase 4.0-7.5 s (so 10 s fit after the leap in the
20 s episode). Controllers on the SAME seeds and trigger steps: script, chained (Run R + network only in the 66 leap
steps), combined (network everywhere, clock 0 outside the leap). After the leap ends (end of the 66 steps) the
episode runs 500 more control steps (10 s). Reported over the 2 s, 5 s and 10 s after the leap:
falls, steps until the fall, lowest trunk height and uprightness, speed, speed error vs the command, heading
change from the end of the leap to the end of the window, trot timing score (Run R-like gait, higher = better).
Minimum goal (run, leap, land, stay standing) = leap >= 0.2 s airborne and no fall in the 10 s after.
Results go to results/<name>/eval/chain_<tag>.json.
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
from eval_leap_policy import LearnedCtrl, load_learner  # noqa: E402
from record_leap_demos import load_run_r, random_trigger, run_episode  # noqa: E402
from scripted_leap import leap_numbers  # noqa: E402

AFTER = 500
WINDOWS = {"2s": 100, "5s": 250, "10s": 500}


def chain_numbers(rec, ctrl, dt):
    base = leap_numbers(rec, ctrl, dt)
    end, n = int(ctrl.ends[2]), rec["steps"]
    out = {"seed_command": base["command_vx"], "leap_ok": base["flight_s"] >= 0.2 - 1e-9, "flight_s": base["flight_s"],
           "peak_rise_m": base["peak_rise_m"], "fell": base["fell"],
           "fell_after_leap_s": round((n - end) * dt, 2) if base["fell"] and n > end else None}
    for tag, w in WINDOWS.items():
        sl = slice(end, min(end + w, n))
        full = n >= end + w
        out[tag] = {
            "reached": bool(full),
            "stood": bool(full and not base["fell"]) if full else False,
            "z_min": round(float(rec["z"][sl].min()), 3) if sl.stop > sl.start else None,
            "up_min": round(float(rec["up"][sl].min()), 3) if sl.stop > sl.start else None,
            "speed": round(float(rec["fwd"][sl].mean()), 3) if full else None,
            "heading_change_deg": round(float(np.degrees(abs(wrap_angle(rec["heading"][sl.stop - 1] - rec["heading"][end - 1])))), 2) if full else None,
            "trot": round(float(rec["trot"][sl].mean()), 3) if full else None}
        out[tag]["speed_error"] = round(abs(out[tag]["speed"] - rec["command_vx"]), 3) if full else None
    return out


def summarize(rows):
    def mean(tag, k):
        v = [r[tag][k] for r in rows if r[tag][k] is not None]
        return round(float(np.mean(v)), 3) if v else None
    s = {"n": len(rows), "leaps_ok": sum(r["leap_ok"] for r in rows), "falls": sum(r["fell"] for r in rows),
         "minimum_goal": sum(r["leap_ok"] and r["10s"]["stood"] for r in rows)}
    for tag in WINDOWS:
        s[tag] = {"stood": sum(r[tag]["stood"] for r in rows), "reached": sum(r[tag]["reached"] for r in rows),
                  **{k: mean(tag, k) for k in ("z_min", "up_min", "speed", "speed_error", "heading_change_deg", "trot")}}
        s[tag]["up_min_worst"] = round(min(r[tag]["up_min"] for r in rows if r[tag]["up_min"] is not None), 3)
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="leap_rl_L4_20261206-220815")
    parser.add_argument("--tag", default="final")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--modes", nargs="+", default=["chained", "combined"], choices=["chained", "combined"])
    args = parser.parse_args()
    env, run_r = load_run_r()
    learner = load_learner(args.name, args.tag)
    rng0 = np.random.default_rng(0)
    starts = [random_trigger(env, np.random.default_rng([2000, i]), 4.0, 7.5) for i in range(args.episodes)]
    results = {}
    for mode in ["script"] + args.modes:
        rows = []
        for i in range(args.episodes):
            ctrl = None if mode == "script" else LearnedCtrl(learner, run_r, starts[i], mode)
            _, rec, c = run_episode(env, run_r, 2000 + i, starts[i], 0.0, rng0, 0, AFTER, ctrl=ctrl)
            rows.append({"seed": 2000 + i, "trigger_step": starts[i], **chain_numbers(rec, c, env.dt)})
            print(f"\r{mode} {i + 1}/{args.episodes}", end="", flush=True)
        print()
        results[mode] = {"summary": summarize(rows), "per_episode": rows}
    path = ROOT / "results" / args.name / "eval" / f"chain_{args.tag}.json"
    with open(path, "w") as f:
        json.dump({"name": args.name, "tag": args.tag, "seeds": [2000, 2000 + args.episodes - 1], "after_steps": AFTER, **results}, f, indent=1)
    modes = ["script"] + args.modes
    print(f"\n{'':32s}" + "".join(f"{m:>11s}" for m in modes))
    print(f"{'leaps OK (>=0.2 s, no fall)':32s}" + "".join(f"{results[m]['summary']['leaps_ok']:>11}" for m in modes))
    print(f"{'falls (whole episode)':32s}" + "".join(f"{results[m]['summary']['falls']:>11}" for m in modes))
    print(f"{'MINIMUM GOAL (leap + 10 s up)':32s}" + "".join(f"{results[m]['summary']['minimum_goal']:>11}" for m in modes))
    for tag in WINDOWS:
        for k in ("stood", "z_min", "up_min", "up_min_worst", "speed", "speed_error", "heading_change_deg", "trot"):
            print(f"{k + ' (' + tag + ' after)':32s}" + "".join(f"{results[m]['summary'][tag][k]!s:>11}" for m in modes))
    env.close()


if __name__ == "__main__":
    main()
