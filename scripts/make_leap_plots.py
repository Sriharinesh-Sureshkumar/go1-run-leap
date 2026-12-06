"""Step E: plots for docs/LEAP_LEARNING.md. Every number is read from a results file (nothing typed in by hand).

Usage (from the repository root, venv active):
    python scripts/make_leap_plots.py
Writes four PNGs to media/images/:
  leap_trunk_height_trace.png   trunk height of one leap, script vs learned (results/<L4>/media_traces.json)
  leap_models_vs_script.png     L2 / L4 / L5 minus the script on 100 paired episodes (eval/E2_n100*.json)
  leap_running_drift.png        running with no leap: Run R vs L2 / L4 / L5 (results/running_drift.json)
  leap_chain_10s.png            run -> leap -> run, 10 s after the leap (results/<L4>/eval/chain_final.json)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "media" / "images"
L2, L4, L5 = "leap_clone_L2", "leap_rl_L4_20261206-220815", "leap_rl_L5_20261206-223120"
COL = {"script": "#6b7280", "L2": "#2a9d8f", "L4": "#1d4ed8", "L5": "#d97706", "Run R": "#6b7280"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(p):
    with open(ROOT / p) as f:
        return json.load(f)


def paired(a, b, key):
    d = np.array([x[key] - y[key] for x, y in zip(a, b)], dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), 1.96 * se


def trace():
    t = load(f"results/{L4}/media_traces.json")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    time = (np.arange(len(t["scripted"]["z"])) + t["first_step"] - t["trigger_step"]) * t["dt"]
    for label, color, name in (("scripted", COL["script"], "scripted"), ("learned", COL["L4"], "learned (imitation + RL, L4)")):
        ax.plot(time, t[label]["z"], color=color, lw=2, label=name)
        air = np.array(t[label]["airborne"])
        ax.fill_between(time, 0, 1, where=air, transform=ax.get_xaxis_transform(), color=color, alpha=0.12)
    ax.axvline(0, color="k", lw=0.8, ls=":"); ax.text(0.02, 0.02, "leap starts", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_xlabel("time since the leap trigger (s)"); ax.set_ylabel("trunk height (m)")
    ax.set_title(f"One leap, seed {t['seed']} (shaded: all four feet off the floor)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "leap_trunk_height_trace.png", dpi=140); plt.close(fig)


def models():
    rows = []
    for tag, name, path in (("L2", L2, f"results/{L2}/eval/E2_n100.json"), ("L4", L4, f"results/{L4}/eval/E2_n100.json"),
                            ("L5", L5, f"results/{L5}/eval/E2_n100.json")):
        d = load(path)
        rows.append((tag + " combined", tag, d["script"]["per_episode"], d["combined"]["per_episode"], d["combined"]["summary"]["falls"],
                     d["script"]["summary"]["falls"]))
    for tag, name in (("L4", L4), ("L5", L5)):
        d = load(f"results/{name}/eval/E2_n100chained.json")
        rows.append((tag + " chained", tag, d["script"]["per_episode"], d["chained"]["per_episode"], d["chained"]["summary"]["falls"],
                     d["script"]["summary"]["falls"]))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, key, title in zip(axes, ("peak_rise_m", "leap_length_m", "flight_s"),
                              ("trunk rise minus script (m)", "forward distance minus script (m)", "airborne time minus script (s)")):
        for i, (label, tag, s, c, falls, sfalls) in enumerate(rows):
            m, ci = paired(c, s, key)
            ax.errorbar(m, i, xerr=ci, fmt="o", color=COL[tag], capsize=3)
        ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r[0]}\n({r[4]} falls)" for r in rows] if ax is axes[0] else [])
        ax.set_title(title, fontsize=10); ax.invert_yaxis()
    fig.suptitle(f"100 paired episodes (E2), mean difference and 95 % interval; script falls: {rows[0][5]}", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "leap_models_vs_script.png", dpi=140); plt.close(fig)


def drift():
    d = load("results/running_drift.json")
    names = [("Run R", "Run R"), (L2, "L2"), (L4, "L4"), (L5, "L5")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, key, title in zip(axes, ("speed_mean", "speed_error_mean", "heading_change_deg_mean"),
                              ("mean speed (m/s)", "mean |speed - command| (m/s)", "heading change in 20 s (deg)")):
        vals = [d[n][key] for n, _ in names]
        ax.bar([l for _, l in names], vals, color=[COL[l] for _, l in names])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Running with no leap (leap clock = 0), 20 episodes: does the network still run like Run R?", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "leap_running_drift.png", dpi=140); plt.close(fig)


def chain():
    d = load(f"results/{L4}/eval/chain_final.json")
    modes = [("script", "script", COL["script"]), ("chained", "L4 chained", COL["L4"]), ("combined", "L4 combined", "#60a5fa")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, key, title in zip(axes, ("speed_error", "heading_change_deg", "up_min_worst"),
                              ("mean |speed - command|, 10 s after (m/s)", "heading change, leap end to 10 s after (deg)",
                               "lowest uprightness, worst episode, 10 s after")):
        vals = [d[m]["summary"]["10s"][key] for m, _, _ in modes]
        ax.bar([l for _, l, _ in modes], vals, color=[c for _, _, c in modes])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=9)
    n = d["script"]["summary"]
    fig.suptitle(f"Run -> leap -> run, {n['n']} episodes: standing 10 s after the leap: "
                 + ", ".join(f"{l} {d[m]['summary']['minimum_goal']}/{n['n']}" for m, l, _ in modes), fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "leap_chain_10s.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (trace, models, drift, chain):
        f()
    print("wrote", *sorted(p.name for p in OUT.glob("leap_*.png")))
