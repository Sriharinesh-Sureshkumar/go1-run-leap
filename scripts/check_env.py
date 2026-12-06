"""One-command health check of the whole toolchain.

Usage (from the repository root, venv active):
    python scripts/check_env.py            # all checks (about 2 minutes)
    python scripts/check_env.py --quick    # skip the training test and the Run R evaluation

Checks:
  (a) library versions        (b) headless render to a PNG (EGL, falls back to OSMesa)
  (c) env API + 200 random steps
  (d) 8 SubprocVecEnv, about 20k training steps   (e) Run R, 20 episodes vs the baseline

Temporary files (smoke runs, evaluation JSON) are deleted afterwards. The PNG goes to
check_env_out/frame.png (git-ignored).
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_R = "running/model/ppo_flat_terrain_20261204-201155_final.zip"
BASELINE = {"vx": 1.359, "return": 2726.46, "falls_pct": 0}  # running/README.md, Run R results

results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def check_versions():
    import gymnasium, mujoco, numpy, stable_baselines3, torch
    report("(a) versions", True, f"python {sys.version.split()[0]}, mujoco {mujoco.__version__}, "
           f"stable-baselines3 {stable_baselines3.__version__}, torch {torch.__version__}, "
           f"numpy {numpy.__version__}, gymnasium {gymnasium.__version__}")


def render_child(out):
    """Runs in a child process so MUJOCO_GL is set before mujoco is imported."""
    sys.path.insert(0, str(ROOT / "src"))
    import imageio
    import mujoco
    import yaml
    from envs.quadruped_env import QuadrupedEnv
    with open(ROOT / "configs" / "train_config.yaml") as f:
        env = QuadrupedEnv.from_config(yaml.safe_load(f)["env"])
    env.reset(seed=0)
    renderer = mujoco.Renderer(env.model, 480, 640)
    renderer.update_scene(env.data)
    frame = renderer.render()
    imageio.imwrite(out, frame)
    print(f"{frame.shape} unique_colors={len({tuple(p) for p in frame.reshape(-1, 3)[::50]})}")


def check_render():
    out = ROOT / "check_env_out" / "frame.png"
    out.parent.mkdir(exist_ok=True)
    for backend in ("egl", "osmesa"):
        env = dict(os.environ, MUJOCO_GL=backend, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, __file__, "--render-child", str(out)],
                           env=env, capture_output=True, text=True)
        if p.returncode == 0 and out.exists():
            colors = int(re.search(r"unique_colors=(\d+)", p.stdout).group(1))
            report("(b) headless render", colors > 10, f"backend {backend}, {p.stdout.strip()}, saved {out.relative_to(ROOT)}")
            return
    report("(b) headless render", False, f"egl and osmesa both failed: {p.stderr.strip()[-200:]}")


def check_env_steps():
    sys.path.insert(0, str(ROOT / "src"))
    import yaml
    from stable_baselines3.common.env_checker import check_env
    from envs.quadruped_env import QuadrupedEnv
    with open(ROOT / "configs" / "train_config.yaml") as f:
        env = QuadrupedEnv.from_config(yaml.safe_load(f)["env"])
    check_env(env)
    env.reset(seed=0)
    resets, t = 0, time.perf_counter()
    for _ in range(200):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
            resets += 1
    report("(c) env + 200 random steps", True,
           f"API check ok, obs {env.observation_space.shape[0]}, actions {env.action_space.shape[0]}, "
           f"physics {1 / env.model.opt.timestep:.0f} Hz, policy {1 / env.dt:.0f} Hz, "
           f"{resets} resets, {time.perf_counter() - t:.2f} s")


def cleanup_smoke():
    for p in list(ROOT.glob("models/smoke_*")) + list(ROOT.glob("results/smoke_*")) + list(ROOT.glob("runs/smoke_*")):
        if p.is_dir():
            for f in sorted(p.rglob("*"), reverse=True):
                f.rmdir() if f.is_dir() else f.unlink()
            p.rmdir()
        else:
            p.unlink()


def check_training():
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1")
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "src/train.py", "--smoke", "--timesteps", "20000"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t
    m = re.search(r"(\d+) envs", p.stdout)
    done = re.search(r"completed: (\d+) steps in ([\d.]+) min", p.stdout)
    ok = p.returncode == 0 and bool(done) and bool(m) and m.group(1) == "8"
    detail = f"{m.group(1)} envs, {done.group(1)} steps, {dt:.0f} s" if ok else p.stderr.strip()[-300:]
    report("(d) 8-env training smoke run", ok, detail)
    cleanup_smoke()


def check_run_r():
    ckpt = ROOT / RUN_R
    if not ckpt.exists():
        report("(e) Run R evaluation", False, f"missing {RUN_R}")
        return
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "src/evaluate.py", "--checkpoint", RUN_R, "--episodes", "20",
                        "--seed", "0", "--tag", "check_env"], cwd=ROOT, env=env, capture_output=True, text=True)
    for f in ROOT.glob("results/*/eval/*_check_env.json"):
        f.unlink()
    try:
        ret = float(re.search(r"return:\s+([\d.]+)", p.stdout).group(1))
        vx = float(re.search(r"forward velocity:\s+([+-][\d.]+)", p.stdout).group(1))
        falls = int(re.search(r"fall rate:\s+(\d+) %", p.stdout).group(1))
    except AttributeError:
        report("(e) Run R evaluation", False, p.stderr.strip()[-300:] or p.stdout.strip()[-300:])
        return
    ok = abs(vx - BASELINE["vx"]) < 0.001 and abs(ret - BASELINE["return"]) < 0.01 and falls == BASELINE["falls_pct"]
    report("(e) Run R evaluation (20 episodes)", ok,
           f"+{vx:.3f} m/s (baseline +{BASELINE['vx']}), return {ret:.2f} (baseline {BASELINE['return']}), "
           f"falls {falls} % (baseline {BASELINE['falls_pct']} %)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip (d) training and (e) Run R evaluation")
    parser.add_argument("--render-child", metavar="PNG", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render_child:
        render_child(args.render_child)
        return
    check_versions()
    check_render()
    check_env_steps()
    if not args.quick:
        check_training()
        check_run_r()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
