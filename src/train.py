"""Train a PPO policy for the Go1 with Stable-Baselines3.

Usage (from the repository root):
    python src/train.py --config configs/train_config.yaml
    python src/train.py --timesteps 200000 --save-every 25000     # shorter test run
    python src/train.py --smoke --timesteps 32768 --save-every 16384
    python src/train.py --set algorithm.batch_size=2048 --set algorithm.target_kl=0.02
    python src/train.py --init-from models/<run_id>_final.zip      # fine-tune a saved model

Each run gets an ID `<experiment_name>_<YYYYMMDD-HHMMSS>` (smoke runs start with
`smoke_`) and writes:
    runs/<run_id>/                              TensorBoard logs
    models/<run_id>_<steps>_steps.zip           checkpoints, each with its
    models/<run_id>_vecnormalize_<steps>_steps.pkl   observation/reward statistics
    models/<run_id>_final.zip, models/<run_id>_vecnormalize_final.pkl
    results/<run_id>/config.yaml                config actually used
    results/<run_id>/progress.csv               training metrics per update
    results/<run_id>/summary.json               key settings and final numbers
    results/<run_id>/reward_curve.png           training curves
    results/runs_index.csv                      one row per run (smoke runs left out)

With --init-from, the new run starts from a saved model's network weights and its
observation/reward statistics, but is otherwise a new run: new run ID, step counter
from 0, and the env settings and reward weights of its own config and --set values.
If the new run's observation only adds parts at the end of the parent's (for example
env.heading_obs=true on top of a gait-clock parent), the network is widened: the parent's
weights are copied and the new inputs get zero weights in the first layer of the policy and
value networks, so the new run starts out acting exactly like the parent. The new inputs
start with mean 0 and variance 1 in the observation statistics.
"""
import argparse
import copy
import csv
import json
import pickle
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write plots to files, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from envs import env_class
from envs.quadruped_env import QuadrupedEnv

ROOT = Path(__file__).resolve().parents[1]
INDEX_FIELDS = [
    "run_id", "owner", "started", "status", "total_timesteps", "n_envs", "seed",
    "learning_rate", "batch_size", "n_steps", "wall_time_min", "steps_per_s",
    "final_ep_rew_mean", "final_ep_len_mean", "git_commit",
]


def git_info(paths=()):
    """Read-only git details for the record: owner, commit, uncommitted changes.

    Call this before the run writes anything, so the run's own outputs don't count.
    `git status --porcelain` lists modified, staged and untracked files but skips
    git-ignored ones. `paths` limits the check to those paths (used for testing).
    """
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {
        "owner": run("config", "user.name") or "unknown",
        "git_commit": run("rev-parse", "--short", "HEAD"),
        "git_uncommitted_changes": bool(run("status", "--porcelain", "--", *paths)),
    }


def parse_value(text):
    """Turn a --set value into a number, bool, null or string, as YAML would."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            value = float(value)  # YAML 1.1 reads "3e-4" as text
        except ValueError:
            pass
    return value


def apply_overrides(cfg, items):
    """Apply --set key=value overrides (dotted keys) to cfg; only existing keys are allowed."""
    applied = {}
    for item in items:
        key, sep, text = item.partition("=")
        if not sep or not key:
            sys.exit(f"--set expects key=value, got {item!r}")
        node, parts = cfg, key.split(".")
        for i, part in enumerate(parts):
            if not isinstance(node, dict) or part not in node:
                where = ".".join(parts[:i]) or "the top level"
                options = sorted(node) if isinstance(node, dict) else []
                sys.exit(f"--set: unknown key {key!r} ({part!r} not found in {where}; "
                         f"available: {options})")
            if i < len(parts) - 1:
                node = node[part]
        if isinstance(node[parts[-1]], dict):
            sys.exit(f"--set: {key!r} is a section, set one of its keys instead: {sorted(node[parts[-1]])}")
        node[parts[-1]] = parse_value(text)
        applied[key] = node[parts[-1]]
    return applied


def last_train_metrics(progress_csv):
    """Final PPO training diagnostics from the last row of progress.csv."""
    try:
        with open(progress_csv) as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return {}
    if not rows:
        return {}
    keys = {"approx_kl": "train/approx_kl", "clip_fraction": "train/clip_fraction",
            "action_std": "train/std", "value_loss": "train/value_loss"}
    return {name: round(float(rows[-1][col]), 4) for name, col in keys.items() if rows[-1].get(col)}


def plot_progress(progress_csv, save_path, title):
    """Plot mean episode return and length against environment steps."""
    with open(progress_csv) as f:
        rows = [r for r in csv.DictReader(f) if r.get("rollout/ep_rew_mean")]
    if not rows:
        return False
    steps = [int(float(r["time/total_timesteps"])) for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax1.plot(steps, [float(r["rollout/ep_rew_mean"]) for r in rows])
    ax1.set_ylabel("Mean episode return")
    ax2.plot(steps, [float(r["rollout/ep_len_mean"]) for r in rows])
    ax2.set_ylabel("Mean episode length (steps)")
    ax2.set_xlabel("Environment steps")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return True


# First layers of the policy and value networks: the only weights that see the observation.
FIRST_LAYERS = ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight")


def widen_parent(weights, norm, n_extra, mean=None, var=None):
    """Add n_extra inputs at the end: zero weights in the first layers.

    Their normalization statistics are mean and var when given (measured), else mean 0 / variance 1.
    """
    weights = dict(weights)
    for name in FIRST_LAYERS:
        w = weights[name]
        weights[name] = torch.cat([w, torch.zeros(w.shape[0], n_extra, dtype=w.dtype)], dim=1)
    norm.obs_rms.mean = np.concatenate([norm.obs_rms.mean, np.zeros(n_extra) if mean is None else mean])
    norm.obs_rms.var = np.concatenate([norm.obs_rms.var, np.ones(n_extra) if var is None else var])
    return weights, norm


def measure_new_inputs(parent, parent_norm, env_cfg, n_old, steps, seed):
    """Run the parent policy (deterministic) in the new env for `steps` steps; return the mean and
    variance of the observation numbers after the first n_old.

    The VecNormalize step count is shared by all inputs and is large for a fine-tuned parent, so
    statistics set at widening barely move during training: they should start near the real values.
    """
    env = env_class(env_cfg).from_config(env_cfg)
    seen, episode = [], 0
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        seen.append(obs[n_old:].copy())
        action, _ = parent.predict(parent_norm.normalize_obs(obs[:n_old]), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            episode += 1
            obs, _ = env.reset(seed=seed + episode)
    env.close()
    seen = np.array(seen, dtype=np.float64)
    return seen.mean(axis=0), np.maximum(seen.var(axis=0), 1e-4)  # floor: an input that never changes stays finite


def load_parent(checkpoint, cfg):
    """Load the saved model for --init-from and check that it fits the new run.

    Returns its network weights, its VecNormalize statistics and a record for the results.
    If the new observation adds parts at the end of the parent's, the weights and statistics are widened.
    """
    from evaluate import parse_checkpoint  # finds the matching .pkl the same way evaluate.py does
    zip_path, stats_path, parent_run_id, _ = parse_checkpoint(checkpoint)
    parent = PPO.load(str(zip_path), device="cpu")
    with open(stats_path, "rb") as f:
        parent_norm = pickle.load(f)  # a VecNormalize object without its envs
    # The weights can only be copied if the network has the same shape in the new run.
    env = env_class(cfg["env"]).from_config(cfg["env"])
    new_layout = env.observation_layout()
    new = {"hidden layers": list(cfg["algorithm"]["policy_hidden_sizes"]),
           "observation size": env.observation_space.shape, "action size": env.action_space.shape}
    env.close()
    old = {"hidden layers": parent.policy_kwargs.get("net_arch"),
           "observation size": parent.observation_space.shape, "action size": parent.action_space.shape}
    # The parent's observation parts, from its own config (when it has one).
    parent_config = ROOT / "results" / parent_run_id / "config.yaml"
    old_layout = None
    if parent_config.exists():
        with open(parent_config) as f:
            parent_env = (lambda e: env_class(e).from_config(e))(yaml.safe_load(f)["env"])
        old_layout = parent_env.observation_layout()
        parent_env.close()
        if sum(size for _, size in old_layout) != old["observation size"][0]:
            old_layout = None  # config and checkpoint disagree: do not guess
    widened = []
    if (old_layout is not None and old_layout != new_layout
            and new_layout[:len(old_layout)] == old_layout and old["hidden layers"] == new["hidden layers"]
            and old["action size"] == new["action size"]):
        widened = new_layout[len(old_layout):]
    elif old_layout is not None and old_layout != new_layout:
        sys.exit(f"--init-from: the new observation {[n for n, _ in new_layout]} does not start with the "
                 f"parent's {[n for n, _ in old_layout]}, so the weights cannot be reused")
    wrong = [f"{key}: checkpoint {old[key]}, new run {new[key]}" for key in new
             if old[key] != new[key] and not (widened and key == "observation size")]
    if wrong:
        sys.exit(f"--init-from: {zip_path.name} does not fit the new run's network:\n  " + "\n  ".join(wrong))
    weights = parent.policy.state_dict()
    full = zip_path.resolve()
    record = {"checkpoint": str(full.relative_to(ROOT) if full.is_relative_to(ROOT) else full),
              "parent_run_id": parent_run_id}
    if widened:
        n_extra = sum(size for _, size in widened)
        mean = var = None
        steps = cfg["algorithm"].get("widen_stats_steps", 0)
        if steps:
            mean, var = measure_new_inputs(parent, parent_norm, cfg["env"], old["observation size"][0],
                                           steps, seed=10_000 + cfg["seed"])
            record["widened_stats"] = {"steps": steps, "mean": [round(float(v), 6) for v in mean],
                                       "var": [round(float(v), 6) for v in var]}
        weights, parent_norm = widen_parent(weights, parent_norm, n_extra, mean, var)
        record["widened_inputs"] = [name for name, _ in widened]
    return weights, parent_norm, record


class FreezeActorCallback(BaseCallback):
    """Critic warm-up: for the first `steps` timesteps only the critic (value network) learns.

    The actor (policy net, action net) and the action noise (log_std) are frozen, so the policy is exactly the
    parent's until the critic has learned the new rewards. Then they are unfrozen. Used with algorithm.freeze_actor_steps.
    """

    def __init__(self, steps):
        super().__init__()
        self.steps, self.frozen = steps, False

    def _actor_params(self):
        p = self.model.policy
        return [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std]

    def _on_training_start(self):
        for param in self._actor_params():
            param.requires_grad_(False)
        self.frozen = True
        print(f"Critic warm-up: actor and action noise frozen for the first {self.steps} timesteps")

    def _on_step(self):
        if self.frozen and self.num_timesteps >= self.steps:
            for param in self._actor_params():
                param.requires_grad_(True)
            self.frozen = False
            print(f"Critic warm-up done at timestep {self.num_timesteps}: actor unfrozen")
        return True


def reset_last_input_stats(venv):
    """Put the last observation input's VecNormalize statistics back to mean 0, variance 1."""
    venv.obs_rms.mean[-1] = 0.0
    venv.obs_rms.var[-1] = 1.0


class FixLastInputStatsCallback(BaseCallback):
    """Keep the last input's (the leap clock's) normalization at mean 0 / variance 1, as the parent was trained with.

    VecNormalize updates all inputs' statistics while training; the parent (leap clone) saw the clock unnormalized.
    The statistics are reset after every rollout. Used with algorithm.fix_last_input_stats.
    """

    def _on_training_start(self):
        reset_last_input_stats(self.training_env)

    def _on_rollout_end(self):
        reset_last_input_stats(self.training_env)

    def _on_step(self):
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="override algorithm.total_timesteps (config file unchanged)")
    parser.add_argument("--save-every", type=int, default=None,
                        help="override logging.save_every_steps (config file unchanged)")
    parser.add_argument("--smoke", action="store_true",
                        help="short test run: ID starts with smoke_ (git-ignored, not indexed)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any existing config value, e.g. --set algorithm.batch_size=2048 "
                             "(repeatable; config file unchanged)")
    parser.add_argument("--init-from", default=None, metavar="CHECKPOINT_ZIP",
                        help="start from a saved model, e.g. models/<run_id>_final.zip (fine-tuning)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    overrides = apply_overrides(cfg, args.set)
    algo, log_cfg = cfg["algorithm"], cfg["logging"]
    if algo["name"] != "PPO":
        sys.exit(f"train.py only supports algorithm.name: PPO (got {algo['name']!r})")
    if args.timesteps is not None:
        algo["total_timesteps"] = args.timesteps
    if args.save_every is not None:
        log_cfg["save_every_steps"] = args.save_every
    parent_weights = parent_norm = None
    if args.init_from:  # checked before this run writes any file
        parent_weights, parent_norm, init_from = load_parent(args.init_from, cfg)
        cfg["init_from"] = init_from  # saved in config.yaml and summary.json

    # One thread per process: PyTorch's default made SB3 PPO with a small MLP much slower.
    torch.set_num_threads(1)

    git = git_info()  # before any file of this run exists
    started = datetime.now()
    run_id = f"{cfg['experiment_name']}_{started:%Y%m%d-%H%M%S}"
    if args.smoke:
        run_id = f"smoke_{run_id}"
    tb_dir = ROOT / log_cfg["log_dir"] / run_id
    save_dir = ROOT / log_cfg["save_dir"]
    results_dir = ROOT / "results" / run_id
    for d in (tb_dir, save_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Run {run_id}: {algo['total_timesteps']} steps, {algo['n_envs']} envs, seed {cfg['seed']}")
    if overrides:
        print(f"Overrides: {overrides}")
    if parent_weights is not None:
        print(f"Starting from {cfg['init_from']['checkpoint']} (run {cfg['init_from']['parent_run_id']})")
        if cfg["init_from"].get("widened_inputs"):
            print(f"Widened the network: new inputs {cfg['init_from']['widened_inputs']} start with zero weights")
            if cfg["init_from"].get("widened_stats"):
                ws = cfg["init_from"]["widened_stats"]
                print(f"  their normalization statistics, measured over {ws['steps']} steps of the parent policy: "
                      f"mean {ws['mean']}, variance {ws['var']}")

    # Parallel envs, each in its own process. make_vec_env wraps each env in a
    # Monitor (records raw episode returns) and seeds env i with seed + i.
    env_cfg = cfg["env"]
    venv = make_vec_env(
        lambda: env_class(env_cfg).from_config(env_cfg),
        n_envs=algo["n_envs"],
        seed=cfg["seed"],
        vec_env_cls=SubprocVecEnv,
    )
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=algo["gamma"])
    if parent_norm is not None:
        # Start from the parent's observation/reward statistics; they keep updating while training.
        venv.obs_rms = parent_norm.obs_rms
        venv.ret_rms = parent_norm.ret_rms

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=algo["learning_rate"],
        n_steps=algo["n_steps"],
        batch_size=algo["batch_size"],
        n_epochs=algo["n_epochs"],
        gamma=algo["gamma"],
        gae_lambda=algo["gae_lambda"],
        clip_range=algo["clip_range"],
        ent_coef=algo["ent_coef"],
        target_kl=algo["target_kl"],
        policy_kwargs=dict(net_arch=list(algo["policy_hidden_sizes"]), log_std_init=algo["log_std_init"]),
        seed=cfg["seed"],
        device="cpu",
        verbose=1,
    )
    if parent_weights is not None:
        # Copy the parent's network weights, including its action noise (log_std, so
        # log_std_init is not used). The optimizer and step counter start fresh.
        model.policy.load_state_dict(parent_weights)
    model.set_logger(configure(str(tb_dir), ["stdout", "tensorboard"]))
    # Also keep the metrics as CSV in the run's results folder.
    model.logger.output_formats.append(configure(str(results_dir), ["csv"]).output_formats[0])

    # Checkpoints with their VecNormalize statistics, so each one can be replayed later.
    # save_freq counts calls to the vectorised env, i.e. n_envs steps each.
    checkpoint = CheckpointCallback(
        save_freq=max(log_cfg["save_every_steps"] // algo["n_envs"], 1),
        save_path=str(save_dir),
        name_prefix=run_id,
        save_vecnormalize=True,
    )

    callbacks = [checkpoint]
    if algo.get("freeze_actor_steps", 0) > 0:  # optional, off by default
        callbacks.append(FreezeActorCallback(algo["freeze_actor_steps"]))
    if algo.get("fix_last_input_stats", False):  # optional, off by default
        callbacks.append(FixLastInputStatsCallback())

    status, t0 = "completed", time.perf_counter()
    try:
        model.learn(total_timesteps=algo["total_timesteps"], callback=callbacks)
    except KeyboardInterrupt:
        status = "interrupted"
        print("Interrupted: saving what we have.")
    wall = time.perf_counter() - t0

    final_model = save_dir / f"{run_id}_final.zip"
    final_stats = save_dir / f"{run_id}_vecnormalize_final.pkl"
    if algo.get("fix_last_input_stats", False):
        reset_last_input_stats(venv)
    model.save(final_model)
    venv.save(str(final_stats))
    venv.close()

    episodes = list(model.ep_info_buffer)  # last (up to) 100 finished episodes, raw rewards
    plotted = plot_progress(results_dir / "progress.csv", results_dir / "reward_curve.png", run_id)
    rel = lambda p: str(Path(p).relative_to(ROOT))
    summary = {
        "run_id": run_id,
        **git,
        "status": status,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "command": shlex.join(["python"] + sys.argv),
        "overrides": overrides,
        **({"init_from": cfg["init_from"]["checkpoint"], "parent_run_id": cfg["init_from"]["parent_run_id"]}
           if parent_weights is not None else {}),
        "total_timesteps": int(model.num_timesteps),
        "requested_timesteps": algo["total_timesteps"],
        "n_envs": algo["n_envs"],
        "seed": cfg["seed"],
        "learning_rate": algo["learning_rate"],
        "batch_size": algo["batch_size"],
        "n_steps": algo["n_steps"],
        "wall_time_s": round(wall, 1),
        "steps_per_s": round(model.num_timesteps / wall) if wall > 0 else None,
        "final_ep_rew_mean": round(float(np.mean([e["r"] for e in episodes])), 3) if episodes else None,
        "final_ep_len_mean": round(float(np.mean([e["l"] for e in episodes])), 1) if episodes else None,
        "final_episodes_counted": len(episodes),
        "final_train_metrics": last_train_metrics(results_dir / "progress.csv"),
        "config": cfg,  # effective values, after --timesteps, --save-every and --set
        "checkpoints": [rel(p) for p in sorted(save_dir.glob(f"{run_id}_*_steps.zip"),
                                               key=lambda p: int(p.stem.rsplit("_", 2)[1]))],
        "final_model": rel(final_model),
        "final_vecnormalize": rel(final_stats),
        "tensorboard_dir": rel(tb_dir),
        "reward_curve": rel(results_dir / "reward_curve.png") if plotted else None,
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if not args.smoke:
        index = ROOT / "results" / "runs_index.csv"
        new = not index.exists()
        with open(index, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({**summary, "wall_time_min": round(wall / 60, 1)})

    print(f"\nRun {run_id} {status}: {summary['total_timesteps']} steps in {wall / 60:.1f} min")
    print(f"  final ep_rew_mean {summary['final_ep_rew_mean']}, ep_len_mean {summary['final_ep_len_mean']}")
    print(f"  model: {summary['final_model']}  stats: {summary['final_vecnormalize']}")
    print(f"  results: {rel(results_dir)}/")


if __name__ == "__main__":
    main()
