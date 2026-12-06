"""Behaviour cloning of the scripted leap into an extended Run R (Step B of the learned-leap plan).

Usage (from the repository root, venv active):
    python scripts/train_leap_clone.py --name leap_clone_L1

What it does
1. Loads Run R and adds ONE input to the first layer of the actor AND the critic: the "leap clock"
   (0 = no leap, otherwise (steps since the trigger + 1) / 66 during the 66-step leap). The new weights
   start at exactly 0, so at the start the extended network gives the same outputs as Run R for any clock
   value. This is checked and printed.
2. Trains the actor (policy net + action net) with supervised learning on data/leap_demos/demos_v1.npz:
   input = Run R's normalised observation (frozen Run R statistics) + the clock, target = the clean expert
   action (label). Loss = mean squared error between the network's action clipped to [-1, 1] and the label
   (the environment clips actions the same way). The critic is not trained here.
3. Keeps the weights with the best validation loss (validation = every 5th episode, split by episode).
4. Saves models/<name>_final.zip and models/<name>_vecnormalize_final.pkl (51 inputs, SB3 format),
   plus results/<name>/config.json and train_log.csv. Run R's own files are never written.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[1]
RUN_R_ZIP = ROOT / "running/model/ppo_flat_terrain_20261204-201155_final.zip"
RUN_R_STATS = ROOT / "running/model/ppo_flat_terrain_20261204-201155_vecnormalize_final.pkl"
SCRIPT_STEPS = 66  # 8 crouch + 8 push + 50 hold
STAGES = {"run_before": None, "crouch": 1, "push": 2, "hold": 3, "run_after": None}


class DummyEnv(gym.Env):
    """Only gives SB3 the 51-value observation space; never stepped."""

    def __init__(self, n_obs):
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}


def leap_clock(rel_step):
    """0 outside the script; (rel_step + 1) / 66 for rel_step in 0..65."""
    rel = np.asarray(rel_step)
    return np.where((rel >= 0) & (rel < SCRIPT_STEPS), (rel + 1) / SCRIPT_STEPS, 0.0).astype(np.float32)


def leap_input(rel_step, mode="clock"):
    """The extra network input. clock: as leap_clock. pulse (flag-only, B2): 1.0 on the first leap step (rel_step 0) only, else 0."""
    if mode == "clock":
        return leap_clock(rel_step)
    if mode == "pulse":
        return (np.asarray(rel_step) == 0).astype(np.float32)
    raise ValueError(mode)


def build_extended(run_r):
    """A new PPO with 51 inputs: Run R's weights, plus zero weights for the clock in actor and critic."""
    venv = DummyVecEnv([lambda: DummyEnv(51)])
    new = PPO("MlpPolicy", venv, policy_kwargs=run_r.policy_kwargs, device="cpu", seed=0,
              learning_rate=float(run_r.lr_schedule(1.0)), n_steps=run_r.n_steps, batch_size=run_r.batch_size,
              n_epochs=run_r.n_epochs, gamma=run_r.gamma, gae_lambda=run_r.gae_lambda,
              clip_range=float(run_r.clip_range(1.0)), ent_coef=run_r.ent_coef, vf_coef=run_r.vf_coef,
              max_grad_norm=run_r.max_grad_norm, target_kl=run_r.target_kl)
    sd = {k: v.clone() for k, v in run_r.policy.state_dict().items()}
    for key in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
        sd[key] = torch.cat([sd[key], torch.zeros(sd[key].shape[0], 1)], dim=1)
    new.policy.load_state_dict(sd)
    return new, venv


def extended_stats(stats, venv51):
    """Run R's VecNormalize statistics for 50 values, plus mean 0 / variance 1 for the clock."""
    new = VecNormalize(venv51, norm_obs=True, norm_reward=stats.norm_reward, clip_obs=stats.clip_obs,
                       clip_reward=stats.clip_reward, gamma=stats.gamma, epsilon=stats.epsilon)
    rms = RunningMeanStd(shape=(51,))
    rms.mean[:50], rms.var[:50], rms.count = stats.obs_rms.mean, stats.obs_rms.var, stats.obs_rms.count
    rms.mean[50], rms.var[50] = 0.0, 1.0
    new.obs_rms = rms
    new.ret_rms = stats.ret_rms
    return new


def actor_mean(policy, x):
    return policy.action_net(policy.mlp_extractor.forward_actor(x))


def critic_value(policy, x):
    return policy.value_net(policy.mlp_extractor.forward_critic(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="leap_clone_L1")
    parser.add_argument("--data", default="data/leap_demos/demos_v1.npz")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-mode", default="clock", choices=["clock", "pulse"],
                        help="clock = leap clock (L1-L5); pulse = flag-only: 1 on the first leap step, 0 otherwise")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    run_r = PPO.load(str(RUN_R_ZIP), device="cpu")
    stats = VecNormalize.load(str(RUN_R_STATS), DummyVecEnv([lambda: DummyEnv(50)]))
    new, venv51 = build_extended(run_r)

    d = np.load(ROOT / args.data)
    obs, label, rel, episode = d["obs"], d["label"], d["rel_step"].astype(int), d["episode"]
    norm = np.clip((obs - stats.obs_rms.mean) / np.sqrt(stats.obs_rms.var + stats.epsilon),
                   -stats.clip_obs, stats.clip_obs).astype(np.float32)
    clock = leap_input(rel, args.input_mode)
    x = torch.from_numpy(np.concatenate([norm, clock[:, None]], axis=1))
    y = torch.from_numpy(label)
    stage = np.where(rel < 0, 0, np.where(rel < 8, 1, np.where(rel < 16, 2, np.where(rel < SCRIPT_STEPS, 3, 4))))
    names = ["run_before", "crouch", "push", "hold", "run_after"]

    # 1. check: the extended network gives Run R's outputs when the clock is anything
    with torch.no_grad():
        idx = np.random.default_rng(0).choice(len(x), 20000, replace=False)
        xs = x[idx].clone()
        xs[:, 50] = torch.rand(len(xs))                      # random clock values
        mean_old = actor_mean(run_r.policy, xs[:, :50]); mean_new = actor_mean(new.policy, xs)
        val_old = critic_value(run_r.policy, xs[:, :50]); val_new = critic_value(new.policy, xs)
        d_act, d_val = float((mean_old - mean_new).abs().max()), float((val_old - val_new).abs().max())
    print(f"identity check on 20000 samples with random clock: max |action difference| {d_act:.2e}, "
          f"max |value difference| {d_val:.2e}", flush=True)
    assert d_act < 1e-5 and d_val < 1e-4, "extended network does not match Run R"

    # 2. split by episode
    val_mask = (episode % 5 == 0)
    tr, va = np.where(~val_mask)[0], np.where(val_mask)[0]
    print(f"train {len(tr)} samples ({len(np.unique(episode[tr]))} episodes), "
          f"val {len(va)} samples ({len(np.unique(episode[va]))} episodes)", flush=True)

    policy = new.policy
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)

    def losses(idx):
        with torch.no_grad():
            err = ((actor_mean(policy, x[idx]).clamp(-1, 1) - y[idx]) ** 2).mean(dim=1).numpy()
        out = {"all": float(err.mean())}
        for s, n in enumerate(names):
            m = stage[idx] == s
            out[n] = float(err[m].mean()) if m.any() else float("nan")
        return out

    log, best, best_sd = [], float("inf"), None
    v0 = losses(va)
    print(f"epoch 0 (= Run R): val loss {v0['all']:.5f} | " + " ".join(f"{n} {v0[n]:.5f}" for n in names), flush=True)
    log.append({"epoch": 0, "train_loss": float("nan"), **{f"val_{k}": v for k, v in v0.items()}})
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            loss = ((actor_mean(policy, x[b]).clamp(-1, 1) - y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        v = losses(va)
        log.append({"epoch": epoch, "train_loss": tot / len(perm), **{f"val_{k}": val for k, val in v.items()}})
        if v["all"] < best:
            best, best_epoch = v["all"], epoch
            best_sd = {k: t.clone() for k, t in policy.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch}: train {tot / len(perm):.5f} | val {v['all']:.5f} | "
                  + " ".join(f"{n} {v[n]:.5f}" for n in names) + f" | {time.time() - t0:.0f} s", flush=True)
    policy.load_state_dict(best_sd)
    vb = losses(va)
    print(f"best epoch {best_epoch}: val loss {vb['all']:.5f} | " + " ".join(f"{n} {vb[n]:.5f}" for n in names))

    # 3. save under new names
    out_zip = ROOT / "models" / f"{args.name}_final.zip"
    out_pkl = ROOT / "models" / f"{args.name}_vecnormalize_final.pkl"
    new.save(str(out_zip))
    extended_stats(stats, venv51).save(str(out_pkl))
    rdir = ROOT / "results" / args.name
    rdir.mkdir(parents=True, exist_ok=True)
    with open(rdir / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    with open(rdir / "config.json", "w") as f:
        json.dump({"name": args.name, "start_from": str(RUN_R_ZIP.relative_to(ROOT)), "data": args.data,
                   "inputs": 51, "input_mode": args.input_mode, "new_input": "leap clock" if args.input_mode == "clock" else "leap flag (1 on first leap step only)", "loss": "MSE of action clipped to [-1,1] vs clean label",
                   "optimizer": "Adam", "lr": args.lr, "batch": args.batch, "epochs": args.epochs, "seed": args.seed,
                   "val_split": "episodes with index % 5 == 0", "best_epoch": best_epoch,
                   "identity_check_max_abs_action_diff": d_act, "identity_check_max_abs_value_diff": d_val,
                   "val_loss_run_r_start": v0, "val_loss_best": vb}, f, indent=2)
    print(f"saved {out_zip.relative_to(ROOT)}, {out_pkl.relative_to(ROOT)}, results/{args.name}/")


if __name__ == "__main__":
    main()
