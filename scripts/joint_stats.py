"""Measure joint angles, actions and foot positions of a trained policy. Read-only.

Usage (from the repository root):
    python scripts/joint_stats.py --checkpoint models/<run_id>_final.zip [--episodes 20] [--seed 0]

The checkpoint is loaded as in src/evaluate.py: with its VecNormalize statistics, the
run's own results/<run_id>/config.yaml, deterministic actions, episode i seeded with
seed + i. Nothing is written; the tables are printed.

Per joint it prints: the standing-pose angle (home keyframe), the mean and standard
deviation of the angle during the episodes, the mean minus standing (degrees), the
mean joint target the policy asks for, the mean absolute action, how often the action
is at its limit (|action| >= 0.99), the mean absolute raw policy output before it is
clipped to [-1, 1] and how often it is beyond 1, the mean absolute motor torque and
how often the torque is at the motor's limit. Per foot it prints the foot's mean position relative
to the trunk (sideways and below), against the standing pose.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from envs.quadruped_env import FOOT_NAMES, QuadrupedEnv, evaluation_config  # noqa: E402
from evaluate import parse_checkpoint  # noqa: E402


def foot_positions_in_body(env):
    """Each foot's position relative to the trunk, in the trunk's frame (x forward, y left, z up)."""
    rot = env.data.xmat[env.trunk_id].reshape(3, 3)
    trunk = env.data.xpos[env.trunk_id]
    return np.array([rot.T @ (env.data.geom_xpos[g] - trunk) for g in env.foot_geom_ids])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="models/<run_id>_<steps>_steps.zip or <run_id>_final.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    zip_path, stats_path, run_id, steps_tag = parse_checkpoint(args.checkpoint)
    with open(ROOT / "results" / run_id / "config.yaml") as f:
        env_cfg = evaluation_config(yaml.safe_load(f)["env"])  # no random target-heading offsets

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    env = QuadrupedEnv.from_config(env_cfg)
    env.action_space.seed(args.seed)
    norm = VecNormalize.load(str(stats_path), DummyVecEnv([lambda: QuadrupedEnv.from_config(env_cfg)]))
    norm.training = False  # do not update the running statistics
    model = PPO.load(str(zip_path), device="cpu")
    model.set_random_seed(args.seed)
    m = env.model

    # Joint names in qpos[7:] order (the same order as the actuators and the action).
    joint_names = [m.joint(m.actuator_trnid[i, 0]).name.removesuffix("_joint") for i in range(m.nu)]
    force_limit = m.actuator_forcerange[:, 1]

    # Standing pose: home keyframe, kinematics only.
    env.data.qpos[:] = env.home_qpos
    mujoco.mj_kinematics(m, env.data)
    standing_feet = foot_positions_in_body(env)

    def raw_action(obs):
        """The policy's deterministic output before any clipping (model.predict clips it to [-1, 1])."""
        obs_tensor, _ = model.policy.obs_to_tensor(norm.normalize_obs(obs))
        with torch.no_grad():
            return model.policy.get_distribution(obs_tensor).get_actions(deterministic=True).cpu().numpy()[0]

    angles, actions, raws, torques, feet = [], [], [], [], []
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + i)
        while True:
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            raws.append(raw_action(obs))
            obs, _, terminated, truncated, _ = env.step(action)
            angles.append(env.data.qpos[7:].copy())
            actions.append(np.clip(action, -1.0, 1.0))  # the env clips actions to [-1, 1]
            torques.append(env.data.actuator_force.copy())
            feet.append(foot_positions_in_body(env))
            if terminated or truncated:
                break
    env.close()
    angles, actions, raws, torques, feet = map(np.array, (angles, actions, raws, torques, feet))

    deg = np.degrees
    print(f"{run_id} {steps_tag}: {args.episodes} episodes, {len(angles)} steps, deterministic")
    print(f"action_scale {env.action_scale} rad per action unit; kp {m.actuator_gainprm[0, 0]:g} "
          f"(position actuators, no kv); joint damping (acts as kd) {m.dof_damping[6:9].tolist()} "
          f"N m s/rad for hip/thigh/calf; torque limits {force_limit[:3].tolist()} N m")
    print("joint | standing deg | mean deg | std deg | mean - standing deg | mean target deg | "
          "mean |action| | |action| >= 0.99 | mean |raw output| | |raw output| > 1 | mean |torque| N m | torque at limit")
    targets = env.default_joint_pos + env.action_scale * actions
    for j, name in enumerate(joint_names):
        print(f"{name} | {deg(env.default_joint_pos[j]):.1f} | {deg(angles[:, j].mean()):.1f} | "
              f"{deg(angles[:, j].std()):.1f} | {deg(angles[:, j].mean() - env.default_joint_pos[j]):+.1f} | "
              f"{deg(targets[:, j].mean()):.1f} | {np.abs(actions[:, j]).mean():.2f} | "
              f"{100 * np.mean(np.abs(actions[:, j]) >= 0.99):.1f} % | {np.abs(raws[:, j]).mean():.2f} | "
              f"{100 * np.mean(np.abs(raws[:, j]) > 1):.1f} % | {np.abs(torques[:, j]).mean():.1f} | "
              f"{100 * np.mean(np.abs(torques[:, j]) >= force_limit[j] - 1e-6):.1f} %")
    print(f"average over the 12 joints: |action| >= 0.99 on {100 * np.mean(np.abs(actions) >= 0.99):.1f} % of steps; "
          f"mean |raw output| {np.abs(raws).mean():.2f}, beyond 1 on {100 * np.mean(np.abs(raws) > 1):.1f} %")
    order = np.argsort(-np.abs(angles.mean(axis=0) - env.default_joint_pos))
    print("largest differences from standing: " + ", ".join(
        f"{joint_names[j]} {deg(angles[:, j].mean() - env.default_joint_pos[j]):+.1f} deg" for j in order[:3]))
    print("foot | standing sideways m | mean sideways m | standing below trunk m | mean below trunk m")
    for k, name in enumerate(FOOT_NAMES):
        print(f"{name} | {standing_feet[k, 1]:+.3f} | {feet[:, k, 1].mean():+.3f} | "
              f"{-standing_feet[k, 2]:.3f} | {-feet[:, k, 2].mean():.3f}")


if __name__ == "__main__":
    main()
