# Running: the final trotting policy (Run R)

A Unitree Go1 in MuJoCo, trained with PPO (Stable-Baselines3) to run straight ahead at a commanded speed of 1.0–2.0 m/s with a clean diagonal trot. This folder holds the final model, its settings, its evaluation results and its video.

## What is in this folder

| File | What it is |
|---|---|
| `model/ppo_flat_terrain_20261204-201155_final.zip` | The trained policy (Run R final) |
| `model/ppo_flat_terrain_20261204-201155_vecnormalize_final.pkl` | Its observation normalization statistics (needed to run the policy) |
| `config.yaml` | The full environment and training settings of Run R |
| `reward_curve.png` | Mean episode return and length during Run R's training |
| `eval/..._final_n20.json` | 20-episode evaluation: return, speed, falls |
| `eval/..._final_gait_n20.json` | Gait check: feet on the ground, trot timing, trunk height, roll |
| `eval/..._final_heading_n20.json` | Straightness check: heading change, sideways drift, wobble |
| `videos/run_R_running_0.25x.mp4` | Video, 0.25× slow motion, first 10 s of the first 3 evaluation episodes |
| `videos/run_R_running_preview.gif` | Short preview at real speed (1.5 m/s command, side view) |

The code is shared with the rest of the project and stays where the course template puts it:
- `src/envs/quadruped_env.py`: the environment (observation, actions, rewards, gait clock, heading command).
- `src/train.py`: PPO training, including fine-tuning from a saved model (`--init-from`).
- `src/evaluate.py`: evaluation and video recording.
- `scripts/gait_stats.py`, `scripts/heading_stats.py`: the gait and straightness checks.

## Results (Run R final, 20 episodes, seed 0, deterministic actions)

| Measure | Value |
|---|---|
| Falls | 0 of 20 |
| Mean forward speed | 1.359 m/s (commands 1.0–2.0 m/s) |
| Speed by command band | 1.12 / 1.50 / 1.80 m/s (low / middle / high third) |
| Mean return | 2726.46 |
| Trot timing score (0–1) | 0.980 |
| Both diagonal leg pairs in step | 82.7 % of the time |
| Mean / biggest heading change over 20 s | 1.7° / 1.9° |
| Mean sideways drift over 20 s | 0.42 m |
| Wobble per gait cycle | 0.73° |
| Trunk height / roll | 0.287 m / +3.25° |

It can also turn on command: asked to turn to a new heading, it turns 30° in about 2 s and 60° in about 3.6 s, to both sides, without falling.

## How it works

- **Actions:** 12 numbers, one per joint, as offsets from the standing pose, times 0.25 rad, held for one 0.02 s control step (5 physics steps of 0.004 s).
- **Observation (50 numbers):** trunk velocity and turning rate (body frame), gravity direction, the command (forward speed, sideways speed, turning rate), 12 joint angles, 12 joint speeds, the last action, and a gait clock (sine and cosine of a 0.35 s cycle).
- **Main rewards:** follow the commanded speed (`tracking_lin_vel` 1.0) and turning rate (`tracking_ang_vel` 0.5); trot in time with the gait clock, diagonal pairs together (`trot_timing` 1.5); lift the feet (`foot_clearance` 0.05). Small penalties for vertical bouncing, tilting, rolling, joint torques and jerky actions. All weights are in `config.yaml`.
- **Heading command:** every step the turning-rate command is set to −0.5 × (heading error), limited to ±1 rad/s, so the robot steers back to its target heading. In training the target heading was moved by a random amount up to ±30° at each reset, so the robot practised turning. In evaluation the target is the start heading.

## How it was trained

Four runs, each starting from the one before (`--init-from`), about 9.5M steps in total, on CPU with 8 parallel environments. All runs use `algorithm.batch_size=2048 algorithm.n_epochs=5 algorithm.target_kl=0.02 env.tracking_sigma=0.25 env.action_scale=0.25 env.gait_clock=true`.

| Run | Starts from | Steps | What changed | Why |
|---|---|---|---|---|
| L | scratch | 3.0M | gait clock 0.5 s, trot_timing 1.0, foot_clearance 0.5, commands 0.8–1.6 m/s | Reward the trot pattern itself |
| M | Run L | 2.0M | tracking_ang_vel 0.5, trot_timing 1.5, foot_clearance 0.15 | Run L turned a lot and kept its feet in the air too long |
| N | Run M | 3.0M | gait clock 0.35 s, foot_clearance 0.05, commands 1.0–2.0 m/s | Faster, shorter steps and faster running |
| R | Run N | 1.5M | heading command on, practice turns up to ±30° | Run N drifted off its heading (mean 11°, up to 39°) |

The exact commands, every intermediate result and the runs that did not work are in `results/SETTINGS_CHANGES.md` (sections "Run L" to "Run R"). Run R's command:

```bash
export MUJOCO_GL=egl
python src/train.py --init-from models/ppo_flat_terrain_20261204-175432_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.heading_command=true --set 'env.heading_target_range=[-0.52,0.52]'
```

## How to run it

From the repository root, with the virtual environment active:

```bash
export MUJOCO_GL=egl
python src/evaluate.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20 --seed 0
```

Add `--record --slowmo 0.25` to save a video in `media/videos/ppo_flat_terrain_20261204-201155/`. The gait and straightness checks take the same `--checkpoint`:

```bash
python scripts/gait_stats.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20
python scripts/heading_stats.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20
```

The evaluation scripts read the run's settings from `results/ppo_flat_terrain_20261204-201155/config.yaml` (the same as `config.yaml` here) and write their results to `results/ppo_flat_terrain_20261204-201155/eval/`.
