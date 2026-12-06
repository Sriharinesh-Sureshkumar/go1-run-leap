# go1-run-leap

A Unitree Go1 quadruped that runs and leaps in simulation (MuJoCo), trained with PPO. The goal of this repo is a **learned** leap.

## What this is

This repo continues a university group project (Robot Autonomy 2026, group 01), where a Go1 was trained in MuJoCo
with PPO (Stable-Baselines3) to run straight at a commanded speed. This repo keeps only the parts needed to go
further: the environment, training and evaluation code, the final running policy ("Run R") and the scripted leap.

The next goal is to turn the leap from a hand-written script into something the robot **learns**: first by copying
the script (imitation), then by improving it with reinforcement learning, and finally run -> leap -> run.

## Baseline results (starting point)

Run R, 20 episodes of 20 s, seed 0 (details and file references: [docs/BASELINE_RESULTS.md](docs/BASELINE_RESULTS.md)).

| Measure | Value |
|---|---|
| Falls | 0 of 20 |
| Forward speed | +1.359 m/s (commands 1.0 to 2.0 m/s) |
| Trot timing score | 0.980 |
| Mean / biggest heading change over 20 s | 1.7 deg / 1.9 deg |
| Sideways drift over 20 s | 0.42 m |

Scripted leap on top of Run R, 20 episodes:

| Measure | Value |
|---|---|
| Successful leaps | 20 of 20 |
| Time in the air | 0.283 s |
| Trunk rise | 0.144 m (almost straight up) |

**The baseline leap is scripted, not learned.** It is a hand-written crouch-and-push that starts in specific
trot-phase windows. Earlier attempts to learn it with RL alone (Runs S and T) failed.

## Roadmap

Full plan: [docs/ROADMAP.md](docs/ROADMAP.md).

- **A. Record** the scripted leap (observations and actions).
- **B. Imitation:** train a policy to copy it.
- **C. RL fine-tune** of the imitation policy with PPO.
- **D. Run -> leap -> run** in one policy.

## Repository layout

```
.
├── src/
│   ├── train.py              PPO training (--init-from, --set key=value)
│   ├── evaluate.py           evaluation and video recording
│   └── envs/quadruped_env.py Go1 environment (observation, rewards, gait clock, heading command)
├── configs/train_config.yaml base settings
├── assets/unitree_go1/       Go1 robot model (MuJoCo Menagerie)
├── running/                  Run R: model, settings, evaluation, videos
├── leap/                     the scripted leap: code, evaluation, videos
├── scripts/                  check_env.py and gait / heading / joint / leap statistics
├── models/                   earlier runs' final models (Runs E to R)
├── results/                  per-run settings, logs, curves, evaluation; SETTINGS_CHANGES.md
├── media/                    videos and images
└── docs/                     SETUP.md, ROADMAP.md, BASELINE_RESULTS.md
```

## Quick start

Full instructions: [docs/SETUP.md](docs/SETUP.md). Short version (Ubuntu 22.04 / WSL2, CPU only):

```bash
uv venv --seed --python 3.12 .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export MUJOCO_GL=egl
python scripts/check_env.py
```

Evaluate Run R (expected: +1.359 m/s, 0 falls):

```bash
python src/evaluate.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20 --seed 0 --tag mycheck
```

## Media

| What | Status |
|---|---|
| Run R running (preview GIF) | [running/videos/run_R_running_preview.gif](running/videos/run_R_running_preview.gif) |
| Scripted leap (preview GIF) | [leap/videos/timed_leap_preview.gif](leap/videos/timed_leap_preview.gif) |
| Learned leap demo video | TODO (after step B or C) |
| Run -> leap -> run demo video | TODO (after step D) |

## Acknowledgements

- Original group project (Robot Autonomy 2026, group 01): Md Shariq Jamil, Ishwarya Mohan, Sriharinesh Sureshkumar,
  Md Iesa Ali Ahmed, Hrick Bose, Vekariya Viraj Parbatbhai.
- Go1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Unitree Robotics, BSD-3-Clause; license kept in `assets/unitree_go1/LICENSE`).
- [MuJoCo](https://mujoco.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [Gymnasium](https://gymnasium.farama.org).
- Reward terms follow the ideas of legged_gym (as noted in the original project).

License: TODO (not chosen yet).
