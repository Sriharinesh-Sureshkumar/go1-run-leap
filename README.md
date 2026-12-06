# go1-run-leap

A Unitree Go1 quadruped that runs and leaps in simulation (MuJoCo), trained with PPO. The goal of this repo is a **learned** leap.

## What this is

This repo continues a university group project (Robot Autonomy 2026, group 01), where a Go1 was trained in MuJoCo
with PPO (Stable-Baselines3) to run straight at a commanded speed. This repo keeps only the parts needed to go
further: the environment, training and evaluation code, the final running policy ("Run R") and the scripted leap.

The goal was to turn the leap from a hand-written script into something a neural network produces: first by copying
the script (imitation), then by improving it with reinforcement learning, and finally run -> leap -> run. That is done
(see below); the story and the limits are in [docs/LEAP_LEARNING.md](docs/LEAP_LEARNING.md).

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

## Learned leap (imitation + RL)

![scripted vs learned](media/videos/leap_scripted_vs_learned.gif)

A neural network (Run R's network plus one extra input, the leap clock) now produces the leap. It was **imitated from the
script, then RL fine-tuned** (final model L4: `models/leap_rl_L4_20261206-220815_final.zip`). It is **not fully learned**:
the moment the leap starts and the leap clock come from outside the network.

Run -> leap -> run, 100 episodes, seeds 2000-2099, random trigger, 10 s of running after the leap
(`results/leap_rl_L4_20261206-220815/eval/chain_final.json`):

| Measure | Script | L4 (Run R + network only in the leap) | L4 (network everywhere) |
|---|---|---|---|
| Leap, land, stay standing 10 s | 100 of 100 | 100 of 100 | 100 of 100 |
| Falls | 0 | 0 | 0 |
| Heading change, leap end to 10 s after | 6.68 deg | 4.70 deg | 4.09 deg |

The learned leap **matches** the script and is a few millimetres taller (+0.0025 m trunk rise combined, 100 paired
episodes); it does not beat it in any way that matters. A stronger RL run (L5) leaped higher but ran worse and fell
twice in 100 episodes, so it was not used. Details, plots and limits: [docs/LEAP_LEARNING.md](docs/LEAP_LEARNING.md);
every run with its settings: [results/RUNLOG.md](results/RUNLOG.md).

## Roadmap

Full plan: [docs/ROADMAP.md](docs/ROADMAP.md). All four steps are done:

- **A. Record** the scripted leap (observations and actions). Done.
- **B. Imitation:** train a policy to copy it. Done (L2).
- **C. RL fine-tune** of the imitation policy with PPO. Done (L4 chosen).
- **D. Run -> leap -> run** in one policy. Done (100 of 100 episodes, no falls).

Not tried yet: a "leap now" flag instead of the leap clock, and having the network decide *when* to leap.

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
├── scripts/                  check_env.py, leap recording / cloning / evaluation / media / plots, statistics
├── models/                   earlier runs' final models (Runs E to R), leap models L1 to L5 (L4 is the one used)
├── results/                  per-run settings, logs, curves, evaluation; SETTINGS_CHANGES.md
├── media/                    videos and images
└── docs/                     SETUP.md, ROADMAP.md, BASELINE_RESULTS.md, LEAP_LEARNING.md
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
| Scripted vs learned leap, side by side, 0.25x (label: scripted / learned (imitation + RL)) | [media/videos/leap_scripted_vs_learned_0.25x.mp4](media/videos/leap_scripted_vs_learned_0.25x.mp4), [GIF](media/videos/leap_scripted_vs_learned.gif) |
| Plots (trunk height, models vs script, running drift, 10 s chain) | [media/images/](media/images/) |

## Acknowledgements

- Original group project (Robot Autonomy 2026, group 01): Md Shariq Jamil, Ishwarya Mohan, Sriharinesh Sureshkumar,
  Md Iesa Ali Ahmed, Hrick Bose, Vekariya Viraj Parbatbhai.
- Go1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Unitree Robotics, BSD-3-Clause; license kept in `assets/unitree_go1/LICENSE`).
- [MuJoCo](https://mujoco.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [Gymnasium](https://gymnasium.farama.org).
- Reward terms follow the ideas of legged_gym (as noted in the original project).

License: TODO (not chosen yet).
