# go1-run-leap

A Unitree Go1 quadruped that **runs, leaps and keeps running** in simulation ([MuJoCo](https://mujoco.org)), with the leap
produced by a **neural network** that was **imitated from a hand-written script and then fine-tuned with reinforcement
learning** (PPO, [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)).

<p align="center">
  <img src="media/videos/leap_scripted_vs_learned.gif" alt="Scripted leap (blue frame) vs learned leap (orange frame), same seed, 0.25x slow motion" width="680">
</p>

<p align="center"><em>Left (blue): the hand-written script. Right (orange): the network (L4). Same robot, same seed, same moment of the trot cycle,
0.25x slow motion; the GIF shows the leap and the landing.<br>
Full clip, smoother and sharper: <a href="media/videos/leap_scripted_vs_learned_0.25x.mp4">media/videos/leap_scripted_vs_learned_0.25x.mp4</a>.</em></p>

> **Honest summary.** The leap is **not fully learned**. The network produces the crouch, push and landing, but *when* the leap
> starts (the trigger) and the leap clock come from outside the network. The learned leap **matches** the scripted one and is about
> 3 mm taller; it does not beat it in any way that matters. Everything below is measured in simulation on flat ground.

## Contents

[Results at a glance](#results-at-a-glance) · [What is learned and what is not](#what-is-learned-and-what-is-not) ·
[How it was built](#how-it-was-built) · [How the network works](#how-the-network-works) · [The leap](#the-leap) ·
[How it is evaluated](#how-it-is-evaluated) · [What we tried](#what-we-tried) · [Limits](#limits) ·
[Repository layout](#repository-layout) · [Quick start](#quick-start) · [Docs](#docs) · [Acknowledgements](#acknowledgements)

## Results at a glance

**Final test:** 100 episodes on seeds 5000-5099, which were never used for recording, training or choosing a model. The leap starts at a
random time (4-10 s) in the valid trot-phase windows. Every controller gets the same seeds and the same start step ("paired").
Differences are *model minus script*, mean with a 95 % interval ([all tables: docs/RESULTS_FINAL.md](docs/RESULTS_FINAL.md)).

| Controller | Leaps OK (of 100) | Falls | Trunk rise vs script | Airborne time vs script | Forward distance vs script |
|---|---|---|---|---|---|
| Script (hand-written) | 100 | 0 | reference: 0.155 m | reference: 0.305 s | reference: 0.083 m |
| **L4: imitation + RL (final model)**, network everywhere | **100** | **0** | **+0.0031 m (+0.0021 to +0.0041)** | +0.0010 s (-0.0018 to +0.0038) | +0.0009 m (-0.0017 to +0.0034) |
| L4, Run R runs and L4 only leaps | 99 | 1 | +0.0018 m (+0.0007 to +0.0028) | -0.0012 s (-0.0035 to +0.0011) | -0.0029 m (-0.0055 to -0.0003) |
| L2: imitation only | 100 | 0 | -0.0007 m (-0.0012 to -0.0001) | -0.0020 s (-0.0033 to -0.0007) | -0.0009 m (-0.0020 to +0.0003) |
| F1: imitation only, flag-only version | 100 | 0 | -0.0019 m (-0.0027 to -0.0011) | -0.0024 s (-0.0037 to -0.0011) | -0.0040 m (-0.0055 to -0.0025) |

**Run -> leap -> run** (the project's minimum goal: run, leap, land, stay standing). 100 episodes, 10 s of running after the leap
(`results/leap_rl_L4_20261206-220815/eval/chain_final.json`):

| | Script | L4 (Run R runs, L4 only leaps) | L4 (network everywhere) |
|---|---|---|---|
| Leap, land, stand 10 s | 100 of 100 | 100 of 100 | 100 of 100 |
| Falls | 0 | 0 | 0 |
| Heading change, leap end to 10 s after | 6.68 deg | 4.70 deg | 4.09 deg |
| Worst lowest-uprightness | 0.914 | 0.981 | 0.978 |

**What to take from it**
- The network **reproduces** the scripted leap: 100 of 100 leaps, no falls, and the run after landing is as good as the script's.
- RL (L4) adds a small, real gain in trunk rise (+3 mm on the final test, +2.5 mm on the earlier held-out set). Airborne time and
  forward distance do not change within the uncertainty.
- It is **reproducible**: three training seeds of the imitation step all land within 2 mm of the script's rise with no falls.
- A stronger RL run (L5) leaped much higher (+11 mm) but ruined the plain running (14 deg heading drift instead of 1.7 deg), so it was **not used**.

![Models against the script on the final test set](media/images/final_test_models.png)

## What is learned and what is not

| Learned (inside the network) | Given from outside the network |
|---|---|
| The crouch, push and landing motion, produced from the 50 observations and the leap input | **When** the leap starts (a trigger, in a valid trot-phase window) |
| Staying upright after landing and going back to running | The leap clock (0 while running, then 1/66 ... 66/66 over the leap) |
| Running itself (Run R, the starting weights of every leap network) | The reward weights and the definition of success |

New terms in one line each: **imitation / behaviour cloning** = supervised learning that copies a teacher's actions. **RL fine-tune** = PPO
that starts from the copied network and is rewarded for leaping. **Leap clock** = one extra network input. **Paired test** = the script and the
network are run on the same seeds and the same start step, so differences are not luck of the draw.

## How it was built

```mermaid
flowchart LR
    RR["Run R<br/>PPO running policy<br/>(+1.359 m/s, 0 falls)"] --> SC["Scripted leap<br/>Run R + hand-written<br/>crouch, push, hold"]
    SC --> A["A. Record<br/>600 episodes, 159,197<br/>observation / action pairs"]
    A --> B["B. Imitate<br/>behaviour cloning into<br/>Run R + 1 extra input<br/>L2 (clock), F1 (flag-only)"]
    B --> C["C. RL fine-tune<br/>PPO, leap reward<br/>L3 critic warm-up, L4"]
    C --> D["D. Run - leap - run<br/>10 s after the leap<br/>100 of 100 episodes"]
    D --> E["E. Showcase<br/>clip, plots, docs"]
    C -. "L5 too strong: running drifts" .-> X["not used"]
    B -. "F2/F3: RL on flag-only<br/>no gain" .-> X
```

| Step | Run | What | Result |
|---|---|---|---|
| A | demos v1 | Record the script: 600 episodes, noise 0 / 0.05 / 0.10, 159,197 samples (`data/`, git-ignored) | re-run reproduced the stored baseline |
| B | L1, L2 | Behaviour cloning, 40 then 200 epochs | L1 failed 6 of 20 held-out episodes (first crouch step too weak); **L2 meets all criteria** |
| C | L3 | RL, critic warm-up with the actor frozen | actor unchanged, criteria still met |
| C | L4 | RL, learning rate 3e-5, 1M steps | **final model**: +3 mm trunk rise, no falls |
| C | L5 | RL, learning rate 1e-4, 2M steps | taller, but running drifts, 2 falls in 100 (chained): rejected |
| D | D1 | Run -> leap -> run, 10 s after, 100 episodes | **minimum goal met 100 of 100** |
| (variant) | F1, F2, F3 | Flag-only: a one-step "leap now" pulse instead of the clock; then RL | F1 works (slightly weaker than clock); RL did not help |

Every run, with its settings, commands and numbers, is in [results/RUNLOG.md](results/RUNLOG.md).

## How the network works

The leap network **is** Run R's network plus one extra input. Its weights for that input start at exactly zero, so before training it gives
identical outputs to Run R (checked: difference 0).

```mermaid
flowchart LR
    subgraph IN["Observation: 51 numbers"]
        O50["Run R observation (50)<br/>body velocities and tilt, forward command,<br/>joint angles and velocities, last action,<br/>gait clock sin / cos"]
        LI["Leap input (1)<br/>clock: 0, then 1/66 ... 1<br/>or flag: 1 on the first step only"]
    end
    O50 --> N["VecNormalize<br/>(statistics from Run R)"]
    LI --> N
    N --> NET["Actor network<br/>256 - 256, tanh"]
    NET --> ACT["12 actions<br/>(3 per leg)"]
    ACT --> PD["Joint targets<br/>standing pose + 0.25 rad x action<br/>PD control"]
    PD --> SIM["MuJoCo Go1<br/>5 physics steps of 0.004 s"]
    SIM -->|"next observation, every 0.02 s (50 Hz)"| O50
```

| Setting | Value |
|---|---|
| Physics / policy rate | 250 Hz / 50 Hz (5 physics steps per action) |
| Actor and critic | separate MLPs, 256 - 256, tanh |
| Actions | 12 (3 per leg), joint target = standing pose + 0.25 rad x action |
| Run R | PPO, 0.35 s trot gait clock in the observation, commands 1.0-2.0 m/s |
| Imitation loss | MSE between the action (clipped to [-1, 1]) and the script's clean action |

## The leap

The script (the teacher) and the learned network both produce this pattern, over 66 control steps (1.32 s):

```mermaid
flowchart LR
    R1["Run R trots"] -->|"trigger: start of a valid<br/>trot-phase window"| CR["Crouch<br/>8 steps, 0.16 s<br/>thigh +1, calf -1"]
    CR --> PU["Push<br/>8 steps, 0.16 s<br/>thigh -0.5, calf +1"]
    PU --> HO["Land and hold<br/>50 steps, 1.0 s<br/>thigh 0, calf -0.5"]
    HO --> R2["Run R trots again<br/>(or the network keeps running)"]
```

(Values are offsets from the standing pose, times 0.25 rad, the same for all four legs; hips stay at 0.) The leap is only started at gait phases
0.09-0.20 or 0.51-0.69 of the 0.35 s trot cycle.

![Trunk height during one leap, script vs learned](media/images/leap_trunk_height_trace.png)

## How it is evaluated

```mermaid
flowchart TB
    subgraph SETS["Seeds: never reuse a set for a decision it did not make"]
        S1["Recording: 1000-1599"]
        S2["E1: 0-19 (baseline set)<br/>E2: 2000-2099 (used to compare and choose)"]
        S3["T: 5000-5099<br/>final test, never used for any decision"]
    end
    SETS --> P["Paired runs: same seed,<br/>same trigger step, same command"]
    P --> M1["script"]
    P --> M2["chained<br/>Run R runs, network only in the 66 leap steps"]
    P --> M3["combined<br/>network runs everything"]
    M1 --> NUM["Numbers per episode:<br/>airborne time, trunk rise, forward distance,<br/>lowest uprightness, falls, speed after"]
    M2 --> NUM
    M3 --> NUM
    NUM --> CI["Paired difference to the script<br/>mean and 95 % interval"]
```

- **Leap OK:** at least 0.2 s with no part of the robot touching the floor, and no fall.
- **Success criteria** (set before looking at results): all leaps OK, mean airborne time >= 90 % of the script's, mean trunk rise >= 90 %, no fall in the 100 steps after the leap.
- **Chained vs combined:** *chained* isolates the leap (Run R does the running); *combined* is the single-network version.
- **Run -> leap -> run:** 10 s of running after the leap (`scripts/eval_leap_chain.py`).
- **Running drift:** with the leap input at 0, does the network still run like Run R? (`scripts/check_running_drift.py`).

| Does the network still run like Run R when no leap happens? (20 episodes, 20 s) | Speed | Speed error | Heading change |
|---|---|---|---|
| Run R | 1.359 m/s | 0.019 | 1.66 deg |
| L2 | 1.363 | 0.018 | 1.68 deg |
| **L4** | 1.371 | 0.023 | 4.64 deg |
| L5 (rejected) | 1.438 | 0.079 | 14.05 deg |
| F1 (flag-only) | 1.322 | 0.056 | 1.52 deg |

![Running with no leap](media/images/leap_running_drift.png)

## What we tried

| Idea | Outcome |
|---|---|
| **Learn the leap with RL alone** (Runs S, T of the original project) | neither learned to leap (`docs/BASELINE_RESULTS.md`), which is why this repo imitates a script first |
| **Imitate a script** (L1, L2) | works; L1 failed on one start window because the first crouch step was too weak, longer training (L2) fixed it |
| **RL fine-tune** (L3, L4) | small real gain, no falls |
| **Stronger RL** (L5) | taller, but it changed the plain running and fell twice in 100 episodes |
| **Flag-only input** (F1) instead of the clock | also works with three training seeds, about 1 mm lower and slightly slower running than the clock version |
| **RL on the flag-only network** (F2, F3) | no gain; it mostly learned to run faster |

Training seeds: clock and flag-only imitation, seeds 0, 1, 2 each, all 100 of 100 on the final test with no falls
(`docs/RESULTS_FINAL.md`).

![Clock vs flag-only, three seeds each](media/images/clock_vs_flag_seeds.png)

## Limits

- Simulation only, flat ground, deterministic actions, no sensor noise, no pushes, one robot model.
- The leap trigger and the leap clock (or flag) are not decided by the network.
- The gain of the final model over the script is millimetres; "matches the script" is the accurate summary.
- One RL run per recipe (the imitation step was repeated over three seeds, the RL step was not).
- Not tested: robustness to noise, pushes and friction, command and start-time sweeps, other RL settings.
- `L4` in "chained" mode had 1 fall in 100 episodes on the final test (the script had none); in "combined" mode it had none.
  100 episodes are not enough to rank the two modes.

## Repository layout

```
.
├── src/
│   ├── train.py                 PPO training (--init-from, --set key=value, critic warm-up, clock statistics fix)
│   ├── evaluate.py              evaluation and slow-motion video recording
│   └── envs/quadruped_env.py    Go1 environment (observation, rewards, gait clock, leap clock / pulse options)
├── configs/                     train_config.yaml (Run R), leap_rl_config.yaml (clock), leap_flag_rl_config.yaml (flag-only)
├── assets/unitree_go1/          Go1 model from MuJoCo Menagerie (unchanged, license kept)
├── running/                     Run R: model, settings, evaluation, videos
├── leap/                        the scripted leap (teacher): code, evaluation, videos
├── scripts/                     record_leap_demos, train_leap_clone, eval_leap_policy, eval_leap_chain,
│                                check_running_drift, check_leap_env, make_leap_media, make_leap_plots, make_final_tables, check_env
├── models/                      Run R, leap networks (L1-L5, F1-F3, seed runs); each needs its ..._vecnormalize_final.pkl
├── results/                     RUNLOG.md (every run), per-run settings, logs, evaluation JSON
├── media/                       videos and images used in this README
└── docs/                        SETUP, ROADMAP, BASELINE_RESULTS, LEAP_LEARNING, RESULTS_FINAL
```

## Quick start

Full instructions: [docs/SETUP.md](docs/SETUP.md). Short version (Ubuntu 22.04 / WSL2, CPU only, Python 3.12):

```bash
uv venv --seed --python 3.12 .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export MUJOCO_GL=egl
python scripts/check_env.py           # health check incl. the Run R baseline (+1.359 m/s, 0 falls)
```

Reproduce the leap results (run from the repository root; the recorded demo data is git-ignored, so rebuild it first):

```bash
python scripts/record_leap_demos.py --mode record                             # step A, writes data/leap_demos/ (see --help)
python scripts/train_leap_clone.py --name leap_clone_L2 --epochs 200          # step B, about 3.5 min
python scripts/eval_leap_policy.py --name leap_rl_L4_20261206-220815 --sets T --episodes 100 --label test   # final test
python scripts/eval_leap_chain.py --name leap_rl_L4_20261206-220815 --episodes 100                          # run - leap - run
python scripts/make_final_tables.py                                           # tables and figures from the result files
```

The RL commands (L3, L4) are in [results/RUNLOG.md](results/RUNLOG.md). A run takes 2 to 25 minutes on CPU with 8 environments.

## Docs

| File | What |
|---|---|
| [docs/LEAP_LEARNING.md](docs/LEAP_LEARNING.md) | the story of how the leap was learned, with plots and limits |
| [docs/RESULTS_FINAL.md](docs/RESULTS_FINAL.md) | final test set, training-seed check and ablation tables (generated from result files) |
| [results/RUNLOG.md](results/RUNLOG.md) | every run: settings, commands, numbers, verdicts |
| [docs/BASELINE_RESULTS.md](docs/BASELINE_RESULTS.md) | Run R and the scripted leap, the starting point |
| [docs/ROADMAP.md](docs/ROADMAP.md) | the original plan (steps A-D) |
| [docs/SETUP.md](docs/SETUP.md) | installation |

## Acknowledgements

- Original group project (Robot Autonomy 2026, group 01): Md Shariq Jamil, Ishwarya Mohan, Sriharinesh Sureshkumar,
  Md Iesa Ali Ahmed, Hrick Bose, Vekariya Viraj Parbatbhai. This repo keeps the environment, the running policy (Run R) and the scripted leap.
- Go1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Unitree Robotics, BSD-3-Clause; license kept in `assets/unitree_go1/LICENSE`).
- [MuJoCo](https://mujoco.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [Gymnasium](https://gymnasium.farama.org).
- Reward terms follow the ideas of legged_gym.

License: TODO (not chosen yet).
