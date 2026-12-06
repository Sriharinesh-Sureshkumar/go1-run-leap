# Leap: a timed jump while running

The Go1 runs with the final running policy (Run R, see `../running/`). At a set time a fixed crouch-and-push pattern takes over, the robot jumps with all four feet off the ground, lands, and Run R takes over again and keeps running. This folder holds the leap code, its results and its video.

**This leap is hand-made, not learned.** PPO learned the running; the timer and the leap pattern are fixed. They were tuned with read-only searches in simulation.

## What is in this folder

| File | What it is |
|---|---|
| `scripted_leap.py` | The code: runs Run R, adds the timed leap, measures every leap, can record a video |
| `eval/..._final_scripted_leap_n20.json` | 20-episode result with per-episode numbers |
| `videos/timed_leap_0.25x.mp4` | Video, 0.25× slow motion, first 10 s of the first 3 episodes (leap at 5.1 s) |
| `videos/timed_leap_preview.gif` | Preview, half speed, 1.33 m/s command (red bar = whole robot in the air) |
| `videos/timed_leap_fast_preview.gif` | Preview, half speed, 1.86 m/s command |

It uses Run R's model from `../running/model/` and the shared code in `src/` (`envs/quadruped_env.py` for the robot and `evaluate.py` for loading and video recording).

## How the leap works

1. Run R runs until the set time (default 5.0 s).
2. The script then waits for a good point in the trot cycle: the gait-clock phase within 0.06 of 0.143 or 0.6. That is a wait of 0–0.2 s; with the default time the leap starts at 5.1 s.
3. A fixed pattern replaces the policy, the same for all four legs (hips straight; values are offsets from the standing pose, times 0.25 rad):

| Stage | Thigh | Calf | Time |
|---|---|---|---|
| Crouch | +1 | −1 | 0.16 s (8 control steps) |
| Push | −0.5 | +1 | 0.16 s (8 steps) |
| Land and hold | 0 | −0.5 (knees a little bent) | 1.0 s (50 steps) |

4. Run R takes over again.

## Results (20 episodes, seed 0, commands 1.0–1.9 m/s, leap at 5.1 s)

| Measure | Value |
|---|---|
| Successful leaps (at least 0.2 s with no part of the robot touching the floor, and no fall in the whole episode) | **20 of 20 (100 %)** |
| Falls | 0 |
| Time in the air | 0.283 s on average (0.26–0.30 s) |
| Trunk rise | 0.144 m on average |
| Uprightness during the leap (1 = upright) | never below 0.951 |
| Forward distance while in the air | 0.022 m on average (−0.02 to +0.11 m) |
| Speed before → 1–2 s after Run R takes over | 1.377 → 1.364 m/s |
| Trot score before → after | 0.978 → 0.978 |

On 20 other episodes (seeds 40–59, never used for tuning), with the leap at 4.0, 5.0, 6.0 and 7.5 s, it also succeeded 100 of 100 times with no falls.

**Limitation:** the jump is mostly upward. The crouch slows the robot first, so it moves only a few centimetres forward while in the air (up to 0.11 m at the fastest commands). A harder push went about 0.16 m but made the robot tip over more often.

## How the pattern was found

All searches were read-only, started from Run R running, and changed no model.
1. A first search over simple crouch-and-push patterns found that the robot can stay in the air for about 0.3 s with the joint range Run R uses.
2. Started exactly at 5.0 s, that pattern succeeded in 80 % of episodes. The 4 falls were all at fast commands (1.66–1.91 m/s): the robot landed with too much forward speed and tipped over.
3. A search over 180 push and landing poses: a softer push and bent knees on landing did best (18 of 20).
4. **Success depends on where the robot is in its trot cycle when the leap starts.** Over all start points of one 0.35 s cycle (40 episodes each), the chosen pattern succeeded 40 of 40 times in two windows (phases 0.09–0.20 and 0.51–0.69, one for each diagonal leg pair), and only 12–16 of 40 times at the worst point. So the script waits for one of these windows.

Full details and all numbers: `results/SETTINGS_CHANGES.md`, section "Timed scripted leap".

## How to run it

From the repository root, with the virtual environment active:

```bash
export MUJOCO_GL=egl
python leap/scripted_leap.py --episodes 20 --leap-time 5.0
```

Add `--record` to save a 0.25× video of the first 3 episodes in `media/videos/ppo_flat_terrain_20261204-201155/`, and `--tag <name>` to name the output. Results go to `results/ppo_flat_terrain_20261204-201155/eval/`. All pattern values can be changed (`--crouch`, `--push`, `--hold`, `--crouch-steps`, `--push-steps`, `--hold-steps`, `--phase-centers`, `--phase-width`; `--phase-width 0` starts exactly at `--leap-time`). Run `python leap/scripted_leap.py --help` for the full list.
