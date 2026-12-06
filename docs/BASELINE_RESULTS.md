# Baseline results (what we start from)

All numbers below were copied from files in this repo. Nothing here was re-measured by hand.
Setup of every evaluation: 20 episodes of 20 s, seed 0, deterministic actions.

## 1. Run R: the running policy

Source: `running/README.md` (results table), `running/eval/ppo_flat_terrain_20261204-201155_final_n20.json`,
`..._final_gait_n20.json`, `..._final_heading_n20.json`.

| Measure | Value | File |
|---|---|---|
| Falls | 0 of 20 | `..._final_n20.json` (`fall_rate` 0.0) |
| Mean forward speed | +1.359 m/s (commands 1.0 to 2.0 m/s) | `..._final_n20.json` (`forward_velocity` 1.3587) |
| Mean return | 2726.46 | `..._final_n20.json` |
| Trot timing score (0 to 1) | 0.980 | `running/README.md` |
| Both diagonal leg pairs in step | 82.7 % of the time | `..._gait_n20.json` (`both_diagonal_pairs_agree_pct` 82.66) |
| Mean / biggest heading change over 20 s | 1.7 deg / 1.9 deg | `..._heading_n20.json` |
| Mean sideways drift over 20 s | 0.42 m | `..._heading_n20.json` |
| Wobble per gait cycle | 0.73 deg | `..._heading_n20.json` |
| Trunk height / roll | 0.287 m / +3.25 deg | `running/README.md` |

The sideways drift of earlier runs (Run N: mean heading change 11 deg) was fixed with a **heading command**:
the turning-rate command is set to -0.5 x heading error (limit 1 rad/s), and in training the target
heading was moved by up to +/-30 deg at each reset (practice turns).

Policy and settings: 50 observation values (including a gait clock with a 0.35 s cycle), 12 actions =
standing pose + 0.25 rad x action, PD control, physics 250 Hz (0.004 s), policy 50 Hz (0.02 s).
Details: `running/config.yaml`, `running/README.md` ("How it works").

## 2. The scripted leap (hand-written, NOT learned)

Source: `leap/README.md`, `leap/eval/ppo_flat_terrain_20261204-201155_final_scripted_leap_n20.json`, `leap/scripted_leap.py`.

Run R runs. At 5.0 s the script waits for a good point in the trot cycle (gait-clock phase within 0.06 of 0.143
or 0.6, so the leap starts at 5.1 s), replaces the policy with a fixed pattern for all four legs, then hands
control back to Run R.

| Stage | Thigh | Calf | Time |
|---|---|---|---|
| Crouch | +1 | -1 | 0.16 s (8 control steps) |
| Push | -0.5 | +1 | 0.16 s (8 steps) |
| Land and hold | 0 | -0.5 | 1.0 s (50 steps) |

(Values are offsets from the standing pose, times 0.25 rad; hips stay straight.)

| Measure | Value |
|---|---|
| Successful leaps (at least 0.2 s with no part of the robot touching the floor, no fall in the episode) | 20 of 20 |
| Falls | 0 |
| Time in the air | 0.283 s mean (0.26 to 0.30 s) |
| Trunk rise | 0.144 m mean |
| Forward distance while in the air | 0.022 m mean (almost straight up) |
| Speed before / 1 to 2 s after the hand-back | 1.377 / 1.364 m/s |
| Trot score before / after | 0.978 / 0.978 |

**Success depends on where the robot is in its trot cycle when the leap starts.** Over one 0.35 s cycle
(40 episodes per start point) the pattern succeeded 40 of 40 times in two windows (phases 0.09 to 0.20 and
0.51 to 0.69, one per diagonal leg pair) and only 12 to 16 of 40 at the worst point
(`leap/README.md`, "How the pattern was found").

This is the **target behaviour** for the imitation step in `docs/ROADMAP.md`.

## 3. What did not work in the old project (so we do not repeat it)

Source: `results/SETTINGS_CHANGES.md`, `leap/README.md`.

- Runs S and T tried to learn a leap from the running policy with a leap command input. Neither learned to leap.
- A harder push reached about 0.16 m forward in the air but made the robot tip over more often.

## 4. Where everything is

| What | Path |
|---|---|
| Run R policy + normalization stats (both needed) | `running/model/` (identical copy of the .zip in `models/`) |
| Settings of every run | `results/<run_id>/config.yaml` (`evaluate.py` reads the run's config from here) |
| Run L to R training commands, and failed runs | `results/SETTINGS_CHANGES.md` |
| Index of all runs | `results/runs_index.csv` |
