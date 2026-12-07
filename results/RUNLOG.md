# Run log: learned leap (runs L1, L2, ...)

One entry per run: settings, command, numbers (with the file they came from), and the owner's verdict.
Old runs (E to T) are in `results/runs_index.csv` and `results/SETTINGS_CHANGES.md`.
Honest wording: "learned" here means "a neural network produced the leap". The leap is imitated from the
script (and later RL fine-tuned); the trigger and the leap clock are given from outside the network.

---

## L1: behaviour cloning of the scripted leap into Run R + leap clock (2026-12-06)

**What:** Run R's network with ONE extra input, the leap clock (0 = no leap, else (steps since trigger + 1) / 66),
added to the first layer of actor and critic with weights that start at exactly 0. Actor trained by supervised
learning (behaviour cloning) on `data/leap_demos/demos_v1.npz` (159,197 samples, 600 episodes, noise 0 / 0.05 / 0.10;
labels = clean expert action). Design: D2, combined network (Step B.1).

**Settings** (`results/leap_clone_L1/config.json`): start from `running/model/ppo_flat_terrain_20261204-201155_final.zip`;
Adam, lr 0.001, batch 512, 40 epochs, seed 0; loss = MSE of the action clipped to [-1, 1] vs the label; validation =
episodes with index % 5 == 0 (120 episodes); best-validation weights kept (epoch 40).

**Commands:**
```
python scripts/train_leap_clone.py --name leap_clone_L1        # about 30 s
python scripts/eval_leap_policy.py --name leap_clone_L1        # about 45 s
```
**Files:** `models/leap_clone_L1_final.zip`, `models/leap_clone_L1_vecnormalize_final.pkl`,
`results/leap_clone_L1/` (`train.log`, `train_log.csv`, `config.json`, `eval/E1.json`, `eval/E2.json`).

**Checks and numbers**
- Identity check (`train.log`): with the new weights at 0, the extended network gives exactly Run R's outputs
  (max |action difference| 0, max |value difference| 0 on 20,000 samples with random clock values).
- Validation loss (`train_log.csv`): 0.21325 at the start (= Run R) to 0.00387 at epoch 40. Crouch stage 1.46332 to
  0.09397 and still falling at epoch 40, so not converged.
- Simulator, 20 episodes per set, deterministic, same seeds and triggers for all three controllers
  (`results/leap_clone_L1/eval/E1.json`, `E2.json`). E1 = baseline set (seeds 0-19, phase 0.571). E2 = held-out set
  (seeds 2000-2019, random trigger phases in the valid windows).

| Set | Controller | Success | Falls | Airborne (s) | Trunk rise (m) | Forward (m) | Lowest upright | Speed after (m/s) |
|---|---|---|---|---|---|---|---|---|
| E1 | script | 20/20 | 0 | 0.283 | 0.144 | 0.022 | 0.951 | 1.364 |
| E1 | L1 chained | 20/20 | 0 | 0.294 | 0.149 | 0.049 | 0.942 | 1.378 |
| E1 | L1 combined | 20/20 | 0 | 0.294 | 0.149 | 0.053 | 0.946 | 1.38 |
| E2 | script | 20/20 | 0 | 0.307 | 0.157 | 0.076 | 0.941 | 1.415 |
| E2 | L1 chained | 14/20 | 2 | 0.234 | 0.123 | 0.063 | 0.446 | 1.363 |
| E2 | L1 combined | 14/20 | 2 | 0.244 | 0.126 | 0.067 | 0.479 | 1.373 |

Criteria (B.1 proposal): all four met on E1 (chained and combined). On E2 criteria 1, 2 and 3 FAIL for both modes
(criterion 4, no fall after the script ends, passes: both falls were during the leap).

**Why E2 fails (measured):**
- All 6 failed E2 episodes have trigger phase 0.143 to 0.171 (first valid window); every episode at 0.514 to 0.686
  works, including 0.571 (the baseline's phase), which is why E1 passes.
- The network's crouch error is almost all in the FIRST crouch step (clock = 0.0152): mean squared error 0.637 there
  vs about 0.001 for steps 1 to 6. At that step it outputs about +0.35 / -0.38 (thigh / calf) instead of +1 / -1.
- One-off diagnostic (not a saved script): E2, combined mode, with ONLY the first crouch step replaced by the
  script's pose: 20/20 success, 0 falls, 0.307 s airborne, 0.158 m rise, lowest upright 0.932. So the weak first
  step causes the failures.
- Likely reason (plausible, not proven): the network must switch from "run" to "crouch" on a clock change of only
  0.015, and 40 epochs were not enough (crouch loss still falling).

**Verdict (owner):** not good enough on E2. Chose Option 1 (train longer, 200 epochs) for the next run: L2.

---

## L2: L1 recipe, trained longer (200 epochs) (2026-12-06)

**What:** identical to L1 (same network, same data `data/leap_demos/demos_v1.npz`, same loss, same validation split,
same seed) except 200 epochs instead of 40. Reason: L1's crouch loss was still falling when it stopped, and its
failures came from a weak first crouch step. No other change.

**Settings** (`results/leap_clone_L2/config.json`): Adam, lr 0.001, batch 512, 200 epochs, seed 0, best-validation
weights kept (epoch 194).

**Commands:**
```
python scripts/train_leap_clone.py --name leap_clone_L2 --epochs 200      # about 3.5 minutes
python scripts/eval_leap_policy.py --name leap_clone_L2                    # about 45 s
```
**Files:** `models/leap_clone_L2_final.zip`, `models/leap_clone_L2_vecnormalize_final.pkl`,
`results/leap_clone_L2/` (`train.log`, `train_log.csv`, `config.json`, `eval/E1.json`, `eval/E2.json`).

**Checks and numbers**
- Identity check (`train.log`): extended network equals Run R before training (max difference 0, actor and critic).
- Validation loss (`config.json`, `train_log.csv`): L1 0.00387 to L2 0.00064 (best epoch 194). Crouch stage:
  L1 0.09397 to L2 0.01008.
- Simulator, same sets and protocol as L1 (`results/leap_clone_L2/eval/E1.json`, `E2.json`):

| Set | Controller | Success | Falls | Airborne (s) | Trunk rise (m) | Forward (m) | Lowest upright | Speed after (m/s) |
|---|---|---|---|---|---|---|---|---|
| E1 | script | 20/20 | 0 | 0.283 | 0.144 | 0.022 | 0.951 | 1.364 |
| E1 | L2 chained | 20/20 | 0 | 0.278 | 0.145 | 0.022 | 0.945 | 1.355 |
| E1 | L2 combined | 20/20 | 0 | 0.278 | 0.145 | 0.023 | 0.942 | 1.348 |
| E2 | script | 20/20 | 0 | 0.307 | 0.157 | 0.076 | 0.941 | 1.415 |
| E2 | L2 chained | 20/20 | 0 | 0.307 | 0.157 | 0.075 | 0.940 | 1.413 |
| E2 | L2 combined | 20/20 | 0 | 0.307 | 0.157 | 0.077 | 0.944 | 1.414 |

**Criteria (B.1 proposal):** all four met on E1 and E2, in chained and combined mode (`eval_leap_policy.py` prints
"ALL CRITERIA MET: True").

**What this does and does not show:**
- A neural network (Run R's network plus the leap-clock input) now produces the leap, copying the script's
  motion; in this step it matches the script, it does not beat it. Beating it is the RL step (C).
- The trigger (when to start) and the leap clock still come from outside the network.
- Evaluated without action noise, 20 episodes per set, one trained network (seed 0). Robustness to noise and other
  seeds is not tested yet.

**Verdict (owner):** accepted. Moving on to Step C (RL fine-tune).

---

## Step C.0: size of the leap rewards (measurement, no training) (2026-12-06)

**What:** L2 rolled in the RL env (`configs/leap_rl_config.yaml`: leap in every episode, trigger in the valid
phase windows, 500-step episodes) with the three leap weights set to 1.0, so the logged values are raw. 20 episodes,
seeds 3000-3019 (never used in recording or evaluation). Control = the same network with the clock forced to 0 (it
just keeps running through the same window). Command: `python scripts/measure_leap_rewards.py --name leap_clone_L2`.
Numbers: `results/leap_clone_L2/reward_sizes.json`.

| Mean over 20 episodes | L2 leaping | Control (running) |
|---|---|---|
| Falls | 0 | 0 |
| leap_flight (airborne steps in the 66-step window) | 17.05 | 1.10 (trot gaps) |
| leap_height (sum of metres above 0.30) | 1.605 | 0 |
| leap_landing (paid once) | 1.0 | 0 |
| tracking_lin_vel summed over the window | 6.57 | 64.09 |
| all other terms summed over the window | 17.40 | 78.27 |
| episode reward (leap weights = 1) | 1071.64 | 1145.97 |

**Findings**
- A leaping robot earns less ordinary reward than a running one: the script's 1 s hold slows it. Opportunity cost of
  leaping = 1145.97 - (1071.64 - 19.66 leap terms) = 93.99 per episode. A leap bonus below that makes PPO prefer not
  leaping (the old S/T weights 2 / 10 / 20 give 70.2, so net -23.8).
- Candidate weights (flight / height / landing), bonus and net vs not leaping: 5 / 20 / 20 gives 137.4 (+43.4);
  10 / 20 / 20 gives 222.6 (+128.6).
- `leap_flight` counts ALL airborne steps in the window, including landing bounces: 17.05 steps (0.341 s) vs the
  longest single airborne stretch of about 0.307 s used as the success measure. A repeated hop could raise it, so
  every RL run is checked on the longest stretch (eval_leap_policy.py) and for falls.

**Code added for Step C (default off, Run R unchanged):** `leap_clock` and `leap_phase_windows` in
`src/envs/quadruped_env.py`; `algorithm.freeze_actor_steps` and `algorithm.fix_last_input_stats` in `src/train.py`;
`configs/leap_rl_config.yaml`; `scripts/check_leap_env.py` (4/4 checks pass); `scripts/check_env.py` still 5/5
(Run R +1.359 m/s, 0 falls). Smoke run (32,768 steps, actor frozen): actor weights identical to L2 (max difference
0), only the critic changed, clock statistics stayed at mean 0 / variance 1.

---

## L3: critic warm-up, actor frozen (2026-12-06) - run id `leap_rl_L3_20261206-220200`

**What:** first RL run. Starts from L2 (`--init-from models/leap_clone_L2_final.zip`: actor, critic, action noise).
The actor, action noise and (via `fix_last_input_stats`) the clock's normalization are held fixed; only the critic
learns, so it can learn the leap rewards before the actor is allowed to change. Env: `configs/leap_rl_config.yaml`
(leap in every episode, trigger in the valid phase windows at 3-6 s, 500-step episodes), leap weights
flight / height / landing = 5 / 20 / 20 (owner's choice after the Step C.0 measurement).

**Command:**
```
python src/train.py --config configs/leap_rl_config.yaml --init-from models/leap_clone_L2_final.zip \
  --set experiment_name=leap_rl_L3 --set algorithm.freeze_actor_steps=100000000 --timesteps 300000 --save-every 100000
python scripts/eval_leap_policy.py --name leap_rl_L3_20261206-220200
```
**Files:** `models/leap_rl_L3_20261206-220200_final.zip` and `_vecnormalize_final.pkl` (plus 100k / 200k / 300k checkpoints),
`results/leap_rl_L3_20261206-220200/` (config.yaml, progress.csv, reward_curve.png, summary.json, eval/E1.json, E2.json).

**Numbers**
- 311,296 steps in 1.7 minutes (about 3,000 steps/s, faster than my earlier estimate of 3-5 minutes).
- Critic (`progress.csv`): explained variance 0.898 at 65k steps, 0.92-0.93 afterwards; value loss about 0.012; approx_kl 0.
- Actor weights, action noise: identical to L2 (max |difference| 0.0). Critic changed (max 0.094).
- Mean raw episode reward about 1106 and mean episode length 489 of 500 under the stochastic policy: some training
  episodes end early (falls under exploration noise); watch this in L4.
- Evaluation vs script (`eval/E1.json`, `E2.json`), L3 combined: E1 20/20, 0 falls, 0.278 s, 0.145 m, 0.022 m forward;
  E2 20/20, 0 falls, 0.306 s, 0.157 m, 0.075 m forward. All four criteria met. Chained E2: 0.307 s, 0.156 m, 0.072 m.
- These differ from L2's by at most 0.003 in single cells (L2 E2 combined: 0.307 s, 0.157 m, 0.077 m). Cause (tested): the
  VecNormalize statistics of the first 50 inputs kept updating (mean up to 0.04 std, std up to 27 %). L2's actor weights with
  L3's statistics reproduce L3's E2 numbers exactly (0.306 s, 0.157 m, 0.075 m); L2's weights with L2's statistics give 0.307 / 0.157 / 0.077.

**Verdict (owner):** pending.

---

## L4: RL fine-tune, actor unfrozen (2026-12-06) - run id `leap_rl_L4_20261206-220815`

**What:** from L3 (L2's actor, warmed critic), actor and action noise now learn. Same env and leap weights as L3
(flight / height / landing 5 / 20 / 20, leap in every episode, trigger in the valid windows). Learning rate 3e-5
(Run R used 3e-4), target_kl 0.02, 1M steps, 8 envs, checkpoint every 100k steps.

**Command:**
```
python src/train.py --config configs/leap_rl_config.yaml --init-from models/leap_rl_L3_20261206-220200_final.zip \
  --set experiment_name=leap_rl_L4 --set algorithm.learning_rate=0.00003 --timesteps 1000000 --save-every 100000
python scripts/eval_leap_policy.py --name leap_rl_L4_20261206-220815 [--tag <steps>_steps --sets E2 --modes combined]
python scripts/eval_leap_policy.py --name leap_rl_L4_20261206-220815 --sets E2 --episodes 100 --modes combined --label n100
```
**Files:** `models/leap_rl_L4_20261206-220815_final.zip` (+ `_vecnormalize_final.pkl` and checkpoints every 100k steps),
`results/leap_rl_L4_20261206-220815/` (config.yaml, progress.csv, reward_curve.png, summary.json, eval/).

**Training** (`progress.csv`): 1,015,808 steps in 5.6 minutes. approx_kl about 0.01 per update, explained variance
0.925-0.94, action noise std 0.226 to 0.225 (it hardly moved), mean raw episode reward 1111 to 1120 (final), mean
episode length 487-500 (final 494.5, so fewer early ends than L3's 489).

**Checkpoints on E2** (20 episodes, same seeds and triggers as the script; combined mode; script: 20/20, 0.307 s, 0.157 m, 0.076 m):
every checkpoint from 100k to 1M steps had 20/20 success and 0 falls; airborne 0.303-0.308 s, rise 0.157-0.160 m,
forward 0.071-0.077 m; at 1M steps 0.308 s, 0.160 m, 0.077 m, lowest upright 0.949 (`eval/E2_<steps>_steps.json`).

**Final model vs script** (20 episodes each, `eval/E1.json`, `E2.json`; all four criteria met in both modes):

| Set | Controller | Success | Falls | Airborne | Trunk rise | Forward | Lowest upright | Speed before / after |
|---|---|---|---|---|---|---|---|---|
| E1 | script | 20/20 | 0 | 0.283 s | 0.144 m | 0.022 m | 0.951 | 1.377 / 1.364 |
| E1 | L4 chained | 20/20 | 0 | 0.287 s | 0.150 m | 0.028 m | 0.973 | 1.377 / 1.375 |
| E1 | L4 combined | 20/20 | 0 | 0.290 s | 0.152 m | 0.034 m | 0.974 | 1.391 / 1.392 |
| E2 | script | 20/20 | 0 | 0.307 s | 0.157 m | 0.076 m | 0.941 | 1.429 / 1.415 |
| E2 | L4 chained | 20/20 | 0 | 0.305 s | 0.159 m | 0.072 m | 0.941 | 1.429 / 1.415 |
| E2 | L4 combined | 20/20 | 0 | 0.308 s | 0.160 m | 0.077 m | 0.948 | 1.437 / 1.424 |

**Larger test: E2 with 100 paired episodes** (seeds 2000-2099, `eval/E2_n100.json`; L2's is in
`results/leap_clone_L2/eval/E2_n100.json`). Paired differences, mean (95 % confidence interval), episodes better / equal / worse:

| | Airborne (s) | Trunk rise (m) | Forward (m) | Lowest upright |
|---|---|---|---|---|
| L4 minus script | +0.0002 (-0.0024 to +0.0028), 22/57/21 | **+0.0025 (+0.0012 to +0.0037), 80/2/18** | -0.0009 (-0.0041 to +0.0023), 50/2/48 | +0.0094 (+0.0019 to +0.0169), 49/15/36 |
| L4 minus L2 | +0.0016 (-0.0010 to +0.0042), 24/59/17 | **+0.0027 (+0.0014 to +0.0039), 84/2/14** | -0.0006 (-0.0037 to +0.0026), 55/2/43 | +0.0076 (+0.0046 to +0.0105), 46/10/44 |
| L2 minus script | -0.0014 (-0.0029 to +0.0001), 4/85/11 | -0.0002 (-0.0004 to +0.0001), 28/40/32 | -0.0004 (-0.0011 to +0.0004), 46/14/40 | +0.0018 (-0.0044 to +0.0081), 32/32/36 |

Falls in the 100 episodes: script 1 (seed 2042, command 1.929 m/s, during the scripted part), L2 0, L4 0.

**What this shows, honestly:**
- Reliability held at every checkpoint (no falls on E1 or E2).
- L4 beats the script on trunk rise by a small amount: +0.0025 m (about 1.6 %), consistent across episodes (80 of 100
  better) but only 2.5 mm. Airborne time and forward distance are unchanged within the uncertainty.
- The RL moved the policy only a little (learning rate 3e-5, action noise unchanged). So the learned leap is, in
  practice, the script's leap with a very small height gain, not a different leap.
- Script 1 fall vs learners 0 in 100 is one episode, not enough to claim better reliability.

**Verdict (owner):** pending.

## L5 - stronger RL from L4 (`leap_rl_L5_20261206-223120`)

**Settings:** start from L4 final (`--init-from`), `configs/leap_rl_config.yaml`, learning rate 1e-4 (L4: 3e-5), 2,000,000 steps
(11.3 min), checkpoint every 200k, clock statistics fixed, same reward (leap_flight 5 / leap_height 20 / leap_landing 20).
Final ep_rew_mean 1127.7, ep_len_mean 490.6, action noise std 0.226 -> 0.220.

**Checkpoints (E2, 20 episodes, combined mode):** every checkpoint 20/20, 0 falls. Trunk rise grew from 0.162 to 0.168 m, forward
from 0.073 to 0.092 m, speed after from 1.424 to 1.484 m/s; lowest upright fell to 0.899 at 2M. Final: E1 and E2 all four criteria met.

**100 paired E2 episodes (seeds 2000-2099), minus the script:**

| Mode | Airborne (s) | Trunk rise (m) | Forward (m) | Falls / 100 |
|---|---|---|---|---|
| combined (L5 everywhere) | +0.0012 (n.s.) | +0.0111 | +0.0104 | 0 (script 1) |
| chained (Run R outside the leap) | +0.0010 (-0.0020 to +0.0040) | +0.0114 (+0.0095 to +0.0132), 85/0/15 | -0.0054 (-0.0085 to -0.0024), 37/4/59 | 2 (script 1, L4 0) |

Chained, L5 minus L4: airborne +0.0036, rise +0.0097 (92/0/8), forward -0.0022, lowest upright -0.0110 (worse in 81 of 100).
Chained L4 minus script: rise +0.0016, forward -0.0032, 0 falls. Success (>= 0.2 s, no fall): script 99, L4 100, L5 98.
Worst lowest-upright in one episode: script 0.484, L4 0.764, L5 0.469.

**Running drift (`scripts/check_running_drift.py`, `results/running_drift.json`, clock = 0, no leap, 20 episodes):**
Run R 1.359 m/s, |error| 0.019, 0 falls, heading 1.66 deg; L2 1.363 / 0.018 / 0 / 1.68; L4 1.371 / 0.023 / 0 / 4.64;
**L5 1.438 / 0.079 / 0 / 14.05**. So L5's running got worse (faster than commanded, drifts sideways).

**What this shows, honestly:**
- Combined-mode gains are confounded: L5 also runs faster before the leap (1.50 vs 1.43 m/s on E2), which helps height and distance.
- The clean comparison (chained) shows a taller leap (+1.1 cm) but a shorter one forward (-5 mm), and a bit less safe (2 falls vs 0 for L4).
- L5 is a trade-off, not a clear improvement over L4. L4 is the safer, smaller gain.

**Verdict (owner):** pending.

## D1 - run -> leap -> run chain, L4 (`scripts/eval_leap_chain.py`)

**Settings:** model `leap_rl_L4_20261206-220815` (final), no training. 100 episodes, seeds 2000-2099, leap trigger at a random valid gait
phase 4.0-7.5 s, then 500 control steps (10 s) after the leap ends. Same seeds and triggers for script, chained and combined.
**Command:** `python scripts/eval_leap_chain.py --name leap_rl_L4_20261206-220815 --episodes 100`
**Output:** `results/leap_rl_L4_20261206-220815/eval/chain_final.json`, log `logs/D_chain_L4.log` (git-ignored).

| 100 episodes | script | L4 chained | L4 combined |
|---|---|---|---|
| Leaps OK (>= 0.2 s airborne, no fall) | 100 | 100 | 100 |
| Falls in the whole episode | 0 | 0 | 0 |
| **Minimum goal (leap + standing 10 s after)** | **100** | **100** | **100** |
| Lowest uprightness in the 10 s after (worst episode) | 0.914 | 0.981 | 0.978 |
| Speed, first 2 s after the leap / whole 10 s window (m/s) | 1.211 (2 s) / 1.413 (10 s) | 1.235 / 1.418 | 1.254 / 1.426 |
| Speed error vs command, 10 s window (m/s) | 0.059 | 0.054 | 0.048 |
| Heading change, end of leap to 10 s after (deg) | 6.68 | 4.70 | 4.09 |
| Trot timing score, 10 s window | 0.969 | 0.971 | 0.969 |

(Numbers are means over the 100 episodes except the worst-episode row; no confidence intervals computed for this table.)

**What this shows, honestly:**
- Minimum goal met by L4 in 100 of 100 episodes in both modes: it runs, leaps, lands and keeps running upright for 10 s.
- The run after the leap is as good as the script's: speed recovers to about the command, gait score the same, heading drift not larger (smaller in these means).
- L4 is not "better than the script" in any way that matters here; it matches it. The trigger and the clock still come from outside the network.

**Verdict (owner):** pending.

---

## E1 - showcase media, plots and docs (Step E, 2026-12-07)

**What:** no training. Side-by-side clip of the script and L4 (combined mode) on the same seed (2000) and the same
trigger step, window 1.5 s before to 4.5 s after the trigger, 0.25x, ffmpeg labels "scripted" and
"learned (imitation + RL)". Four plots whose numbers are read from results files. `docs/LEAP_LEARNING.md`, README,
ROADMAP and CLAUDE.md updated.
**Commands:** `python scripts/make_leap_media.py` (about 7 min of CPU rendering), `python scripts/make_leap_plots.py`.
**Numbers for the clip's episode** (`results/leap_rl_L4_20261206-220815/media_traces.json`): script 0.30 s airborne,
0.150 m rise; learned 0.30 s, 0.156 m; no falls; shadow renderer mismatches 0 for both. One episode is an example, not a result.
**Files:** `media/videos/leap_scripted_vs_learned_0.25x.mp4` (2.8 MB), `media/videos/leap_scripted_vs_learned.gif`
(first version 9.0 MB at 8 fps looked jerky; replaced on 2026-12-07 by a trimmed 9 s version around the leap: 25 fps, 680 px wide, 56 colours, 8.2 MB; then re-rendered with a blue frame for the script, an orange frame for the learned network and a dark gap with "vs" between them: mp4 2.8 MB, GIF 7.0 MB; same episode numbers as before), `media/images/leap_*.png` (4 plots).
**Checks:** largest tracked-size files: 10.5 MB (`running/videos/run_R_running_0.25x.mp4`), nothing over 50 MB; scan for
secrets, e-mail, roll numbers and links to the old repo found nothing; `scripts/check_env.py --quick` 3/3 pass.

**Verdict (owner):** pending.

---

## F1 - flag-only imitation: a one-step "leap now" pulse instead of the clock (2026-12-07)

**What:** same as L2 (Run R's network + ONE extra input with zero-start weights, same data `demos_v1.npz`, same loss,
same split, same seed, 200 epochs) but the extra input is a **pulse**: 1.0 on the first leap step only, 0 on all other steps
(owner's choice B2). The network gets no progress counter, so it has to tell crouch / push / landing apart from its own joint
positions and velocities. I had said beforehand that this would "almost certainly" fail; it did not.
**Command:** `python scripts/train_leap_clone.py --name leap_flag_F1 --epochs 200 --input-mode pulse` (161 s), then
`python scripts/eval_leap_policy.py --name leap_flag_F1`. Added `--input-mode` to `train_leap_clone.py` and `leap_input()`;
`eval_leap_policy.py` reads `input_mode` from `results/<name>/config.json` (old clock models: default clock, unchanged).
**Files:** `models/leap_flag_F1_final.zip`, `models/leap_flag_F1_vecnormalize_final.pkl`, `results/leap_flag_F1/`
(`config.json`, `train_log.csv`, `eval/E1.json`, `eval/E2.json`, `eval/E2_n100.json`, `eval/chain_final.json`).

**Numbers** (validation loss best epoch 153: 0.00170 vs L2 0.00064; crouch 0.00791 vs L2 0.01008).
Simulator, 20 episodes per set (`eval/E1.json`, `E2.json`): **all four criteria met** on E1 and E2, chained and combined
(E1 0.280 s / 0.144 m, E2 combined 0.303 s / 0.156 m vs script 0.307 s / 0.157 m).

100 paired E2 episodes (`eval/E2_n100.json`), F1 combined minus script (95 % CI, episodes better/equal/worse):
airborne -0.0038 s (-0.0055 to -0.0021), 2/77/21; rise -0.0019 m (-0.0028 to -0.0009), 14/27/59;
forward -0.0030 m (-0.0046 to -0.0014), 29/13/58. F1 minus L2: rise -0.0017 m, forward -0.0026 m, airborne -0.0024 s (all small, all worse).
Falls in 100: script 1 (seed 2042, during the scripted part), F1 1 (the same seed 2042, command 1.929 m/s, after the leap, chained and combined).

Run -> leap -> run, 100 episodes, 10 s after (`eval/chain_final.json`): minimum goal 100/100 for script, chained and combined;
heading change 6.68 / 7.17 / 7.27 deg; speed error 0.059 / 0.057 / 0.070 m/s; worst lowest-uprightness 0.914 / 0.920 / 0.913.

Running with no leap (`results/running_drift.json`): F1 1.322 m/s, |error| 0.056, 0/20 falls, heading 1.52 deg
(Run R 1.359 / 0.019 / 1.66 deg; L2 1.363 / 0.018 / 1.68 deg). Its running is a little slower and less accurate than Run R's.

**What this shows, honestly:**
- A one-step "leap now" signal is enough for imitation: the network finds the stage of the leap from its own state.
  It matches the script (all criteria met), but a hair worse than the clock version (about 2 mm lower, 3 mm shorter).
- It is closer to a "command" than the clock: the trigger is still given from outside (one step), nothing else is.
- Not tested: why it works (likely the crouched poses are easy to tell apart from running; not proven), other seeds, noise.
- Not RL fine-tuned yet.

**Verdict (owner):** pending.

---

## F2 / F3 - RL fine-tune of the flag-only network F1 (2026-12-07) - run ids `leap_flag_F2_20261207-091431`, `leap_flag_F3_20261207-091632`

**What:** the L3 / L4 recipe applied to F1 (A2). New env option `leap_pulse` (the leap input is 1.0 on the first leap step only;
default off) and `configs/leap_flag_rl_config.yaml` (same as `leap_rl_config.yaml` otherwise: leap weights 5 / 20 / 20, 500-step
episodes, leap in every episode). `scripts/check_leap_env.py` check (5): pulse values correct (0 wrong in 40 episodes) and F1 with the
env's pulse reproduces its stored E2 leaps (20/20); all 5 checks pass; `check_env.py --quick` 3/3.
**Commands:**
```
python src/train.py --config configs/leap_flag_rl_config.yaml --init-from models/leap_flag_F1_final.zip \
  --set experiment_name=leap_flag_F2 --set algorithm.freeze_actor_steps=100000000 --timesteps 300000 --save-every 100000
python src/train.py --config configs/leap_flag_rl_config.yaml --init-from models/leap_flag_F2_20261207-091431_final.zip \
  --set experiment_name=leap_flag_F3 --set algorithm.learning_rate=0.00003 --timesteps 1000000 --save-every 100000
```
F2 = critic warm-up, actor frozen (300k steps, explained variance 0.921, final ep_rew_mean 1077.966; actor weights identical to F1,
max difference 0.0). F3 = actor unfrozen, learning rate 3e-5, 1M steps (final ep_rew_mean 1132.994, ep_len_mean 484.4 of 500,
so some training episodes still ended early).

**Evaluation bug found and fixed (mine):** the first evaluation of F2 / F3 showed a collapse (F2 E1 success 2/20). Cause:
`load_learner` took the input mode from `results/<name>/config.json`, which RL runs do not have (they save `config.yaml`), so the
network got the clock instead of the pulse. F2's weights with the right input gave exactly F1's numbers. Fixed in
`scripts/eval_leap_policy.py` (reads `leap_pulse` from `config.yaml`); every F2 / F3 number below comes from after the fix.
While cleaning up I also deleted F1's `eval/*.json` by mistake (a too wide glob); I regenerated them with the same commands
(deterministic; the F1 numbers reproduced).

**Numbers (after the fix)**
- F2, 20 episodes (`eval/E1.json`, `E2.json`): all criteria met, same as F1 (E2 combined 0.303 s / 0.155 m).
- F3, 20 episodes: all criteria met (E1 combined 0.281 s / 0.147 m; E2 combined 0.298 s / 0.154 m, lowest upright 0.861).
- F3 checkpoints (E2, combined, 20 episodes): every checkpoint 20/20, 0 falls; rise 0.153-0.156 m the whole time (F1 0.156), no trend;
  forward 0.069-0.074 m; speed after rose from 1.417 to 1.466 m/s; lowest upright fell from 0.936 to 0.863 after 800k.
- 100 paired E2 episodes (`eval/E2_n100.json`, `E2_n100chained.json`), F3 minus script (95 % CI): combined airborne -0.0090 s
  (-0.0119 to -0.0061), rise -0.0050 m (-0.0072 to -0.0029), forward -0.0030 m (n.s.); chained airborne -0.0084 s, rise -0.0037 m
  (-0.0051 to -0.0022), forward -0.0060 m (-0.0093 to -0.0027). F3 minus F1 (combined): airborne -0.0052 s, rise -0.0031 m (both worse), speed after +0.1018 m/s.
- Falls in 100 E2 episodes: script 1, F1 1, F3 combined 2 (seeds 2046, 2056, both after the leap), F3 chained 3.
- Run -> leap -> run, 100 episodes, 10 s after (`eval/chain_final.json`): minimum goal script 100, F3 chained 99, F3 combined 98
  (1 and 2 falls); worst lowest-uprightness 0.914 / 0.472 / 0.455; heading change 6.68 / 5.04 / 4.83 deg.
- Running with no leap (`results/running_drift.json`): F1 1.322 m/s, |error| 0.056, heading 1.52 deg; F2 same speed, heading 2.06 deg;
  F3 1.403 m/s, |error| 0.040, heading 3.01 deg (Run R 1.359 / 0.019 / 1.66 deg).

**What this shows, honestly:**
- RL did not improve the flag-only leap. The leap got slightly lower and shorter in the air, falls went up a little (F1 1 -> F3 2-3 in 100),
  and the network mostly learned to run faster after the leap (+0.10 m/s over F1). No checkpoint was better than F1 on rise.
- So the flag-only version is best as the imitation network F1; the clock version with RL (L4) stays the final model.
- Not tested: other RL settings (rewards, learning rates), several seeds.

**Verdict (owner):** pending (suggestion: leave item 8 here and continue with P1).

---

## P1 - final test set, seed check, ablation (2026-12-07)

**What:** no new method. (1) A **final test set T**: seeds 5000-5099, random trigger 4-10 s in the valid gait windows, never used for
recording (1000-1599), training, choosing a model (E1 0-19, E2 2000-2099) or the reward measurement (3000-3019). (2) The imitation recipe
retrained with training seeds 1 and 2 (clock: `leap_clone_L2_s1`, `_s2`; flag-only: `leap_flag_F1_s1`, `_s2`; 200 epochs, nothing else
changed). (3) Ablation table and clock-vs-flag figure, generated from files by `scripts/make_final_tables.py` into
`docs/RESULTS_FINAL.md`, `media/images/final_test_models.png`, `media/images/clock_vs_flag_seeds.png`.
**Commands:**
```
python scripts/eval_leap_policy.py --name <model> --sets T --episodes 100 --label test        # added set T; combined only for L5, F3 and the seed models
python scripts/train_leap_clone.py --name leap_clone_L2_s1 --epochs 200 --seed 1              # and _s2; flag: leap_flag_F1_s1/_s2 with --input-mode pulse
python scripts/check_running_drift.py leap_clone_L2   leap_flag_F1 leap_flag_F3_20261207-091632 leap_clone_L2_s1 leap_clone_L2_s2 leap_flag_F1_s1 leap_flag_F1_s2
python scripts/make_final_tables.py
```
(`$L4`, `$L5`, `$F3` = the run ids of L4, L5 and F3.) Files: `results/<model>/eval/T_test.json`, `results/running_drift.json` (now holds all models).

**Numbers** (all tables with intervals: `docs/RESULTS_FINAL.md`). Script on T: 100/100 leaps OK, 0 falls, 0.305 s airborne, 0.155 m rise.
Model minus script, trunk rise (95 % interval): L2 -0.0007 m (-0.0012 to -0.0001); **L4 combined +0.0031 m (+0.0021 to +0.0041)**, 100/100, 0 falls;
L4 chained +0.0018 m, 99/100 (1 fall: seed 5005, command 1.923 m/s, after the leap); L5 combined +0.0114 m (+0.0147 m forward, but see its running drift 14.05 deg);
F1 -0.0019 m; F3 -0.0059 m, 99/100. Airborne time and forward distance for L4: not different from the script (+0.0010 s, +0.0009 m, intervals include 0).
Seed check (imitation only, T, combined): all six networks 100/100 with 0 falls; rise minus script clock -0.0007 / +0.0002 / -0.0005 m, flag -0.0019 / -0.0015 / -0.0006 m;
forward clock -0.0009 / -0.0011 / -0.0006 m, flag -0.0040 / -0.0015 / -0.0016 m. Running with no leap: clock 1.353-1.363 m/s, flag 1.322-1.352 m/s (Run R 1.359).

**What this shows, honestly:**
- L4 was picked using E2; on seeds it never saw, it still beats the script on trunk rise by +0.0031 m (E2: +0.0025 m). Real, but 3 mm.
- Imitation alone is reproducible: three training seeds of each variant all match the script within 2 mm of rise, with no falls.
- Clock is a hair better than flag-only in all three seed pairs (about 1 mm in rise, up to 2.5 mm in forward distance), and its running stays closer to Run R. The flag-only network is a valid but slightly weaker option.
- L4 chained had 1 fall in 100 on fresh seeds (script 0), so "no falls" holds for the combined network, not for every mode; with 100 episodes this is not enough to rank them.
- Not tested: robustness (noise, pushes, friction), command and trigger sweeps, other RL seeds.

**Verdict (owner):** pending.

---

## E2 - final README and docs (2026-12-07)

**What:** no runs. `README.md` rewritten (summary, results at a glance, four mermaid diagrams: build pipeline, network and control loop,
leap timeline, evaluation protocol; plus a "what is learned and what is not" table; run history; limits; layout; quick start). `docs/LEAP_LEARNING.md`
updated with the flag-only variant, the final test and the seed check (the old line "flag-only was not tried" is gone), `docs/ROADMAP.md`
and `CLAUDE.md` updated. All numbers in the README come from `docs/RESULTS_FINAL.md`, `results/RUNLOG.md` and the eval JSON files.
Checks: no broken relative links, no secrets, largest file 10.5 MB. The mermaid diagrams were not rendered here (no renderer installed);
they follow GitHub's mermaid syntax and should be previewed on GitHub or in VS Code.

**Verdict (owner):** pending.
