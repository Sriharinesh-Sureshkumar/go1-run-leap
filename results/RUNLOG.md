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
