# Settings changes

A record of every training setting we changed, starting from the first 1M-step baseline. Each tuning run has its exact command, what changed and why, and its results. Values come from each run's `results/<run_id>/config.yaml`, `progress.csv`, `summary.json` and `eval/*.json`. Anything we did not measure is marked "not measured".

How the numbers are measured:
- **Training metrics** come from the last PPO update of the run (Stable-Baselines3 logger). `ep_rew_mean` and `ep_len_mean` are averages over the last 100 training episodes, which use random action noise. An episode lasts at most 1000 steps (20 s).
- **Evaluation** uses `src/evaluate.py --checkpoint <file> --episodes 5 --seed 0`, with deterministic actions (no noise). "Length" is the average episode length in seconds, out of a maximum of 20 s.

Note on the records: in `summary.json`, `git_uncommitted_changes` is **unreliable for every run made before the fix in `src/train.py`** (the baseline, Run A and Run B). It was checked after the run had written its own results files, so it was always `true`. From the fix on, it is checked at the start of the run, before anything is written. `git_commit` was correct throughout.

---

## Baseline: `ppo_flat_terrain_20261202-192637`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000`
**Ran:** 1,015,808 steps in 1017.3 s (998 steps/s), git commit 74560b7

### Settings

| Group | Setting | Value |
|---|---|---|
| Env | robot | go1 |
| Env | max_episode_steps | 1000 (20 s) |
| Env | sim_dt / control_dt | 0.004 s (250 Hz) / 0.02 s (50 Hz) |
| Env | action_scale | 0.5 rad per unit |
| Env | reset_noise | 0.1 rad |
| Env | command ranges lin_vel_x / lin_vel_y / ang_vel_yaw | [0.0, 1.0] / [0.0, 0.0] / [0.0, 0.0] |
| Env | tracking_sigma | 0.25 |
| Env | only_positive_rewards | true |
| Reward | tracking_lin_vel | 1.0 |
| Reward | tracking_ang_vel | 0.5 |
| Reward | lin_vel_z | -2.0 |
| Reward | ang_vel_xy | -0.05 |
| Reward | orientation | -1.0 |
| Reward | torques | -0.0002 |
| Reward | action_rate | -0.01 |
| PPO | n_envs | 8 (SubprocVecEnv) |
| PPO | n_steps | 2048 per env (16,384 per update) |
| PPO | batch_size | 64 |
| PPO | n_epochs | 10 |
| PPO | learning_rate | 0.0003 |
| PPO | gamma | 0.99 |
| PPO | gae_lambda | 0.95 |
| PPO | clip_range | 0.2 |
| PPO | ent_coef | 0.0 |
| PPO | log_std_init | 0.0, so starting action std 1.0 (SB3 default; not yet in the config at the time) |
| PPO | target_kl | none (SB3 default; not yet in the config at the time) |
| PPO | network | [256, 256] for policy and value |
| Other | VecNormalize | on (observations and rewards) |
| Other | seed | 42 (env i seeded with 42 + i) |

### Results

Training, last update:

| ep_rew_mean | ep_len_mean | approx_kl | clip_fraction | action std |
|---|---|---|---|---|
| 0.219 | 99.6 steps | 0.284 | 0.720 | 0.898 |

Evaluation:

| Checkpoint | Avg return | Length | Forward velocity | Fall rate |
|---|---|---|---|---|
| 100k | 892.03 | 20.00 s | +0.001 m/s | 0 % |
| 500k | 21.54 | 13.41 s | +0.169 m/s | 60 % |
| 1M | 7.69 | 4.61 s | +0.281 m/s | 100 % |
| final | 3.30 | 5.05 s | +0.255 m/s | 100 % |

---

## Run A: smaller PPO updates, `ppo_flat_terrain_20261202-203823`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02`
**Ran:** 1,015,808 steps in 432.8 s (2347 steps/s), git commit e473404 with uncommitted `--set` support in `src/train.py`
**Compared with:** the baseline. Every other setting is identical, including seed 42.

### What changed

| Setting | Before | After | Reason |
|---|---|---|---|
| algorithm.batch_size | 64 | 2048 | Fewer, larger gradient steps per update. The baseline ended with approx_kl 0.284 and clip_fraction 0.720, so each update changed the policy too much. |
| algorithm.n_epochs | 10 | 5 | Half as many passes over each rollout, for the same reason |
| algorithm.target_kl | none | 0.02 | A safety limit: SB3 stops an update early if approx_kl exceeds 1.5 × 0.02 = 0.03. **It never triggered in this run** (all 5 epochs ran in every update). |

### Results

Training, last update:

| Run | ep_rew_mean | ep_len_mean | approx_kl | clip_fraction | action std |
|---|---|---|---|---|---|
| Baseline | 0.219 | 99.6 steps | 0.284 | 0.720 | 0.898 |
| Run A | 5.940 | 310.9 steps | 0.013 | 0.164 | 0.786 |

Evaluation:

| Checkpoint | Run | Avg return | Length | Forward velocity | Fall rate |
|---|---|---|---|---|---|
| 100k | Baseline | 892.03 | 20.00 s | +0.001 m/s | 0 % |
| 100k | Run A | 899.15 | 20.00 s | −0.000 m/s | 0 % |
| 500k | Baseline | 21.54 | 13.41 s | +0.169 m/s | 60 % |
| 500k | Run A | 782.73 | 16.16 s | +0.069 m/s | 20 % |
| 1M | Baseline | 7.69 | 4.61 s | +0.281 m/s | 100 % |
| 1M | Run A | 737.41 | 16.11 s | +0.088 m/s | 20 % |
| final | Baseline | 3.30 | 5.05 s | +0.255 m/s | 100 % |
| final | Run A | 592.72 | 12.73 s | +0.107 m/s | 40 % |

Per-episode values (in `eval/*.json`): at Run A's 1M checkpoint, 4 of 5 episodes lasted the full 20 s with mean forward velocity +0.01 m/s, against commanded 0.33–0.43 m/s. The one fall was the episode with the highest command (0.86 m/s), after 0.54 s. Whether the robot is walking or standing has not been checked by watching the videos ("not measured").

---

## Run B: sharper speed reward, `ppo_flat_terrain_20261202-211319`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.1`
**Ran:** 1,015,808 steps in 425.8 s (2386 steps/s), git commit c6805f1
**Compared with:** Run A. Its `config.yaml` differs from Run A's only in `env.tracking_sigma`; same seed 42.

### What changed

| Setting | Before (Run A) | After | Reason |
|---|---|---|---|
| env.tracking_sigma | 0.25 | 0.1 | Run A's deterministic policy mostly stood still. Standing at a 0.5 m/s command earned about 0.37 per step from speed tracking (exp(−0.5²/0.25)) with sigma 0.25, and would earn about 0.08 (exp(−0.5²/0.1)) with sigma 0.1. |

Run A's three PPO settings (batch_size 2048, n_epochs 5, target_kl 0.02) are kept. target_kl again never stopped an update (all 5 epochs ran in every update).

**Returns are not comparable across runs.** Sigma changes the reward scale, so Run B's returns can't be set directly beside Run A's or the baseline's. Compare forward velocity, length, fall rate and "stood still" counts instead. One extra evaluation (below) puts Run B's final model on Run A's reward scale.

### Results

Training, last update (Run B's ep_rew_mean uses the sigma 0.1 reward):

| Run | ep_rew_mean | ep_len_mean | approx_kl | clip_fraction | action std |
|---|---|---|---|---|---|
| Run A | 5.940 | 310.9 steps | 0.013 | 0.164 | 0.786 |
| Run B | 0.227 | 114.0 steps | 0.014 | 0.166 | 0.835 |

Evaluation, all three runs. "Stood still" means the episode ran the full 20 s with absolute mean forward velocity below 0.05 m/s. Returns are each run's own reward scale.

| Checkpoint | Run | Return (own scale) | Length | Forward velocity | Fall rate | Stood still |
|---|---|---|---|---|---|---|
| 100k | Baseline | 892.03 | 20.00 s | +0.001 m/s | 0 % | 5/5 |
| 100k | Run A | 899.15 | 20.00 s | −0.000 m/s | 0 % | 5/5 |
| 100k | Run B | 634.27 | 20.00 s | −0.000 m/s | 0 % | 5/5 |
| 500k | Baseline | 21.54 | 13.41 s | +0.169 m/s | 60 % | 0/5 |
| 500k | Run A | 782.73 | 16.16 s | +0.069 m/s | 20 % | 4/5 |
| 500k | Run B | 514.30 | 16.21 s | +0.025 m/s | 20 % | 4/5 |
| 1M | Baseline | 7.69 | 4.61 s | +0.281 m/s | 100 % | 0/5 |
| 1M | Run A | 737.41 | 16.11 s | +0.088 m/s | 20 % | 4/5 |
| 1M | Run B | 496.94 | 16.17 s | +0.057 m/s | 20 % | 4/5 |
| final | Baseline | 3.30 | 5.05 s | +0.255 m/s | 100 % | 0/5 |
| final | Run A | 592.72 | 12.73 s | +0.107 m/s | 40 % | 3/5 |
| final | Run B | 505.11 | 16.18 s | +0.056 m/s | 20 % | 4/5 |

Run B final on Run A's reward scale (`--config results/ppo_flat_terrain_20261202-203823/config.yaml`, saved as `eval/ppo_flat_terrain_20261202-211319_final_runA-reward.json`):

| Checkpoint | Reward scale | Return | Length | Forward velocity | Fall rate |
|---|---|---|---|---|---|
| Run A final | sigma 0.25 (own) | 592.72 | 12.73 s | +0.107 m/s | 40 % |
| Run B final | sigma 0.25 (Run A's) | 759.62 | 16.18 s | +0.056 m/s | 20 % |

Run B final, per episode (seed 0, deterministic):

| Episode | Command vx | Mean forward velocity | Length | Fell |
|---|---|---|---|---|
| 1 | 0.86 m/s | +0.25 m/s | 0.90 s | yes |
| 2 | 0.33 m/s | +0.01 m/s | 20.00 s | no |
| 3 | 0.43 m/s | +0.01 m/s | 20.00 s | no |
| 4 | 0.43 m/s | +0.01 m/s | 20.00 s | no |
| 5 | 0.43 m/s | +0.01 m/s | 20.00 s | no |

Notes:
- **Measured standing reward per step.** Run B's standing episodes earned about 0.57–0.59 per step (e.g. episode 3: 573.90 over 1000 steps), against about 0.93 in Run A.
- **Calculated split of that reward (from the reward formula).** At a 0.43 m/s command, speed tracking pays exp(−0.43²/0.1) ≈ 0.16 per step (0.48 with sigma 0.25). Turning-rate tracking pays its full 0.5 per step while standing still, because the yaw command range is [0, 0]. So in Run B the 0.5 term is most of what standing earns.
- **Small sample.** With seed 0 the five evaluation commands are 0.86, 0.33, 0.43, 0.43 and 0.43 m/s.
- Whether the robot walks or stands in the videos: not measured (videos not yet watched).

---

## Run C: no turning-rate reward, `ppo_flat_terrain_20261202-220443`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.1 --set env.reward_scales.tracking_ang_vel=0`
**Ran:** 1,015,808 steps in 418.6 s (2427 steps/s), git commit e97e3c0, `git_uncommitted_changes: false` (first run with the fixed flag)
**Compared with:** Run B. Its `config.yaml` differs from Run B's only in `env.reward_scales.tracking_ang_vel`; same seed 42.

### What changed

| Setting | Before (Run B) | After | Reason |
|---|---|---|---|
| env.reward_scales.tracking_ang_vel | 0.5 | 0 | Run B still stood still in 4 of 5 episodes. Standing still earned about 0.5 per step from the turning-rate term alone, because the yaw command is always 0 (`ang_vel_yaw: [0.0, 0.0]`) and a robot standing still matches it perfectly. |

All of Run B's other settings are kept. This time `target_kl` did stop some updates (4 instead of 5 epochs in some updates).

**Returns are not comparable.** Without the turning term the reward scale changes again. Compare length, forward velocity, fall rate, stood-still counts and yaw rate.

### Results

Training, last update (Run C's ep_rew_mean uses its own reward):

| Run | ep_rew_mean | ep_len_mean | approx_kl | clip_fraction | action std |
|---|---|---|---|---|---|
| Run B | 0.227 | 114.0 steps | 0.014 | 0.166 | 0.835 |
| Run C | 0.002 | 127.1 steps | 0.023 | 0.214 | 0.914 |

Run C's training ep_rew_mean stayed between 0.000 and 0.006 for the whole run.

Evaluation, all four runs (5 episodes, seed 0, deterministic). "Stood still" means the episode ran the full 20 s with absolute mean forward velocity below 0.05 m/s. Yaw rate is the mean absolute body turning rate. Baseline, A and B yaw values come from their `_yaw` evaluations, and yaw was not measured for their 100k and 500k checkpoints.

| Checkpoint | Run | Return (own scale) | Length | Forward velocity | Fall rate | Stood still | Yaw rate |
|---|---|---|---|---|---|---|---|
| 100k | Run C | 140.75 | 20.00 s | −0.000 m/s | 0 % | 5/5 | 0.001 rad/s |
| 500k | Run C | 134.74 | 20.00 s | +0.002 m/s | 0 % | 5/5 | 0.004 rad/s |
| 1M | Baseline | 7.69 | 4.61 s | +0.281 m/s | 100 % | 0/5 | 0.873 rad/s |
| 1M | Run A | 737.41 | 16.11 s | +0.088 m/s | 20 % | 4/5 | 0.089 rad/s |
| 1M | Run B | 496.94 | 16.17 s | +0.057 m/s | 20 % | 4/5 | 0.184 rad/s |
| 1M | Run C | 0.85 | 20.00 s | +0.259 m/s | 0 % | 0/5 | 0.454 rad/s |
| final | Baseline | 3.30 | 5.05 s | +0.255 m/s | 100 % | 0/5 | 0.999 rad/s |
| final | Run A | 592.72 | 12.73 s | +0.107 m/s | 40 % | 3/5 | 0.128 rad/s |
| final | Run B | 505.11 | 16.18 s | +0.056 m/s | 20 % | 4/5 | 0.173 rad/s |
| final | Run C | 0.83 | 20.00 s | +0.223 m/s | 0 % | 0/5 | 0.389 rad/s |

Run C final on Run B's reward scale (`--config results/ppo_flat_terrain_20261202-211319/config.yaml --tag runB-reward`): return **2.35**, against Run B final's 505.11 on its own scale. Length 20.00 s, forward velocity +0.223 m/s, fall rate 0 %, yaw rate 0.389 rad/s.

Run C final, per episode:

| Episode | Command vx | Mean forward velocity | Length | Fell | Mean abs yaw rate |
|---|---|---|---|---|---|
| 1 | 0.86 m/s | +0.28 m/s | 20.00 s | no | 0.281 rad/s |
| 2 | 0.33 m/s | +0.20 m/s | 20.00 s | no | 0.461 rad/s |
| 3 | 0.43 m/s | +0.21 m/s | 20.00 s | no | 0.398 rad/s |
| 4 | 0.43 m/s | +0.21 m/s | 20.00 s | no | 0.404 rad/s |
| 5 | 0.43 m/s | +0.21 m/s | 20.00 s | no | 0.402 rad/s |

**Spin check.** Yes: non-falling episodes now turn. At 1M all 5 non-falling episodes are above 0.3 rad/s (0.37–0.52); at final, 4 of 5 are (0.40–0.46). Stood-still episodes in A and B turned at about 0.01–0.02 rad/s, and Run C's 100k and 500k checkpoints at 0.001–0.005 rad/s.

20-episode check of the final checkpoints (`--episodes 20 --seed 0 --tag n20`, deterministic; commands from 0.01 to 0.91 m/s):

| Run | Fall rate | Stood still | Forward velocity | Length | Yaw rate | Max yaw rate in a non-falling episode |
|---|---|---|---|---|---|---|
| Run A | 40 % (8/20) | 12/20 | +0.114 m/s | 12.56 s | 0.150 rad/s | 0.037 rad/s |
| Run B | 30 % (6/20) | 14/20 | +0.082 m/s | 14.32 s | 0.220 rad/s | 0.059 rad/s |
| Run C | 0 % (0/20) | 0/20 | +0.217 m/s | 20.00 s | 0.420 rad/s | 0.529 rad/s |

Run C final, speed against command (20 episodes): forward velocity was +0.195 to +0.211 m/s for every command from 0.01 to 0.43 m/s, and +0.224 to +0.291 m/s for commands of 0.56 to 0.91 m/s. Yaw rate went from 0.53 rad/s (lowest commands) to 0.28 rad/s (highest).

Reward terms, Run C final, one episode only (seed 2, command 0.43 m/s, 1000 steps; mean weighted value per step, from `info["reward_terms"]`; not saved to a file):

| Term | Mean per step |
|---|---|
| tracking_lin_vel | +0.029 |
| tracking_ang_vel | 0.000 (weight 0) |
| lin_vel_z | −0.036 |
| ang_vel_xy | −2.305 |
| orientation | −0.032 |
| torques | −0.331 |
| action_rate | −0.011 |
| **Sum before clipping** | **−2.686** (positive in only 2 of 1000 steps) |

Body velocity in that episode: forward (x) +0.211 m/s, sideways (y) −0.616 m/s.

Notes:
- **The clip hides the penalties.** With `only_positive_rewards: true`, a negative per-step sum is clipped to 0. In this episode almost every step's sum was negative, so the reward was 0 on nearly every step, which matches the training ep_rew_mean of about 0.
- **The roll/pitch-rate penalty dominates the unclipped sum.** `ang_vel_xy` (body roll and pitch rate) was the largest term in that episode.
- Whether the robot walks, rocks, moves sideways or circles in the videos: not measured (videos not yet watched).
- Removing the turning-rate reward changes graded reward content; the README must explain it.

## Mini-sweep D1, D2, D3: one change each from Run C

Each run is Run C (`ppo_flat_terrain_20261202-220443`) plus **one** change, same seed 42. The three runs were trained one after another (never in parallel), at git commit 765ba91 with no changes in `src/` or `configs/`.

**Git flag note.** D1 shows `git_uncommitted_changes: false`. D2 and D3 show `true`. The flag checks the whole working tree, and when D2 and D3 started, the outputs of the run(s) before them (`results/runs_index.csv` and the new `results/<run_id>/` folders) were not yet committed. `git status -- src configs` was empty, so the code and config were exactly commit 765ba91 for all three.

**Returns are not comparable** between Run C, D1, D2 and D3, because each one has a different reward. Compare length, forward velocity, fall rate, stood-still counts, yaw rate, sideways velocity and roll/pitch rate.

### Run D1: softer roll/pitch-rate penalty, `ppo_flat_terrain_20261203-103436`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.1 --set env.reward_scales.tracking_ang_vel=0 --set env.reward_scales.ang_vel_xy=-0.01`
**Ran:** 1,015,808 steps in 408.1 s (2489 steps/s), git commit 765ba91, `git_uncommitted_changes: false`
**Compared with:** Run C. Its `config.yaml` differs from Run C's in one line only (`ang_vel_xy: -0.05` → `-0.01`).

| Setting | Before (Run C) | After | Reason |
|---|---|---|---|
| env.reward_scales.ang_vel_xy | −0.05 | −0.01 | In Run C the roll/pitch-rate penalty was about −2.3 per step (one-episode measurement), so the total step reward was negative and clipped to 0 almost every step. |

Training (nearest logged update):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 245,760 | 0.004 | 53.2 | 2511 | 0.0185 | 0.164 | 0.221 | 0.973 | 97 s |
| 507,904 | 0.013 | 84.1 | 2503 | 0.0191 | 0.192 | 0.343 | 0.933 | 202 s |
| 753,664 | 0.052 | 109.9 | 2498 | 0.0155 | 0.174 | 0.316 | 0.883 | 301 s |
| 999,424 | 0.172 | 153.0 | 2499 | 0.0145 | 0.174 | 0.623 | 0.834 | 399 s |
| 1,015,808 (last) | 0.233 | 186.6 | 2489 | 0.0133 | 0.160 | 0.701 | 0.831 | 408 s |

Evaluation (5 episodes, seed 0, deterministic):

| Checkpoint | Return (own scale) | Length | Forward velocity | Fall rate | Stood still | Yaw rate |
|---|---|---|---|---|---|---|
| 100k | 139.85 | 20.00 s | −0.000 m/s | 0 % | 5/5 | 0.002 rad/s |
| 500k | 132.48 | 20.00 s | +0.002 m/s | 0 % | 5/5 | 0.007 rad/s |
| 1M | 98.43 | 16.14 s | +0.073 m/s | 20 % | 4/5 | 0.151 rad/s |
| final | 99.40 | 16.12 s | +0.078 m/s | 20 % | 4/5 | 0.142 rad/s |

Final, per episode: command 0.86 m/s fell after 0.6 s (+0.36 m/s, yaw 0.686 rad/s); commands 0.33, 0.43, 0.43, 0.43 m/s all ran 20 s at +0.006 to +0.009 m/s (yaw 0.004–0.007 rad/s).

20-episode check of the final (`--tag n20`): fall rate 25 % (5/20), stood still 15/20, forward velocity +0.060 m/s, length 15.62 s, yaw rate 0.093 rad/s, max yaw rate in a non-falling episode 0.010 rad/s. The 5 falls were at commands 0.58, 0.65, 0.66, 0.86 and 0.91 m/s. Every non-falling episode stood still.

Videos (0.25×, 62.5 fps): 1M 82.8 s / 1.39 MB, final 82.4 s / 1.41 MB.

### Run D2: less sharp speed reward, `ppo_flat_terrain_20261203-104132`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0`
**Ran:** 1,015,808 steps in 404.5 s (2511 steps/s), git commit 765ba91, `git_uncommitted_changes: true` (see the git flag note above)
**Compared with:** Run C. Its `config.yaml` differs from Run C's in one line only (`tracking_sigma: 0.1` → `0.25`).

| Setting | Before (Run C) | After | Reason |
|---|---|---|---|
| env.tracking_sigma | 0.1 | 0.25 | At sigma 0.1, speed tracking gave only about +0.03 per step in Run C (one-episode measurement). |

Training (nearest logged update):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 245,760 | 0.004 | 64.3 | 2542 | 0.0151 | 0.143 | 0.111 | 0.969 | 96 s |
| 507,904 | 0.007 | 83.1 | 2524 | 0.0192 | 0.190 | 0.260 | 0.935 | 201 s |
| 753,664 | 0.019 | 114.0 | 2525 | 0.0173 | 0.183 | 0.562 | 0.902 | 298 s |
| 999,424 | 0.109 | 214.2 | 2522 | 0.0151 | 0.176 | 0.565 | 0.850 | 396 s |
| 1,015,808 (last) | 0.151 | 227.6 | 2511 | 0.0155 | 0.182 | 0.684 | 0.847 | 405 s |

Evaluation (5 episodes, seed 0, deterministic):

| Checkpoint | Return (own scale) | Length | Forward velocity | Fall rate | Stood still | Yaw rate |
|---|---|---|---|---|---|---|
| 100k | 399.93 | 20.00 s | −0.000 m/s | 0 % | 5/5 | 0.002 rad/s |
| 500k | 395.40 | 20.00 s | −0.000 m/s | 0 % | 5/5 | 0.004 rad/s |
| 1M | 382.66 | 16.29 s | +0.045 m/s | 20 % | 4/5 | 0.146 rad/s |
| final | 381.18 | 16.24 s | +0.052 m/s | 20 % | 4/5 | 0.147 rad/s |

Final, per episode: command 0.86 m/s fell after 1.2 s (+0.24 m/s, yaw 0.667 rad/s); commands 0.33, 0.43, 0.43, 0.43 m/s all ran 20 s at +0.002 to +0.004 m/s (yaw 0.008–0.044 rad/s).

20-episode check of the final (`--tag n20`): fall rate 10 % (2/20), stood still 17/20, forward velocity +0.060 m/s, length 18.11 s, yaw rate 0.115 rad/s, max yaw rate in a non-falling episode 0.585 rad/s. The 2 falls were at commands 0.86 and 0.91 m/s. One episode moved (seed 11, command 0.66 m/s): +0.639 m/s for 20 s without falling, with a yaw rate of 0.585 rad/s.

Videos (0.25×, 62.5 fps): 1M 85.8 s / 1.75 MB, final 84.8 s / 1.47 MB.

### Run D3: small turning reward back, `ppo_flat_terrain_20261203-104825`

**Command:** `python src/train.py --timesteps 1000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.1 --set env.reward_scales.tracking_ang_vel=0.1`
**Ran:** 1,015,808 steps in 411.3 s (2470 steps/s), git commit 765ba91, `git_uncommitted_changes: true` (see the git flag note above)
**Compared with:** Run C. Its `config.yaml` differs from Run C's in one line only (`tracking_ang_vel: 0` → `0.1`).

| Setting | Before (Run C) | After | Reason |
|---|---|---|---|
| env.reward_scales.tracking_ang_vel | 0 | 0.1 | The turning rate was about 0.4 rad/s in Run C (0.420 rad/s over 20 episodes). |

Training (nearest logged update):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 245,760 | 0.000 | 45.1 | 2508 | 0.0122 | 0.110 | 0.061 | 0.979 | 97 s |
| 507,904 | 0.003 | 74.6 | 2484 | 0.0137 | 0.139 | 0.068 | 0.950 | 204 s |
| 753,664 | 0.002 | 103.9 | 2483 | 0.0187 | 0.207 | 0.089 | 0.927 | 303 s |
| 999,424 | 0.010 | 136.9 | 2480 | 0.0199 | 0.213 | 0.132 | 0.898 | 402 s |
| 1,015,808 (last) | 0.009 | 156.8 | 2470 | 0.0176 | 0.207 | 0.118 | 0.895 | 411 s |

Evaluation (5 episodes, seed 0, deterministic):

| Checkpoint | Return (own scale) | Length | Forward velocity | Fall rate | Stood still | Yaw rate |
|---|---|---|---|---|---|---|
| 100k | 233.03 | 20.00 s | −0.001 m/s | 0 % | 5/5 | 0.002 rad/s |
| 500k | 224.52 | 20.00 s | +0.000 m/s | 0 % | 5/5 | 0.008 rad/s |
| 1M | 229.19 | 20.00 s | +0.003 m/s | 0 % | 5/5 | 0.007 rad/s |
| final | 229.37 | 20.00 s | +0.004 m/s | 0 % | 5/5 | 0.008 rad/s |

Final, per episode: all 5 episodes (commands 0.86, 0.33, 0.43, 0.43, 0.43 m/s) ran 20 s at +0.003 to +0.005 m/s (yaw 0.005–0.009 rad/s).

20-episode check of the final (`--tag n20`): fall rate 0 % (0/20), stood still 20/20, forward velocity +0.004 m/s, length 20.00 s, yaw rate 0.008 rad/s, max yaw rate in a non-falling episode 0.011 rad/s.

Videos (0.25×, 62.5 fps): 1M 120.0 s / 1.54 MB, final 120.0 s / 1.61 MB.

### Mini-sweep comparison

5 episodes, seed 0, deterministic. Sideways velocity (body frame y, signed; negative = towards the robot's right) and roll/pitch rate (mean of sqrt(roll rate² + pitch rate²)) come from the read-only measurement below. "Stood still" = full 20 s and |mean forward velocity| < 0.05 m/s.

| Checkpoint | Run | Length | Fall rate | Forward velocity | Stood still | Yaw rate | Sideways velocity | Roll/pitch rate |
|---|---|---|---|---|---|---|---|---|
| 1M | Run C | 20.00 s | 0 % | +0.259 m/s | 0/5 | 0.454 rad/s | −0.618 m/s | 6.240 rad/s |
| 1M | D1 | 16.14 s | 20 % | +0.073 m/s | 4/5 | 0.151 rad/s | −0.017 m/s | 0.391 rad/s |
| 1M | D2 | 16.29 s | 20 % | +0.045 m/s | 4/5 | 0.146 rad/s | −0.026 m/s | 0.233 rad/s |
| 1M | D3 | 20.00 s | 0 % | +0.003 m/s | 5/5 | 0.007 rad/s | −0.001 m/s | 0.028 rad/s |
| final | Run C | 20.00 s | 0 % | +0.223 m/s | 0/5 | 0.389 rad/s | −0.617 m/s | 6.093 rad/s |
| final | D1 | 16.12 s | 20 % | +0.078 m/s | 4/5 | 0.142 rad/s | −0.013 m/s | 0.424 rad/s |
| final | D2 | 16.24 s | 20 % | +0.052 m/s | 4/5 | 0.147 rad/s | −0.025 m/s | 0.500 rad/s |
| final | D3 | 20.00 s | 0 % | +0.004 m/s | 5/5 | 0.008 rad/s | −0.001 m/s | 0.036 rad/s |

20-episode check of the finals (sideways velocity and roll/pitch rate not measured for 20 episodes):

| Run | Length | Fall rate | Forward velocity | Stood still | Yaw rate | Non-falling episodes above 0.3 rad/s |
|---|---|---|---|---|---|---|
| Run C | 20.00 s | 0 % | +0.217 m/s | 0/20 | 0.420 rad/s | 17/20 |
| D1 | 15.62 s | 25 % | +0.060 m/s | 15/20 | 0.093 rad/s | 0/15 |
| D2 | 18.11 s | 10 % | +0.060 m/s | 17/20 | 0.115 rad/s | 1/18 |
| D3 | 20.00 s | 0 % | +0.004 m/s | 20/20 | 0.008 rad/s | 0/20 |

- **Standing still again:** yes, all three. Stood-still counts in the 20-episode check: D1 15/20, D2 17/20, D3 20/20.
- **Spinning:** D1 no (max 0.010 rad/s in a non-falling episode), D3 no (max 0.011 rad/s). D2: one non-falling episode above 0.3 rad/s (seed 11, 0.585 rad/s; it also moved at +0.639 m/s against a command of 0.66 m/s).

### Read-only measurement: sideways velocity, roll/pitch rate and reward terms

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py` (run's own config, VecNormalize with training off, `env.action_space.seed(0)`, `model.set_random_seed(0)`), 5 episodes with seeds 0–4, deterministic. Velocities are the mean of per-episode means. Reward terms are the mean weighted value per step over all steps of the 5 episodes, before clipping, each with that run's own weights. Check: Run C's forward velocities here (+0.259 at 1M, +0.223 at final) match its saved eval files. The final checkpoints were asked for; 1M was added for the comparison table.

| Checkpoint | Run | Forward velocity | Sideways velocity | Sideways per episode | Roll/pitch rate | Steps |
|---|---|---|---|---|---|---|
| 1M | Run C | +0.259 m/s | −0.618 m/s | −0.63, −0.60, −0.62, −0.62, −0.62 | 6.240 rad/s | 5000 |
| 1M | D1 | +0.073 m/s | −0.017 m/s | −0.08, −0.00, −0.00, −0.00, −0.00 | 0.391 rad/s | 4034 |
| 1M | D2 | +0.045 m/s | −0.026 m/s | −0.13, +0.00, +0.00, −0.00, −0.00 | 0.233 rad/s | 4072 |
| 1M | D3 | +0.003 m/s | −0.001 m/s | all −0.00 | 0.028 rad/s | 5000 |
| final | Run C | +0.223 m/s | −0.617 m/s | −0.64, −0.60, −0.62, −0.62, −0.61 | 6.093 rad/s | 5000 |
| final | D1 | +0.078 m/s | −0.013 m/s | −0.06, −0.00, −0.00, −0.00, −0.00 | 0.424 rad/s | 4030 |
| final | D2 | +0.052 m/s | −0.025 m/s | −0.13, +0.00, +0.00, −0.00, +0.00 | 0.500 rad/s | 4060 |
| final | D3 | +0.004 m/s | −0.001 m/s | +0.00, −0.00, −0.00, −0.00, −0.00 | 0.036 rad/s | 5000 |

Reward terms, final checkpoints (mean weighted value per step, before clipping):

| Term | Run C | D1 | D2 | D3 |
|---|---|---|---|---|
| tracking_lin_vel | +0.025 | +0.213 | +0.519 | +0.166 |
| tracking_ang_vel | 0.000 (weight 0) | 0.000 (weight 0) | 0.000 (weight 0) | +0.099 |
| lin_vel_z | −0.037 | −0.003 | −0.001 | −0.000 |
| ang_vel_xy | −2.262 | −0.001 | −0.009 | −0.005 |
| orientation | −0.032 | −0.044 | −0.008 | −0.001 |
| torques | −0.317 | −0.047 | −0.038 | −0.033 |
| action_rate | −0.011 | −0.000 | −0.000 | −0.000 |
| **Sum before clipping** | **−2.635** | **+0.118** | **+0.462** | **+0.226** |
| Steps with a positive sum | 11/5000 | 3997/4030 | 4002/4060 | 4966/5000 |

Reward terms at 1M (same order: Run C / D1 / D2 / D3): tracking_lin_vel +0.027 / +0.212 / +0.518 / +0.166; tracking_ang_vel 0.000 / 0.000 / 0.000 / +0.099; lin_vel_z −0.033 / −0.002 / −0.001 / −0.000; ang_vel_xy −2.373 / −0.001 / −0.006 / −0.004; orientation −0.032 / −0.043 / −0.009 / −0.001; torques −0.324 / −0.048 / −0.037 / −0.033; action_rate −0.011 / −0.000 / −0.000 / −0.000; sum −2.747 / +0.117 / +0.465 / +0.226; positive steps 14/5000 / 3997/4034 / 4032/4072 / 4973/5000.

Notes:
- In D1, D2 and D3 the per-step sum before clipping is positive on most steps, unlike Run C. Most of those steps are standing-still episodes.
- With the robot standing still, speed tracking still pays: at command 0.43 m/s, exp(−0.43²/0.1) ≈ 0.16 (sigma 0.1) and exp(−0.43²/0.25) ≈ 0.48 (sigma 0.25) per step.
- Whether `target_kl` stopped any updates early in D1–D3: not checked.
- These reward changes (sigma, turning-term weight, roll/pitch-rate weight) change graded reward content; the README must explain them.

## My video observations

I watched the videos (mainly Run C; for the circling I did not note which run). The body keeps shaking left and right: as the legs go up and down, one side of the body goes down while the other goes up, alternately. Because of this the robot moves sideways towards the right in every case I watched. The legs look like they are dragging instead of stepping. In another run (not noted) the robot kept circling: from above, it circles anticlockwise, moving to its right side and then going around. Apart from the shaking the motion is smooth, but the robot does not go forward. It does not take real steps, only mini steps, more like hopping.

## Run E: minimum forward command 0.5 m/s, 3M steps, `ppo_flat_terrain_20261203-114018`

**Command:** `python src/train.py --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set "env.command_ranges.lin_vel_x=[0.5,1.0]"` (run with `MUJOCO_GL=egl` set for this command only)
**Ran:** 3,014,656 steps in 1204.2 s (2503 steps/s), git commit 72e37a7, `git_uncommitted_changes: false`
**Compared with:** D2 (`ppo_flat_terrain_20261203-104132`). Its `config.yaml` differs from D2's in exactly two places: the lower bound of `env.command_ranges.lin_vel_x` and `algorithm.total_timesteps`. Same seed 42.

| Setting | Before (D2) | After | Reason |
|---|---|---|---|
| env.command_ranges.lin_vel_x | [0.0, 1.0] | [0.5, 1.0] | In D1–D3 the robot stood still in most episodes. The speed reward pays even at zero speed when the command is small (at sigma 0.25: about 0.48 per step for a 0.43 m/s command). With a minimum command of 0.5 m/s, standing still pays at most exp(−0.5²/0.25) ≈ 0.37 per step. |
| algorithm.total_timesteps | 1,000,000 | 3,000,000 | More time to learn (D1 and D2 training reward was still rising at 1M). |

**Returns are not comparable** with earlier runs: the command range is different.

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 0.000 | 45.9 | 2497 | 0.0120 | 0.114 | 0.039 | 0.976 | 203 s |
| 1,015,808 | 0.000 | 62.0 | 2504 | 0.0222 | 0.201 | 0.185 | 0.956 | 405 s |
| 2,015,232 | 2.265 | 667.0 | 2520 | 0.0128 | 0.160 | 1.722 | 0.829 | 799 s |
| 3,014,656 (last) | 280.550 | 934.0 | 2507 | 0.0146 | 0.198 | 0.029 | 0.588 | 1202 s |

ep_len_mean stayed between 45 and 62 steps up to about 1.2M steps, then rose from about 1.4M steps (89) to 615 at about 2M.

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`). evaluate.py builds the env from the run's own `config.yaml`, so commands were sampled from 0.5–1.0 (used: 0.503 to 0.954 m/s). Sideways velocity (body y, signed; negative = towards the robot's right) and roll/pitch rate come from the read-only measurement below.

| Checkpoint | Length | Fall rate | Forward velocity | Stood still | Yaw rate | Sideways velocity | Roll/pitch rate |
|---|---|---|---|---|---|---|---|
| 1M | 6.47 s | 70 % (14/20) | +0.203 m/s | 6/20 | 0.386 rad/s | −0.026 m/s | 1.493 rad/s |
| final (3M) | 20.00 s | 0 % (0/20) | +0.660 m/s | 0/20 | 0.697 rad/s | −0.051 m/s | 1.077 rad/s |

- At 1M: the 6 episodes that did not fall all stood still (+0.006 to +0.008 m/s). The 14 falls happened within 0.50–1.10 s.
- At final: every episode ran the full 20 s. A 0.25× video of the first 3 episodes (up to 10 s each) is in `media/videos/ppo_flat_terrain_20261203-114018/` (120.0 s, 62.5 fps, 9.5 MB).

Final checkpoint, speed against command:

| Command band | Episodes | Mean command | Mean forward velocity | Velocity / command | Mean yaw rate | Mean distance travelled | Mean start-to-end distance |
|---|---|---|---|---|---|---|---|
| 0.50–0.67 m/s | 9 | 0.567 m/s | 0.478 m/s | 0.84 | 0.550 rad/s | 9.86 m | 3.40 m |
| 0.67–0.83 m/s | 8 | 0.745 m/s | 0.753 m/s | 1.01 | 0.785 rad/s | 15.40 m | 1.51 m |
| 0.83–1.00 m/s | 3 | 0.905 m/s | 0.956 m/s | 1.06 | 0.900 rad/s | 19.37 m | 0.98 m |

**Real walking (velocity at least 70 % of the command, no fall):** 20 of 20 episodes at final (velocity/command 0.74–1.07), 0 of 20 at 1M. This test uses body-frame forward velocity. The world-frame numbers below show the robot turns while it moves.

### Read-only measurement: sideways velocity, roll/pitch rate, turning and reward terms

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py` (run's own config, VecNormalize with training off, `env.action_space.seed(0)`, `model.set_random_seed(0)`), 20 episodes with seeds 0–19, deterministic. Its forward velocities match the saved eval files (+0.203 and +0.660 m/s). "Distance travelled" is the length of the trunk's path on the ground; "start-to-end distance" is the straight line from the start point to the end point; "heading change" is the summed body yaw rate × time (negative = clockwise seen from above, z axis up).

Final checkpoint, per episode:

| Seed | Command | Forward velocity | Sideways velocity | Signed yaw rate | Heading change | Distance travelled | Start-to-end distance |
|---|---|---|---|---|---|---|---|
| 0 | 0.929 | +0.987 | −0.060 | −0.902 | −18.0 rad | 19.96 m | 0.23 m |
| 1 | 0.665 | +0.646 | −0.063 | −0.532 | −10.6 rad | 13.28 m | 1.39 m |
| 2 | 0.716 | +0.718 | −0.075 | −0.680 | −13.6 rad | 14.72 m | 1.95 m |
| 3 | 0.715 | +0.712 | −0.069 | −0.651 | −13.0 rad | 14.60 m | 1.53 m |
| 4 | 0.715 | +0.717 | −0.073 | −0.619 | −12.4 rad | 14.70 m | 1.63 m |
| 5 | 0.717 | +0.716 | −0.068 | −0.648 | −13.0 rad | 14.66 m | 1.62 m |
| 6 | 0.504 | +0.371 | −0.024 | −0.066 | −1.3 rad | 7.71 m | 6.45 m |
| 7 | 0.627 | +0.578 | −0.045 | −0.371 | −7.4 rad | 11.88 m | 2.19 m |
| 8 | 0.592 | +0.518 | −0.036 | −0.284 | −5.7 rad | 10.66 m | 0.24 m |
| 9 | 0.503 | +0.374 | −0.014 | −0.035 | −0.7 rad | 7.76 m | 6.86 m |
| 10 | 0.788 | +0.808 | −0.068 | −0.782 | −15.6 rad | 16.47 m | 1.50 m |
| 11 | 0.831 | +0.860 | −0.073 | −0.857 | −17.1 rad | 17.52 m | 0.84 m |
| 12 | 0.553 | +0.452 | −0.023 | −0.218 | −4.4 rad | 9.33 m | 3.30 m |
| 13 | 0.541 | +0.437 | −0.020 | −0.129 | −2.6 rad | 9.01 m | 5.15 m |
| 14 | 0.823 | +0.851 | −0.071 | −0.815 | −16.3 rad | 17.32 m | 1.02 m |
| 15 | 0.778 | +0.807 | −0.082 | −0.765 | −15.3 rad | 16.47 m | 1.76 m |
| 16 | 0.578 | +0.491 | −0.026 | −0.273 | −5.5 rad | 10.12 m | 0.45 m |
| 17 | 0.542 | +0.435 | −0.021 | −0.153 | −3.1 rad | 8.99 m | 4.53 m |
| 18 | 0.954 | +1.021 | −0.049 | −0.826 | −16.5 rad | 20.64 m | 1.86 m |
| 19 | 0.705 | +0.696 | −0.063 | −0.627 | −12.5 rad | 14.25 m | 1.03 m |

(Velocities in m/s, yaw rate in rad/s.) Signed yaw rate, mean over 20 episodes: −0.512 rad/s at final, +0.214 rad/s at 1M.

Reward terms (mean weighted value per step over all steps of the 20 episodes, before clipping):

| Term | 1M (6470 steps) | final (20000 steps) |
|---|---|---|
| tracking_lin_vel | +0.253 | +0.925 |
| tracking_ang_vel | 0.000 (weight 0) | 0.000 (weight 0) |
| lin_vel_z | −0.021 | −0.062 |
| ang_vel_xy | −0.025 | −0.077 |
| orientation | −0.167 | −0.032 |
| torques | −0.068 | −0.261 |
| action_rate | −0.000 | −0.010 |
| **Sum before clipping** | **−0.028** | **+0.483** |
| Steps with a positive sum | 3987/6470 | 18361/20000 |

Notes:
- **Not standing still, but turning.** At final the robot never stood still and its body-frame speed matched the command (0.74–1.07 of it). But it turned in every episode, clockwise seen from above, and the turning rate grew with the command: from −0.04 rad/s (seed 9, command 0.50) to −0.90 rad/s (seed 0, command 0.93). In the 0.83–1.00 band it travelled 19.37 m on average but ended only 0.98 m from where it started.
- The turning-rate reward is still off (weight 0, as in D2), so nothing in the reward asks the robot to keep its heading.
- Whether `target_kl` stopped any updates early: not checked.
- These reward/command changes (sigma, turning-term weight, command range) need explaining in the README.

### My video observations

- The back legs do not move. They stay in an extended position, stretched out behind.
- The front legs do move, but not properly: they skip/hop, the same as in earlier runs.
- There are no proper coordinated steps.

## Code change: stepping reward terms

**What was added** (`src/envs/quadruped_env.py`, `configs/train_config.yaml`, new `scripts/gait_stats.py`):
- **Foot contact:** each policy step, after the 5 physics sub-steps, the env checks which foot geoms (FL, FR, RL, RR) touch the floor geom. It keeps an air timer per foot (+0.02 s per step while the foot is in the air). Both are reset in `reset()`. The contacts are also given in `info["foot_contacts"]`. The observation is unchanged (48 values), so old checkpoints still load.
- **Five new reward terms**, each multiplied by its weight and added like the existing terms, and reported in `info["reward_terms"]`. The clipping (`only_positive_rewards`) is unchanged.

| Term | What it measures | Default weight | Planned starting weight |
|---|---|---|---|
| feet_air_time | At each landing: the foot's time in the air (capped at air_time_cap) minus air_time_target, added over the feet that landed. 0 when the forward command is at or below air_time_min_command. The idea follows legged_gym (Rudin et al., 2021); no code copied. | 0 | 1.0 |
| diagonal_mismatch | Number of diagonal pairs (FL+RR, FR+RL) with one foot up and one down: 0, 1 or 2 | 0 | −0.2 |
| feet_support | 2 minus the number of feet on the ground, or 0 if that is negative | 0 | −0.5 |
| feet_slip | Sum over feet on the ground of their horizontal speed squared | 0 | −0.04 |
| default_pose | Sum over the 12 joints of (joint angle minus standing-pose angle) squared | 0 | −0.05 |

New env settings (accepted by `--set`): `air_time_target` 0.25 s, `air_time_cap` 0.5 s, `air_time_min_command` 0.1 m/s.

**Nothing changes by default.** All new weights are 0. In a check, the old and new env gave identical observations, rewards and old reward terms for 200 steps with the same seed and actions (constructor defaults, the config file, and Run E's config).

**Reason:** Run E walks on three legs. Its rear-left foot was in the air 99.1 % of the time (on the ground 0.9 %), and its front feet made short hops (about 0.04 s in the air). Nothing in the reward asked for steps.

**Run E final, measured with `scripts/gait_stats.py`** (20 episodes, seed 0; stepping terms computed with the planned weights; the run itself used none): mean per step tracking_lin_vel +0.925, feet_air_time −0.013, diagonal_mismatch −0.206, feet_support −0.012, feet_slip −0.116, default_pose −0.142. Both diagonal pairs agree 2.1 % of the time. Saved as `results/ppo_flat_terrain_20261203-114018/eval/ppo_flat_terrain_20261203-114018_final_gait.json`.

Notes:
- **Speed cost:** one env step on one core went from 2493–3033 to 2204–2377 random-action steps/s (4 timings each) (contact reading, foot speeds and the timers). The effect on training speed is not measured.
- **Reset case:** in 29 of 200 resets the random starting joint offsets leave one foot just above the floor. It lands on the first step with 0 s of air time, so feet_air_time pays (0 − 0.25) once at the start of that episode.
- These terms change graded reward content; the README must explain them once they are used.

## Run F1: stepping terms (Design 2) on top of Run E, `ppo_flat_terrain_20261203-143241`

**Command:** `python src/train.py --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set "env.command_ranges.lin_vel_x=[0.5,1.0]" --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 --set env.reward_scales.feet_support=-0.5` (with `MUJOCO_GL=egl` for this command only)
**Ran:** 3,014,656 steps in 1316.6 s (2290 steps/s; Run E: 2503 steps/s), git commit c4cd116, `git_uncommitted_changes: false`
**Compared with:** Run E (`ppo_flat_terrain_20261203-114018`). Same seed 42. The diff of the two `config.yaml` files also lists `air_time_target` 0.25, `air_time_cap` 0.5, `air_time_min_command` 0.1, `feet_slip` 0.0 and `default_pose` 0.0. Those keys did not exist when Run E ran; these are the code defaults, so they change nothing. The real changes are the three weights below.

| Setting | Before (Run E) | After | Reason |
|---|---|---|---|
| env.reward_scales.feet_air_time | 0 | 1.0 | Run E's front feet made short hops (about 0.04 s in the air); reward feet that stay up about 0.25 s or more before landing |
| env.reward_scales.diagonal_mismatch | 0 | −0.2 | Run E walked on three legs: rear-left foot in the air 99 % of the time; both diagonal pairs agreed only 2.1 % of the time |
| env.reward_scales.feet_support | 0 | −0.5 | Stop the robot from lifting too many feet at once (fewer than 2 on the ground) |

**Returns are not comparable** with Run E (different reward).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 0.000 | 43.7 | 2287 | 0.0101 | 0.104 | 0.0004 | 0.979 | 221 s |
| 1,015,808 | 0.000 | 42.6 | 2285 | 0.0098 | 0.118 | 0.0001 | 0.961 | 444 s |
| 2,015,232 | 0.000 | 40.7 | 2288 | 0.0104 | 0.127 | 0.0000 | 0.918 | 880 s |
| 3,014,656 (last) | 0.000 | 45.9 | 2292 | 0.0107 | 0.127 | 0.0003 | 0.885 | 1315 s |

ep_rew_mean never went above 0.004, and ep_len_mean never above 51.6 steps (about 1 s), for the whole run. Run E at 2M steps already had ep_len_mean 667.

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), commands 0.503–0.954 m/s from the run's config. Sideways velocity, roll/pitch rate and the speed bands come from the read-only measurement below; heading change and start-to-end distance from `scripts/gait_stats.py`.

| Checkpoint | Run | Length | Fall rate | Forward velocity | Stood still | Yaw rate | Sideways velocity | Roll/pitch rate | Real walking | Heading change | Start-to-end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | Run E | 6.47 s | 70 % | +0.203 m/s | 6/20 | 0.386 rad/s | −0.026 m/s | 1.493 rad/s | 0/20 | not measured | not measured |
| 1M | F1 | 8.90 s | 65 % | −0.028 m/s | 7/20 | 0.416 rad/s | +0.001 m/s | 1.193 rad/s | 0/20 | −0.95 rad | 0.25 m |
| final | Run E | 20.00 s | 0 % | +0.660 m/s | 0/20 | 0.697 rad/s | −0.051 m/s | 1.077 rad/s | 20/20 | −10.23 rad | 2.28 m |
| final | F1 | 0.58 s | 100 % | −0.059 m/s | 0/20 | 0.929 rad/s | +0.032 m/s | 4.659 rad/s | 0/20 | −0.21 rad | 0.16 m |

"Real walking" = no fall and forward velocity at least 70 % of the command. F1 at 1M: the 7 episodes that did not fall all stood still; the 13 falls happened within 1.08–4.16 s. F1 final: all 20 episodes fell within 0.22–1.30 s.

F1 speed against command (mean forward velocity; falls):

| Command band | Episodes | Mean command | 1M | final |
|---|---|---|---|---|
| 0.50–0.67 m/s | 9 | 0.567 m/s | −0.052 m/s (8 fell) | −0.191 m/s (9 fell) |
| 0.67–0.83 m/s | 8 | 0.745 m/s | −0.010 m/s (4 fell) | −0.029 m/s (8 fell) |
| 0.83–1.00 m/s | 3 | 0.905 m/s | −0.003 m/s (1 fell) | +0.259 m/s (3 fell) |

Gait (`scripts/gait_stats.py`, 20 episodes; F1 final covers only 583 steps because every episode fell within about 1 s):

| | Run E final | F1 1M | F1 final |
|---|---|---|---|
| FL on the ground / lifts per s / air time per landing | 92.6 % / 1.90 / 0.039 s | 78.4 % / 1.18 / 0.174 s | 24.5 % / 3.77 / 0.117 s |
| FR | 95.3 % / 1.07 / 0.044 s | 88.2 % / 0.77 / 0.139 s | 31.6 % / 2.32 / 0.367 s |
| RL | 0.9 % / 0.14 / 1.757 s | 94.7 % / 0.51 / 0.085 s | 46.5 % / 4.03 / 0.105 s |
| RR | 99.6 % / 0.07 / 0.056 s | 90.1 % / 0.71 / 0.127 s | 10.8 % / 3.35 / 0.178 s |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 0.1 / 90.6 / 7.0 / 2.2 / 0.1 | 69.9 / 16.6 / 9.3 / 3.5 / 0.7 | 0.9 / 4.3 / 26.1 / 44.9 / 23.8 |
| 3 or more feet down | 90.7 % | 86.5 % | 5.2 % |
| Both diagonal pairs agree | 2.1 % | 71.0 % | 30.5 % |

Mean weighted value per step of the stepping terms (gait_stats uses the planned weights; for these three they are the same as F1's own; F1 itself used 0 for feet_slip and default_pose):

| Term | Run E final | F1 1M | F1 final |
|---|---|---|---|
| tracking_lin_vel (for comparison) | +0.925 | +0.115 | +0.167 |
| feet_air_time | −0.013 | −0.007 | −0.015 |
| diagonal_mismatch | −0.206 | −0.076 | −0.179 |
| feet_support | −0.012 | −0.025 | −0.463 |
| feet_slip (not used by F1) | −0.116 | −0.007 | −0.068 |
| default_pose (not used by F1) | −0.142 | −0.011 | −0.047 |

### Read-only measurement: unclipped reward, sideways velocity, roll/pitch rate

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, deterministic, F1's own weights. Its forward velocities match the saved eval files (−0.028 and −0.059 m/s).

| Checkpoint | Sum of terms before clipping, mean per step | Steps with a positive sum | Sideways velocity | Roll/pitch rate |
|---|---|---|---|---|
| F1 1M | −0.258 | 1525 / 8903 (17 %) | +0.001 m/s | 1.193 rad/s |
| F1 final | −2.623 | 1 / 583 | +0.032 m/s | 4.659 rad/s |

(Run E final, for comparison: +0.483 per step, positive in 18,361 / 20,000 steps.)

Notes:
- **F1 did not learn.** Training reward stayed at about 0 for all 3M steps, and the final model falls in every episode within about 1 s. It is worse than its own 1M checkpoint (which stood still in 7 of 20 episodes).
- **The clip hides almost everything again (as in Run C).** With the three new terms, the step total before clipping was below 0 on most steps (positive in 17 % of steps at 1M and in 1 of 583 at final), so the clipped reward was 0 almost everywhere. With a reward of 0 everywhere, falling early costs nothing.
- **Why Run E escaped and F1 did not: not measured.** Run E's training reward also stayed at about 0 until about 1.2M steps. A likely factor is that the diagonal and support penalties (up to −0.4 and −1.0 per step) are large next to the speed reward a robot that is not yet walking gets (about 0.02–0.37 per step at commands 0.5–1.0 m/s, sigma 0.25), but this was not tested.
- F1 trained about 9 % slower than Run E (2290 against 2503 steps/s), from the extra per-step work in the env.
- Video: one 0.25× video of the final checkpoint, first 3 episodes (7.2 s, 448 frames, 62.5 fps, 0.8 MB), in `media/videos/ppo_flat_terrain_20261203-143241/`.
- Whether `target_kl` stopped any updates early: not checked.
- The stepping terms change graded reward content; the README must explain them.

## Run F2: stepping weights cut to a quarter, `ppo_flat_terrain_20261203-150111`

**Command:** `python src/train.py --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set "env.command_ranges.lin_vel_x=[0.5,1.0]" --set env.reward_scales.feet_air_time=0.25 --set env.reward_scales.diagonal_mismatch=-0.05 --set env.reward_scales.feet_support=-0.125` (with `MUJOCO_GL=egl` for this command only)
**Ran:** 3,014,656 steps in 1300.4 s (2318 steps/s), git commit eb2dbe7, `git_uncommitted_changes: false`
**Compared with:** Run F1 (`ppo_flat_terrain_20261203-143241`). Its `config.yaml` differs from F1's in exactly the three weights below; same seed 42.

| Setting | Before (F1) | After | Reason |
|---|---|---|---|
| env.reward_scales.feet_air_time | 1.0 | 0.25 | In F1 the step reward before clipping was below 0 almost everywhere (final: above 0 in 1 of 583 steps), so the clip gave no learning signal |
| env.reward_scales.diagonal_mismatch | −0.2 | −0.05 | Same reason |
| env.reward_scales.feet_support | −0.5 | −0.125 | Same reason |

**Returns are not comparable** with F1 or Run E (different reward).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 0.000 | 50.4 | 2286 | 0.0131 | 0.133 | 0.046 | 0.976 | 222 s |
| 1,015,808 | 0.0015 | 49.1 | 2308 | 0.0108 | 0.120 | 0.0002 | 0.942 | 440 s |
| 1,507,328 | 0.0003 | 81.7 | 2314 | 0.0233 | 0.223 | 0.495 | 0.914 | 651 s |
| 2,015,232 | 0.108 | 265.5 | 2321 | 0.0160 | 0.188 | 1.866 | 0.851 | 868 s |
| 2,506,752 | 4.624 | 452.2 | 2323 | 0.0128 | 0.155 | 1.128 | 0.753 | 1078 s |
| 3,014,656 (last) | 75.527 | 780.8 | 2321 | 0.0137 | 0.187 | 0.174 | 0.638 | 1298 s |

Unlike F1, F2 left the flat phase: ep_len_mean started rising at about 1.5M steps (Run E: about 1.4M).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), commands 0.503–0.954 m/s from the run's config. Sideways velocity, roll/pitch rate and the speed bands come from the read-only measurement below; heading change and start-to-end distance from `scripts/gait_stats.py`. "Real walking" = no fall and forward velocity at least 70 % of the command.

| Checkpoint | Run | Length | Fall rate | Forward velocity | Stood still | Yaw rate | Sideways velocity | Roll/pitch rate | Real walking | Heading change | Start-to-end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | F1 | 8.90 s | 65 % | −0.028 m/s | 7/20 | 0.416 rad/s | +0.001 m/s | 1.193 rad/s | 0/20 | −0.95 rad | 0.25 m |
| 1M | F2 | 20.00 s | 0 % | −0.000 m/s | 20/20 | 0.028 rad/s | +0.003 m/s | 0.068 rad/s | 0/20 | +0.09 rad | 0.07 m |
| final | Run E | 20.00 s | 0 % | +0.660 m/s | 0/20 | 0.697 rad/s | −0.051 m/s | 1.077 rad/s | 20/20 | −10.23 rad | 2.28 m |
| final | F1 | 0.58 s | 100 % | −0.059 m/s | 0/20 | 0.929 rad/s | +0.032 m/s | 4.659 rad/s | 0/20 | −0.21 rad | 0.16 m |
| final | F2 | 1.46 s | 100 % | +0.485 m/s | 0/20 | 1.409 rad/s | −0.039 m/s | 1.956 rad/s | 0/20 | −0.99 rad | 0.56 m |

F2 final: all 20 episodes fell, within 0.72–5.44 s.

F2 speed against command, deterministic (mean forward velocity; falls; mean length):

| Command band | Episodes | Mean command | 1M | final |
|---|---|---|---|---|
| 0.50–0.67 m/s | 9 | 0.567 m/s | −0.001 m/s (0 fell, 20.00 s) | +0.436 m/s (9 fell, 1.23 s) |
| 0.67–0.83 m/s | 8 | 0.745 m/s | +0.000 m/s (0 fell, 20.00 s) | +0.488 m/s (8 fell, 1.08 s) |
| 0.83–1.00 m/s | 3 | 0.905 m/s | +0.000 m/s (0 fell, 20.00 s) | +0.623 m/s (3 fell, 3.19 s) |

Gait (`scripts/gait_stats.py`, 20 episodes, deterministic; F2 final covers only 1462 steps because every episode fell):

| | Run E final | F2 1M | F2 final |
|---|---|---|---|
| FL on the ground / lifts per s / air time per landing | 92.6 % / 1.90 / 0.039 s | 99.0 % / 0.06 / 0.167 s | 68.1 % / 4.34 / 0.070 s |
| FR | 95.3 % / 1.07 / 0.044 s | 99.5 % / 0.05 / 0.093 s | 91.4 % / 1.16 / 0.074 s |
| RL | 0.9 % / 0.14 / 1.757 s | 97.6 % / 0.17 / 0.136 s | 51.8 % / 2.19 / 0.206 s |
| RR | 99.6 % / 0.07 / 0.056 s | 1.4 % / 0.11 / 0.093 s | 6.2 % / 1.03 / 0.105 s |
| Feet down 4/3/2/1/0 (% of time) | 0.1/90.6/7.0/2.2/0.1 | 1.0/96.3/2.1/0.6/0.1 | 0.8/41.5/38.2/13.3/6.2 |
| 3 or more feet down | 90.7 % | 97.3 % | 42.3 % |
| Both diagonal pairs agree | 2.1 % | 1.1 % | 16.3 % |

Mean weighted value per step (gait_stats uses the planned weights 1.0 / −0.2 / −0.5 / −0.04 / −0.05, so these are **4× larger** than what F2 itself received for the first three terms; F2 used 0 for feet_slip and default_pose):

| Term (planned weight) | Run E final | F2 1M | F2 final |
|---|---|---|---|
| tracking_lin_vel (for comparison) | +0.925 | +0.178 | +0.724 |
| feet_air_time (1.0) | −0.013 | −0.001 | −0.023 |
| diagonal_mismatch (−0.2) | −0.206 | −0.202 | −0.225 |
| feet_support (−0.5) | −0.012 | −0.004 | −0.128 |
| feet_slip (−0.04, not used) | −0.116 | −0.001 | −0.091 |
| default_pose (−0.05, not used) | −0.142 | −0.029 | −0.105 |

### Read-only measurement: unclipped reward, sideways velocity, roll/pitch rate, and a stochastic check

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, F2's own weights. Its deterministic numbers match the saved eval files (lengths 20.00 s and 1.46 s, forward velocity −0.000 and +0.485 m/s).

| Checkpoint | Actions | Sum of terms before clipping, mean per step | Steps with a positive sum | Sideways velocity | Roll/pitch rate |
|---|---|---|---|---|---|
| F2 1M | deterministic | +0.027 | 9644 / 20000 (48 %) | +0.003 m/s | 0.068 rad/s |
| F2 final | deterministic | −0.088 | 900 / 1462 (62 %) | −0.039 m/s | 1.956 rad/s |
| F2 final | stochastic | −0.241 | 8134 / 17813 (46 %) | −0.055 m/s | 2.767 rad/s |

(F1 final: above 0 in 1 of 583 steps. Run E final: in 18,361 of 20,000.)

**Extra check, not asked for: F2 final with stochastic actions** (actions sampled from the policy's noise, as in training, instead of always the mean action; `deterministic=False`, `model.set_random_seed(0)`; read-only, no file written):

| | F2 final, deterministic | F2 final, stochastic |
|---|---|---|
| Length | 1.46 s | 17.81 s |
| Falls | 20/20 | 3/20 |
| Forward velocity | +0.485 m/s | +0.586 m/s |
| Yaw rate | 1.409 rad/s | 1.295 rad/s |
| Real walking | 0/20 | 17/20 |
| Speed by band (0.50–0.67 / 0.67–0.83 / 0.83–1.00) | +0.436 / +0.488 / +0.623 m/s | +0.489 / +0.691 / +0.595 m/s (1 fall in each band) |
| FL / FR / RL / RR on the ground | 68.1 / 91.4 / 51.8 / 6.2 % | 57.7 / 94.8 / 68.4 / 4.6 % |
| Lifts per s (FL / FR / RL / RR) | 4.34 / 1.16 / 2.19 / 1.03 | 7.58 / 1.42 / 4.89 / 1.29 |
| Air time per landing (FL / FR / RL / RR) | 0.070 / 0.074 / 0.206 / 0.105 s | 0.056 / 0.036 / 0.064 / 0.737 s |
| Feet down 4/3/2/1/0 (% of time) | 0.8 / 41.5 / 38.2 / 13.3 / 6.2 | 1.3 / 38.1 / 46.4 / 13.2 / 1.0 |
| Both diagonal pairs agree | 16.3 % | 28.5 % |
| Heading change / start-to-end / distance travelled | −0.99 rad / 0.56 m / 0.84 m | −19.45 rad / 1.36 m / 11.63 m |

Notes:
- **F2 learned to move, but only with action noise.** With the mean action (the standard evaluation) the final model falls in every episode within about 1.5 s. With sampled actions, as in training, it lasts 17.81 s on average and 17 of 20 episodes count as real walking. Training's ep_len_mean of 780.8 matches the stochastic result, not the deterministic one.
- **Still three-legged, now on the other side.** At 1M F2 stood still on three legs with the rear-right foot up (on the ground 1.4 %). At final (stochastic) the rear-right foot is on the ground only 4.6 % of the time; in Run E it was the rear-left foot (0.9 %). Both diagonal pairs agree 28.5 % of the time (Run E 2.1 %).
- **More turning than Run E.** Stochastic F2 final: heading change −19.45 rad per episode on average (Run E: −10.23 rad), ending 1.36 m from the start after 11.63 m.
- The reward before clipping is positive on about half of the steps (46–62 %), far more than F1 (1 of 583) but less than Run E (92 %).
- Video: one 0.25× video of the final checkpoint (deterministic), first 3 episodes (30.0 s, 1873 frames, 62.5 fps, 2.9 MB), in `media/videos/ppo_flat_terrain_20261203-150111/`.
- Whether `target_kl` stopped any updates early: not checked.
- The stepping terms change graded reward content; the README must explain them.

## Code change: `--init-from` (fine-tuning)

**What it does** (`src/train.py` only): `--init-from <checkpoint .zip>` starts a new training run from a saved model instead of from a random network.
- It loads that model's network weights and its observation/reward normalization statistics from the matching `.pkl`, found the same way as in `evaluate.py` (`<run_id>_vecnormalize_<steps or final>.pkl`).
- Everything else comes from the new run: its config and `--set` values (env settings, reward weights, PPO settings).
- It is a new run: new run ID, its own results, model and TensorBoard folders, and a step counter that starts at 0. The optimizer (Adam) also starts fresh.
- The action noise (`log_std`) is part of the weights, so it continues from the parent. `algorithm.log_std_init` is not used in a fine-tuning run.
- The normalization statistics keep updating during training, as in any run.
- Before the run writes any file, it checks that the parent's network fits the new run: hidden layers, observation size (48) and action size (12). If not, it stops with an error such as:
  `--init-from: ppo_flat_terrain_20261203-114018_final.zip does not fit the new run's network: hidden layers: checkpoint [256, 256], new run [128, 128]`
- The run's `config.yaml` gets an `init_from:` block (checkpoint path and parent run ID). Its `summary.json` gets `init_from` and `parent_run_id`. The columns of `results/runs_index.csv` are unchanged.
- Without `--init-from`, nothing changes.

**How to use it** (example, not run): Run E's settings plus the three stepping terms, starting from Run E's final model:
```
python src/train.py --init-from models/ppo_flat_terrain_20261203-114018_final.zip \
  --timesteps 3000000 --save-every 100000 \
  --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 \
  --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 \
  --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' \
  --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 \
  --set env.reward_scales.feet_support=-0.5
```

**Why:** F1 and F2 started from scratch with the stepping terms on. The robot could not walk yet, so the stepping penalties made the reward negative before clipping on almost every step: F1 1 of 583 steps positive, F2 about 48 % at 1M steps. With clipping to 0 there was little or no learning signal. F1 fell in all 20 episodes; F2 stood still at 1M and fell in all 20 deterministic episodes at the end. Run E already walks, and with the planned stepping weights its reward before clipping was positive in 92 % of steps. So starting from Run E, the stepping terms only have to reshape a working gait.

**Checks** (all smoke-run files deleted afterwards):

| Check | Result |
|---|---|
| 1. Without `--init-from`, smoke run (32,768 steps, seed 42), before vs after the change | PASS: both logged rows identical in every compared column (first: ep_rew_mean 0.0156, ep_len_mean 50.98; second: 0.0118, 47.24) |
| 2. Run E final loaded through the new code path, 20 episodes, seed 0, deterministic, all stepping weights 0 | PASS: return 519.0583, 20.00 s, +0.6598 m/s, 0 % falls, yaw 0.6968 rad/s, the same as Run E's earlier evaluation; every episode's return, speed and fall matched to 4 decimals |
| 3. Smoke run with `--init-from` Run E final, lin_vel_x [0.5, 1.0], feet_air_time 1.0, diagonal_mismatch −0.2, feet_support −0.5 | PASS: finished; step counter 16,384 then 32,768; ep_len_mean 943 then 868.9; ep_rew_mean 213 then 205.7; action std 0.583. Share of steps with positive unclipped reward: not measured (training does not log it) |
| 4. Wrong shape (`--set "algorithm.policy_hidden_sizes=[128,128]"`) | PASS: stops with the error above, exit code 1, before any run folder is made |

Note: the smoke run in check 3 used the config file's PPO settings and tracking_sigma, not all of Run E's; it only tests that the path works.

## Run G: fine-tune Run E with the three stepping terms, `ppo_flat_terrain_20261203-170607`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261203-114018_final.zip --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 --set env.reward_scales.feet_support=-0.5` (with `MUJOCO_GL=egl` for this command only)
**Ran:** 3,014,656 further steps in 1274.9 s (2365 steps/s), git commit 8fa5358, `git_uncommitted_changes: false`
**Compared with:** Run E (`ppo_flat_terrain_20261203-114018`), its parent. Its `config.yaml` differs from Run E's only in the stepping settings (which did not exist when Run E ran; the unset ones keep their defaults) and the new `init_from` block; same seed 42.

| Setting | Before (Run E) | After | Reason |
|---|---|---|---|
| Starting point | random network | Run E's final model and its normalization statistics (`--init-from`) | F1 and F2 started from scratch: before the robot could walk, the stepping penalties made the reward before clipping negative, so clipping gave little or no signal. Run E already walks |
| env.reward_scales.feet_air_time | 0 | 1.0 | Ask for longer steps: Run E's front feet made short hops (about 0.04 s in the air) and its rear-left foot hardly touched the ground |
| env.reward_scales.diagonal_mismatch | 0 | −0.2 | Ask for a trot (diagonal feet moving together): in Run E both diagonal pairs agreed only 2.1 % of the time |
| env.reward_scales.feet_support | 0 | −0.5 | Penalize fewer than 2 feet on the ground, so the robot does not learn to hop |
| Training steps | 3M from scratch | 3M further steps (counter starts at 0) | Same length as Run E, F1 and F2 |

**Returns are not comparable** with Run E (different reward).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 240.939 | 933.4 | 2335 | 0.0136 | 0.185 | 0.0074 | 0.499 | 217 s |
| 1,015,808 | 313.809 | 904.1 | 2322 | 0.0160 | 0.211 | 0.0057 | 0.421 | 437 s |
| 1,507,328 | 408.298 | 980.6 | 2316 | 0.0164 | 0.208 | 0.0017 | 0.366 | 650 s |
| 2,015,232 | 472.804 | 1000.0 | 2325 | 0.0165 | 0.232 | 0.0010 | 0.328 | 866 s |
| 2,506,752 | 506.592 | 1000.0 | 2343 | 0.0179 | 0.231 | 0.0005 | 0.304 | 1069 s |
| 3,014,656 (last) | 525.384 | 1000.0 | 2365 | 0.0310 | 0.285 | 0.0003 | 0.286 | 1274 s |

The first logged update (32,768 steps) already had ep_len_mean 970.6 and ep_rew_mean 127.1. The lowest ep_len_mean in the whole run was 832.4, so it never came near 100. The action noise continued from Run E (std 0.585 at the start) and fell to 0.286.

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), commands 0.503–0.954 m/s from the run's config, the same 20 commands as Run E. Sideways velocity, roll/pitch rate, real walking and the unclipped reward come from the read-only measurement below; heading change and start-to-end distance from `scripts/gait_stats.py`. "Real walking" = no fall and forward velocity at least 70 % of the command. "Spin" = a non-falling episode with mean |yaw rate| above 0.3 rad/s.

| | Run E final | G 500k | G 1M | G 2M | G final |
|---|---|---|---|---|---|
| Length | 20.00 s | 18.08 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 10 % | 0 % | 0 % | 0 % |
| Forward velocity | +0.660 m/s | +0.676 m/s | +0.680 m/s | +0.643 m/s | +0.670 m/s |
| Stood still | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Yaw rate (mean \|rate\|) | 0.697 rad/s | 0.511 rad/s | 0.735 rad/s | 0.553 rad/s | **0.133 rad/s** |
| Spin episodes | not measured | 18/20 | 20/20 | 20/20 | **0/20** |
| Sideways velocity | −0.051 m/s | −0.020 m/s | −0.066 m/s | −0.044 m/s | −0.055 m/s |
| Roll/pitch rate | 1.077 rad/s | 1.282 rad/s | 0.926 rad/s | 0.960 rad/s | 0.676 rad/s |
| Speed, command 0.50–0.67 (9 episodes) | +0.478 m/s | +0.611 m/s | +0.560 m/s | +0.538 m/s | +0.561 m/s |
| Speed, command 0.67–0.83 (8 episodes) | +0.753 m/s | +0.738 m/s (1 fall) | +0.738 m/s | +0.689 m/s | +0.718 m/s |
| Speed, command 0.83–1.00 (3 episodes) | +0.956 m/s | +0.704 m/s (1 fall) | +0.884 m/s | +0.835 m/s | +0.869 m/s |
| Real walking | 20/20 | 18/20 | 20/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | −10.23 rad | −3.98 rad | −13.23 rad | −9.83 rad | **+0.82 rad** |
| Start-to-end distance | 2.28 m | 2.96 m | 1.09 m | 1.82 m | **12.20 m** |
| Distance travelled | not measured here | 13.13 m | 13.89 m | 13.11 m | 13.70 m |
| Steps with a positive sum before clipping (run's own weights) | 18,361/20,000 (92 %, Run E's weights) · 16,791/20,000 (84 %, Run G's weights) | 15,229/18,077 (84 %) | 16,387/20,000 (82 %) | 15,985/20,000 (80 %) | 15,759/20,000 (79 %) |
| Sum of terms before clipping, mean per step | +0.252 (Run G's weights) | +0.297 | +0.372 | +0.433 | +0.439 |

Gait (`scripts/gait_stats.py`, same 20 episodes):

| | Run E final | G 500k | G 1M | G 2M | G final |
|---|---|---|---|---|---|
| FL / FR / RL / RR on the ground | 92.6 / 95.3 / 0.9 / 99.6 % | 98.5 / 80.3 / 1.6 / 99.1 % | 97.1 / 46.8 / 19.0 / 99.5 % | 99.0 / 39.8 / 3.6 / 99.6 % | 99.0 / 40.1 / 13.4 / 99.4 % |
| Lifts per s (FL / FR / RL / RR) | 1.90 / 1.07 / 0.14 / 0.07 | 0.18 / 4.69 / 0.32 / 0.09 | 0.78 / 10.43 / 4.58 / 0.06 | 0.08 / 9.82 / 0.95 / 0.07 | 0.07 / 9.95 / 6.51 / 0.07 |
| Air time per landing (FL / FR / RL / RR) | 0.039 / 0.044 / 1.757 / 0.056 s | 0.081 / 0.042 / 1.798 / 0.070 s | 0.037 / 0.051 / 0.177 / 0.087 s | 0.120 / 0.061 / 0.738 / 0.058 s | 0.148 / 0.060 / 0.099 / 0.075 s |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 0.1 / 90.6 / 7.0 / 2.2 / 0.1 | 0.2 / 80.2 / 18.7 / 0.7 / 0.1 | 9.7 / 44.6 / 44.1 / 1.5 / 0.1 | 1.7 / 39.4 / 58.5 / 0.5 / 0.1 | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 |
| 3 or more feet down | 90.7 % | 80.4 % | 54.3 % | 41.1 % | 39.8 % |
| Both diagonal pairs agree | 2.1 % | 18.1 % | 52.8 % | 59.6 % | **71.9 %** |
| feet_air_time, mean per step | −0.013 | −0.020 | −0.053 | −0.036 | −0.058 |
| diagonal_mismatch, mean per step | −0.206 | −0.166 | −0.097 | −0.082 | −0.058 |
| feet_support, mean per step | −0.012 | −0.005 | −0.008 | −0.003 | −0.004 |
| tracking_lin_vel, mean per step (for comparison) | +0.925 | +0.948 | +0.945 | +0.955 | +0.951 |

Stepping terms are shown at Run G's weights (gait_stats' planned weights, the same values for these three). gait_stats also reports feet_slip and default_pose at their planned weights (−0.04, −0.05), which Run G did not use; they are in the gait JSON files.

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, Run G's own weights. Its deterministic numbers match the saved eval files (lengths, forward velocity, yaw rate). The Run E row "Run G's weights" is the same kind of measurement on Run E's final model with only the three weights changed (it walked the same: +0.6598 m/s).

**Extra check, not asked for in the standard evaluation: G final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | G final, deterministic | G final, stochastic |
|---|---|---|
| Length | 20.00 s | 19.02 s |
| Falls | 0/20 | 1/20 |
| Forward velocity | +0.670 m/s | +0.660 m/s |
| Yaw rate | 0.133 rad/s | 0.347 rad/s |
| Spin episodes | 0/20 | 19/20 |
| Sideways velocity | −0.055 m/s | −0.027 m/s |
| Roll/pitch rate | 0.676 rad/s | 1.044 rad/s |
| Real walking | 20/20 | 19/20 |
| Heading change / start-to-end | +0.82 rad / 12.20 m | +1.57 rad / 11.26 m |
| Speed by band | see above | +0.564 / +0.697 / +0.924 m/s (edges 0.667 / 0.833, so 9 / 9 / 2 episodes) |
| Steps with a positive sum before clipping | 15,759/20,000 (79 %) | 14,963/19,024 (79 %) |
| FL / FR / RL / RR on the ground | 99.0 / 40.1 / 13.4 / 99.4 % | 98.8 / 43.2 / 7.6 / 99.2 % |
| Lifts per s (FL / FR / RL / RR) | 0.07 / 9.95 / 6.51 / 0.07 | 0.14 / 10.23 / 2.94 / 0.11 |
| Air time per landing (FL / FR / RL / RR) | 0.148 / 0.060 / 0.099 / 0.075 s | 0.083 / 0.056 / 0.313 / 0.064 s |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 | 6.0 / 38.1 / 55.0 / 0.8 / 0.2 |
| Both diagonal pairs agree | 71.9 % | 60.5 % |

Notes:
- **Best so far on the standard evaluation.** G final keeps Run E's 0 % falls, 20/20 real walking and speed (+0.670 against +0.660 m/s). It hardly turns: yaw rate 0.133 rad/s against 0.697, heading change +0.82 rad against −10.23, and it ends 12.20 m from the start after 13.70 m travelled (Run E: 2.28 m).
- **More diagonal stepping, but not a full trot.** Both diagonal pairs agree 71.9 % of the time (Run E 2.1 %). By foot: FL (99.0 %) and RR (99.4 %) stay on the ground almost all the time, while FR (40.1 %) and RL (13.4 %) lift often (9.95 and 6.51 lifts per second). So one diagonal pair (FR+RL) steps and the other (FL+RR) stays down. RL is now on the ground 13.4 % of the time (Run E 0.9 %), but it is still in the air most of the time.
- **Not steady over training.** Turning went 0.511 → 0.735 → 0.553 → 0.133 rad/s at 500k / 1M / 2M / final, and RL on the ground went 1.6 → 19.0 → 3.6 → 13.4 %. The 500k checkpoint fell in 2 of 20 episodes.
- **The last update had approx_kl 0.031** (target_kl 0.02); SB3 stops an update's epochs early when approx_kl passes 1.5 × target_kl = 0.03. Whether that happened in other updates: not checked.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 9.0 MB), in `media/videos/ppo_flat_terrain_20261203-170607/`. The final did not look worse than 2M in the numbers, so no 2M video was recorded.
- Band edges: the table above uses Run E's edges (0.67 / 0.83), so the 0.831 m/s command is in the top band.
- **Correction to the `--init-from` section above:** it says Run E's reward before clipping was positive in 92 % of steps "with the planned stepping weights". That 92 % (18,361/20,000) was measured with Run E's own weights (no stepping terms). With Run G's three weights it is 84 % (16,791/20,000).
- These terms and the two-stage training (Run E, then fine-tuning) change graded content; the README must explain them.

### My video observations

- The front two legs move and try to take steps, but they do not look like proper steps; they skip.
- The body is tilted to the left: the right side is up and the left side is down.
- Only the right rear leg does not work; it stays still the whole time.
- All the other feet skip instead of taking steps.
- The body is low, close to the ground. The robot is not standing up straight; it should stand up and walk like a dog.
- (Added after watching Run I.) The same low body is seen in Run G: it stays low and never rises by itself.

## Run H: fine-tune Run G with feet_slip and default_pose, `ppo_flat_terrain_20261203-190350`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261203-170607_final.zip --timesteps 2000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 --set env.reward_scales.feet_support=-0.5 --set env.reward_scales.feet_slip=-0.04 --set env.reward_scales.default_pose=-0.05` (with `MUJOCO_GL=egl` for this command only)
**Ran:** 2,015,232 further steps in 744.8 s (2706 steps/s), git commit fa3145e, `git_uncommitted_changes: true`. The only uncommitted change when training started was my Run G video observations in this file (`results/SETTINGS_CHANGES.md`); no code or config file was changed.
**Compared with:** Run G (`ppo_flat_terrain_20261203-170607`), its parent. Its `config.yaml` differs from Run G's only in the two weights below, `total_timesteps` and the `init_from` block; same seed 42.

| Setting | Before (Run G) | After | Reason |
|---|---|---|---|
| Starting point | Run E's final model | Run G's final model and its normalization statistics (`--init-from`) | Run G was the best model so far |
| env.reward_scales.feet_slip | 0 | −0.04 | The Run G video showed skipping instead of steps; this penalizes feet that slide while on the ground |
| env.reward_scales.default_pose | 0 | −0.05 | The Run G video showed a low body, a left tilt and a rear-right leg that stays still; this pulls the joints towards the standing pose |
| Training steps | 3M | 2M further steps (counter starts at 0) | A shorter second fine-tuning stage |

**Returns are not comparable** with Run G (different reward).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 360.845 | 990.3 | 2671 | 0.0259 | 0.260 | 0.0005 | 0.277 | 190 s |
| 1,015,808 | 385.021 | 1000.0 | 2653 | 0.0184 | 0.241 | 0.0004 | 0.263 | 382 s |
| 1,507,328 | 393.832 | 1000.0 | 2675 | 0.0242 | 0.272 | 0.0003 | 0.253 | 563 s |
| 2,015,232 (last) | 399.631 | 1000.0 | 2706 | 0.0238 | 0.261 | 0.0003 | 0.249 | 744 s |

The first logged update (32,768 steps) had ep_len_mean 970.5 and ep_rew_mean 343.9. The lowest ep_len_mean in the run was 951.2. Action std went from 0.286 to 0.249.

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), the same 20 commands (0.503–0.954 m/s) as Run E and Run G. The rows from sideways velocity down to roll angle, except heading change and start-to-end (from `scripts/gait_stats.py`), come from the read-only measurement below. "Real walking" = no fall and forward velocity at least 70 % of the command. "Spin" = a non-falling episode with mean |yaw rate| above 0.3 rad/s. Speed bands use Run E's edges (0.67 / 0.83).

| | Run G final | H 500k | H 1M | H final |
|---|---|---|---|---|
| Length | 20.00 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % | 0 % |
| Forward velocity | +0.670 m/s | +0.622 m/s | +0.643 m/s | +0.657 m/s |
| Stood still | 0/20 | 0/20 | 0/20 | 0/20 |
| Yaw rate (mean \|rate\|) | 0.133 rad/s | 0.208 rad/s | 0.265 rad/s | 0.208 rad/s |
| Spin episodes | 0/20 | 2/20 | 6/20 | 5/20 |
| Sideways velocity | −0.055 m/s | −0.035 m/s | −0.062 m/s | −0.058 m/s |
| Roll/pitch rate | 0.676 rad/s | 0.742 rad/s | 0.638 rad/s | 0.684 rad/s |
| Speed, command 0.50–0.67 (9 episodes) | +0.561 m/s | +0.509 m/s | +0.525 m/s | +0.543 m/s |
| Speed, command 0.67–0.83 (8 episodes) | +0.718 m/s | +0.674 m/s | +0.697 m/s | +0.710 m/s |
| Speed, command 0.83–1.00 (3 episodes) | +0.869 m/s | +0.826 m/s | +0.853 m/s | +0.858 m/s |
| Real walking | 20/20 | 20/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | +0.82 rad | +2.22 rad | +4.32 rad | +2.95 rad |
| Start-to-end distance | 12.20 m | 9.26 m | 5.71 m | 8.19 m |
| Distance travelled | 13.70 m | 12.73 m | 13.19 m | 13.45 m |
| Steps with a positive sum before clipping (own weights) | 15,759/20,000 (79 %, Run G's weights) · 14,944/20,000 (75 %, Run H's weights) | 14,833/20,000 (74 %) | 14,940/20,000 (75 %) | 14,945/20,000 (75 %) |
| Sum of terms before clipping, mean per step | +0.439 (Run G's weights) · +0.228 (Run H's weights) | +0.220 | +0.225 | +0.236 |
| FL / FR / RL / RR on the ground | 99.0 / 40.1 / 13.4 / 99.4 % | 99.0 / 43.7 / 7.4 / 99.6 % | 99.0 / 40.2 / 5.5 / 99.5 % | 98.9 / 39.5 / 2.2 / 99.7 % |
| Lifts per s (FL / FR / RL / RR) | 0.07 / 9.95 / 6.51 / 0.07 | 0.07 / 10.07 / 3.44 / 0.06 | 0.07 / 9.94 / 2.44 / 0.06 | 0.07 / 9.79 / 0.82 / 0.07 |
| Air time per landing (FL / FR / RL / RR) | 0.148 / 0.060 / 0.099 / 0.075 s | 0.139 / 0.056 / 0.270 / 0.070 s | 0.135 / 0.060 / 0.291 / 0.079 s | 0.159 / 0.062 / 0.967 / 0.037 s |
| **(a) Real steps per s** (landings after more than 0.1 s in the air; FL / FR / RL / RR) | 0.05 / 0.04 / 1.07 / 0.02 | 0.05 / 0.04 / 2.58 / 0.01 | 0.05 / 0.05 / 2.08 / 0.02 | 0.05 / 0.05 / 0.63 / 0.00 |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 | 6.8 / 36.8 / 55.7 / 0.6 / 0.0 | 4.8 / 35.2 / 59.3 / 0.6 / 0.1 | 1.5 / 38.0 / 60.0 / 0.4 / 0.1 |
| 3 or more feet down | 39.8 % | 43.6 % | 40.0 % | 39.5 % |
| Both diagonal pairs agree | 71.9 % | 62.0 % | 63.7 % | 60.9 % |
| **(b) FL on the ground / RR on the ground / both at once** | 99.0 / 99.4 / 98.7 % | 99.0 / 99.6 / 98.7 % | 99.0 / 99.5 / 98.7 % | 98.9 / 99.7 / 98.8 % |
| **(c) Mean trunk height** (standing pose 0.27 m) | 0.180 m | 0.186 m | 0.187 m | 0.186 m |
| **(c) Mean roll angle** (negative = left side down) | −6.79° | −5.79° | −5.86° | −5.26° |
| feet_air_time, mean per step | −0.058 | −0.039 | −0.037 | −0.035 |
| diagonal_mismatch, mean per step | −0.058 | −0.077 | −0.074 | −0.079 |
| feet_support, mean per step | −0.004 | −0.004 | −0.004 | −0.003 |
| feet_slip, mean per step (at −0.04) | −0.072 | −0.062 | −0.058 | −0.059 |
| default_pose, mean per step (at −0.05) | −0.139 | −0.134 | −0.133 | −0.133 |
| tracking_lin_vel, mean per step (for comparison) | +0.951 | +0.936 | +0.934 | +0.946 |

All stepping terms are shown at Run H's weights, also for Run G (which did not use feet_slip or default_pose). Trunk height is the trunk's height above the floor (`qpos[2]`); the minimum in each set of 20 episodes was 0.172–0.178 m, and the maximum (0.290–0.301 m) is at the start of an episode. The roll angle comes from the trunk's orientation; a positive roll would mean the left side is up.

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own weights (Run G also measured with Run H's weights). Its deterministic numbers match the saved eval files (length, forward velocity, yaw rate, heading change, start-to-end distance).

**Extra check, not part of the standard evaluation: H final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | H final, deterministic | H final, stochastic |
|---|---|---|
| Falls | 0/20 | 0/20 |
| Forward velocity | +0.657 m/s | +0.669 m/s |
| Real walking | 20/20 | 20/20 |
| Yaw rate / spin episodes | 0.208 rad/s / 5 of 20 | 0.388 rad/s / 14 of 20 |
| Heading change / start-to-end | +2.95 rad / 8.19 m | +6.54 rad / 3.67 m |
| Sideways velocity / roll/pitch rate | −0.058 m/s / 0.684 rad/s | −0.047 m/s / 0.849 rad/s |
| Speed by band | +0.543 / +0.710 / +0.858 m/s | +0.559 / +0.719 / +0.864 m/s |
| Steps with a positive sum before clipping | 14,945/20,000 (75 %) | 14,485/20,000 (72 %) |
| FL / FR / RL / RR on the ground | 98.9 / 39.5 / 2.2 / 99.7 % | 98.8 / 40.3 / 3.3 / 99.5 % |
| Lifts per s | 0.07 / 9.79 / 0.82 / 0.07 | 0.11 / 9.73 / 1.30 / 0.11 |
| Real steps per s | 0.05 / 0.05 / 0.63 / 0.00 | 0.05 / 0.05 / 1.01 / 0.01 |
| Feet down 4 / 3 / 2 / 1 / 0 | 1.5 / 38.0 / 60.0 / 0.4 / 0.1 | 2.6 / 37.6 / 59.1 / 0.6 / 0.1 |
| Diagonal pairs agree | 60.9 % | 61.1 % |
| Trunk height / roll angle | 0.186 m / −5.26° | 0.187 m / −5.20° |

Notes:
- **The two new terms changed little.** The body stayed low (0.186 m against 0.180 m in Run G; standing pose 0.27 m) and tilted to the left (−5.26° against −6.79°). The default_pose term per step went from −0.139 (Run G, measured) to −0.133.
- **FL and RR still stay on the ground** 98.8 % of the time together (Run G 98.7 %), with 0.05 and 0.00 real steps per second.
- **Few real steps.** FR lifts about 10 times per second, but almost all of these lifts are under 0.1 s in the air (0.05 real steps per s). RL lifted less in H final (0.82 per s, on the ground 2.2 %) than in Run G (6.51 per s, 13.4 %).
- **Worse than Run G on the standard numbers:** diagonal agreement 60.9 % (Run G 71.9 %), more turning (0.208 against 0.133 rad/s; it now turns counter-clockwise, heading +2.95 rad) and a shorter start-to-end distance (8.19 against 12.20 m). Falls, real walking and speed stayed about the same.
- approx_kl was 0.0238–0.0259 at three of the four milestones, above target_kl 0.02 but below the early-stop point (0.03). Whether any update stopped early: not checked.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 9.0 MB), in `media/videos/ppo_flat_terrain_20261203-190350/`.
- These terms and the fine-tuning stages change graded content; the README must explain them.

### My video observations


## Code change: body-height and foot-stuck terms

**What was added** (`src/envs/quadruped_env.py`, `configs/train_config.yaml`, `scripts/gait_stats.py`): two new reward terms. Each is multiplied by its weight, added like the other terms, and reported in `info["reward_terms"]`. The observation is unchanged (48 values), so old checkpoints still load. feet_air_time and all other terms are unchanged.

| Term | What it measures | Default weight | Planned starting weight |
|---|---|---|---|
| base_height | \|trunk height above the floor − base_height_target\| in metres (trunk height = `qpos[2]`, the trunk's world z) | 0 | −3.0 |
| feet_stance_time | Per foot: min(max(0, time continuously on the ground − stance_limit), stance_cap), summed over the four feet. 0 when the forward command is at or below air_time_min_command (the same gate as feet_air_time) | 0 | −0.1 |

New env settings (accepted by `--set`): `base_height_target` 0.27 m (the Go1 standing pose; the trunk height in the model's `home` keyframe), `stance_limit` 0.5 s, `stance_cap` 1.0 s. The stance timer is kept per foot inside the existing contact/timer update (`_update_feet`). It counts whole policy steps (0.02 s each), so 25 steps is exactly 0.5 s. It restarts at 0 when the foot lifts and in `reset()`.

`scripts/gait_stats.py` now also reports the mean trunk height, the mean roll angle in degrees (negative = left side down) and the two new terms at their planned weights. All earlier outputs are unchanged.

**Nothing changes by default.** Both new weights are 0.

**Reason:** in Run H (final, deterministic) the body stayed low at 0.186 m against 0.27 m standing, tilted to the left by about −5° (−5.26°), and FL and RR were on the ground about 99 % of the time (98.8 % both at once). The small default_pose penalty (−0.05) was paid, not fixed: its size per step only went from −0.139 (Run G) to −0.133. base_height asks directly for a standing-height body. feet_stance_time makes a foot that stays down for more than 0.5 s cost more and more, which is aimed at the FL and RR feet that never lift.

**Checks:**

| Check | Result |
|---|---|
| 1. Old env (`git show HEAD`) against the new env, seed 0, the same 200 random actions: constructor defaults, the config file, Run G's config | PASS: max difference 0.0 in observations, rewards and all old reward terms; end flags identical (1 episode end in each) |
| 2. `--set` for base_height −3.0, feet_stance_time −0.1, base_height_target, stance_limit, stance_cap | PASS: accepted and passed to the env; misspelled `base_hieght` and `stance_limitt` rejected |
| 3. Standing robot, zero action, 100 steps (all 4 feet down) | PASS: with command 0.5 m/s, feet_stance_time (unweighted) is 0 for steps 1–25 (0.50 s), first above 0 at step 26, 2.0 at step 50, 4.0 (cap, 4 feet × 1.0) from step 75. With command 0.1 (at the gate) and 0.0, it is 0 at every step. base_height = 0.0042 at step 100: trunk height 0.2658 m, \|0.2658 − 0.27\| = 0.0042 |
| 4. Stance timer with fake contact sequences (one foot) | PASS: down 10 steps 0.0; 25 steps 0.0; 40 steps 0.300; 75 and 100 steps 1.000 (capped); after a lift the timer is 0, then 0.02 s on the next step down; at the gate it stays 0 |
| 5. `python scripts/check_env.py` | PASS: API check ok, 48 observations, 12 actions |
| 6. Run G final, 20 episodes, seed 0, deterministic, planned weights | Mean per step (weighted): base_height −0.271, feet_stance_time −0.188 (tracking_lin_vel +0.951). Reward before clipping above 0: 11,944/20,000 steps (**59.7 %**) with Run G's weights plus the two new ones, against 15,759/20,000 (78.8 %) with Run G's weights only. Below the 60 % mark; see note |
| 7. Smoke fine-tune: `--init-from` Run G final, 32,768 steps, Run G's settings plus the two new weights at planned values | PASS: finished. ep_len_mean 942.8 then 970.5; ep_rew_mean 197.0 then 202.41. Smoke files deleted afterwards |
| gait_stats on Run G final | Old numbers unchanged (RL on the ground 13.4 %, 3+ feet down 39.8 %, diagonal pairs agree 71.9 %). New: trunk height 0.180 m, roll −6.79°, base_height −0.271, feet_stance_time −0.188 per step. Test output deleted; the committed Run G gait file was not touched |

Notes:
- **Check 6 is just below 60 %.** Smaller weights computed on the same 20 episodes (not trained): base_height −1.5 with feet_stance_time −0.05 gives 78.7 % above 0; −1.0 with −0.03 gives 78.7 %; −1.5 with −0.1 gives 69.6 %; −3.0 with −0.05 gives 62.7 %. The planned values were not changed.
- **First version of the stance timer:** it added 0.02 s per step, and 25 additions gave 0.5000000000000001 s, so the term was 1e-16 instead of 0 at exactly 0.5 s. It now counts whole steps. Checks 1, 3 and 4 were run again after that change.
- **Speed:** one env step on one core went from 2601–2658 to 2304–2620 random-action steps/s (4 timings each, alternating old and new). The effect on training speed is not measured.
- These terms change graded reward content; the README must explain them once they are used.

## Run I: fine-tune Run G with base_height and feet_stance_time, `ppo_flat_terrain_20261203-211808`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261203-170607_final.zip --timesteps 2000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 --set env.reward_scales.feet_support=-0.5 --set env.reward_scales.base_height=-3.0 --set env.reward_scales.feet_stance_time=-0.1` (with `MUJOCO_GL=egl` for this command only). feet_slip and default_pose stay 0, as in Run G.
**Ran:** 2,015,232 further steps in 773.3 s (2606 steps/s), git commit 47ee21e, `git_uncommitted_changes: false`
**Compared with:** Run G (`ppo_flat_terrain_20261203-170607`), its parent. Its `config.yaml` differs from Run G's only in the new settings (base_height_target 0.27, stance_limit 0.5, stance_cap 1.0; defaults, which did not exist when Run G ran), the two weights below, `total_timesteps` and the `init_from` block; same seed 42.

| Setting | Before (Run G) | After | Reason |
|---|---|---|---|
| Starting point | Run E's final model | Run G's final model and its normalization statistics (`--init-from`) | Run G was the best model so far |
| env.reward_scales.base_height | 0 | −3.0 | In Run H the body stayed low (0.186 m against 0.27 m standing) and tilted left; the small default_pose penalty was paid, not fixed |
| env.reward_scales.feet_stance_time | 0 | −0.1 | In Run H the FL and RR feet were on the ground about 99 % of the time |
| Training steps | 3M | 2M further steps (counter starts at 0) | Same length as Run H |

**Returns are not comparable** with Run G (different reward). With these weights, Run G's own final model had the reward above 0 before clipping on 59.7 % of steps (measured before this run).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 111.282 | 990.1 | 2819 | 0.0264 | 0.244 | 0.0154 | 0.285 | 180 s |
| 1,015,808 | 94.437 | 981.1 | 2707 | 0.0243 | 0.276 | 0.0016 | 0.281 | 375 s |
| 1,507,328 | 150.822 | 980.7 | 2651 | 0.0242 | 0.277 | 0.0012 | 0.269 | 568 s |
| 2,015,232 (last) | 177.555 | 990.2 | 2611 | 0.0195 | 0.280 | 0.0011 | 0.257 | 771 s |

The first logged update (32,768 steps) had ep_rew_mean 202.4 and ep_len_mean 970.5. ep_rew_mean then fell below 100 at 540,672 steps (98.2) and stayed below 100 in 32 of 122 updates, lowest 37.2 at 802,816 steps, before rising to 177.6. ep_len_mean never fell below 951.4.

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), the same 20 commands (0.503–0.954 m/s) as Runs E, G and H. Heading change, start-to-end, trunk height, roll angle and the term sizes come from `scripts/gait_stats.py`; sideways velocity, roll/pitch rate, speed bands, real walking, spin, real steps and the unclipped reward from the read-only measurement below. "Real walking" = no fall and forward velocity at least 70 % of the command. "Spin" = a non-falling episode with mean |yaw rate| above 0.3 rad/s. Speed bands use Run E's edges (0.67 / 0.83).

| | Run G final | I 500k | I 1M | I final |
|---|---|---|---|---|
| Length | 20.00 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % | 0 % |
| Forward velocity | +0.670 m/s | +0.536 m/s | +0.592 m/s | +0.660 m/s |
| Stood still | 0/20 | 0/20 | 0/20 | 0/20 |
| Yaw rate (mean \|rate\|) | 0.133 rad/s | 0.304 rad/s | 0.382 rad/s | **0.516 rad/s** |
| Spin episodes | 0/20 | 11/20 | 20/20 | 20/20 |
| Sideways velocity | −0.055 m/s | +0.026 m/s | +0.013 m/s | −0.010 m/s |
| Roll/pitch rate | 0.676 rad/s | 1.105 rad/s | 1.216 rad/s | 1.010 rad/s |
| Speed, command 0.50–0.67 (9 episodes) | +0.561 m/s | +0.414 m/s | +0.487 m/s | +0.541 m/s |
| Speed, command 0.67–0.83 (8 episodes) | +0.718 m/s | +0.597 m/s | +0.636 m/s | +0.713 m/s |
| Speed, command 0.83–1.00 (3 episodes) | +0.869 m/s | +0.743 m/s | +0.786 m/s | +0.875 m/s |
| Real walking | 20/20 | 18/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | +0.82 rad | +3.38 rad | +6.63 rad | **+9.55 rad** |
| Start-to-end distance | 12.20 m | 7.72 m | 1.42 m | **2.38 m** |
| Distance travelled | 13.70 m | 10.96 m | 12.17 m | 13.55 m |
| Steps with a positive sum before clipping (own weights) | 15,759/20,000 (78.8 %, Run G's weights) · 11,944/20,000 (59.7 %, Run I's weights) | 8,421/20,000 (42.1 %) | 7,556/20,000 (37.8 %) | 11,528/20,000 (57.6 %) |
| Sum of terms before clipping, mean per step | +0.439 (Run G's weights) · −0.020 (Run I's weights) | −0.229 | −0.263 | −0.160 |
| FL / FR / RL / RR on the ground | 99.0 / 40.1 / 13.4 / 99.4 % | 95.4 / 57.2 / 28.5 / 99.6 % | 97.3 / 71.4 / 11.2 / 99.1 % | 98.0 / 40.6 / 3.7 / 99.5 % |
| Lifts per s (FL / FR / RL / RR) | 0.07 / 9.95 / 6.51 / 0.07 | 1.46 / 9.62 / 8.88 / 0.07 | 0.41 / 7.03 / 3.08 / 0.10 | 0.32 / 9.54 / 1.26 / 0.08 |
| Air time per landing (FL / FR / RL / RR) | 0.148 / 0.060 / 0.099 / 0.075 s | 0.031 / 0.044 / 0.081 / 0.053 s | 0.065 / 0.041 / 0.287 / 0.081 s | 0.062 / 0.062 / 0.758 / 0.065 s |
| Real steps per s (air time over 0.1 s; FL / FR / RL / RR) | 0.05 / 0.04 / 1.07 / 0.02 | 0.06 / 0.08 / 0.90 / 0.01 | 0.07 / 0.08 / 1.64 / 0.04 | 0.06 / 0.12 / 1.07 / 0.02 |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 | 19.5 / 44.5 / 33.3 / 2.6 / 0.1 | 7.0 / 66.8 / 24.4 / 1.6 / 0.1 | 2.2 / 38.5 / 58.2 / 1.0 / 0.1 |
| 3 or more feet down | 39.8 % | 64.0 % | 73.8 % | 40.7 % |
| Both diagonal pairs agree | 71.9 % | 51.0 % | 30.5 % | 59.7 % |
| FL and RR both on the ground | 98.7 % | 95.2 % | 96.9 % | 97.8 % |
| Mean trunk height (standing 0.27 m) | 0.180 m | 0.175 m | 0.171 m | **0.180 m** |
| Mean roll angle (negative = left side down) | −6.79° | −4.75° | −4.39° | −6.07° |
| feet_air_time, mean per step | −0.058 | −0.076 | −0.033 | −0.034 |
| diagonal_mismatch, mean per step | −0.058 | −0.102 | −0.141 | −0.082 |
| feet_support, mean per step | −0.004 | −0.014 | −0.009 | −0.006 |
| base_height, mean per step | −0.271 | −0.286 | −0.298 | −0.270 |
| feet_stance_time, mean per step | −0.188 | −0.131 | −0.170 | −0.170 |
| feet_slip, mean per step (at −0.04, not used in Run I) | −0.072 | −0.080 | −0.099 | −0.113 |
| default_pose, mean per step (at −0.05, not used in Run I) | −0.139 | −0.138 | −0.134 | −0.129 |
| tracking_lin_vel, mean per step (for comparison) | +0.951 | +0.884 | +0.918 | +0.945 |

Term sizes are at gait_stats' planned weights, which equal Run I's weights for the five terms it used. The lowest trunk height in each set of 20 episodes was 0.154–0.160 m (Run I).

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own weights (Run G also with Run I's weights). Its deterministic numbers match the saved eval files (length, forward velocity, yaw rate, heading change, start-to-end distance).

**Extra check, not part of the standard evaluation: I final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | I final, deterministic | I final, stochastic |
|---|---|---|
| Falls | 0/20 | 0/20 |
| Forward velocity | +0.660 m/s | +0.667 m/s |
| Real walking / spin episodes | 20/20 / 20 of 20 | 20/20 / 20 of 20 |
| Yaw rate | 0.516 rad/s | 0.648 rad/s |
| Heading change / start-to-end | +9.55 rad / 2.38 m | +11.74 rad / 1.69 m |
| Sideways velocity / roll/pitch rate | −0.010 m/s / 1.010 rad/s | −0.007 m/s / 1.216 rad/s |
| Speed by band | +0.541 / +0.713 / +0.875 m/s | +0.554 / +0.714 / +0.878 m/s |
| Steps with a positive sum before clipping | 11,528/20,000 (57.6 %) | 11,152/20,000 (55.8 %) |
| FL / FR / RL / RR on the ground | 98.0 / 40.6 / 3.7 / 99.5 % | 97.0 / 40.2 / 6.4 / 98.0 % |
| Real steps per s | 0.06 / 0.12 / 1.07 / 0.02 | 0.06 / 0.27 / 1.55 / 0.03 |
| Feet down 4 / 3 / 2 / 1 / 0 | 2.2 / 38.5 / 58.2 / 1.0 / 0.1 | 4.2 / 36.5 / 56.3 / 2.8 / 0.2 |
| Diagonal pairs agree / FL and RR both down | 59.7 % / 97.8 % | 59.4 % / 95.5 % |
| Trunk height / roll angle | 0.180 m / −6.07° | 0.181 m / −6.45° |

Notes:
- **The body did not rise.** Mean trunk height 0.180 m in I final, the same as Run G (0.180 m); it was lower at 500k (0.175 m) and 1M (0.171 m). The base_height cost per step stayed the same (−0.271 in Run G, −0.270 in I final): it was paid, not fixed, like default_pose in Run H. The left tilt stayed (−6.07° against −6.79°).
- **FL and RR still stay down:** both on the ground 97.8 % of the time (Run G 98.7 %). At 500k FL lifted more (1.46 per s, on the ground 95.4 %), but those were short lifts (0.031 s), and by the final it was back to 0.32 per s.
- **More turning.** All 20 final episodes spin (Run G: 0). Yaw rate 0.516 rad/s against 0.133, heading change +9.55 rad (counter-clockwise), and it ends only 2.38 m from the start after 13.55 m travelled (Run G 12.20 m).
- **Training dip.** The reward before clipping was below 0 on most steps at 500k and 1M (42.1 % and 37.8 % positive). ep_rew_mean dropped to 37.2 at 802,816 steps and then recovered to 177.6; the episodes kept lasting almost the full 20 s.
- Still no falls and the same forward speed as Run G (+0.660 against +0.670 m/s).
- No 500k or 1M video: neither was clearly better than the final in the numbers. 500k turned less (0.304 rad/s) and ended further from the start (7.72 m), but walked slower (+0.536 m/s), sat lower (0.175 m), and 2 of its 20 episodes were not real walking.
- approx_kl was 0.024–0.026 at three of the four milestones (target_kl 0.02; early stop at 0.03). Whether any update stopped early: not checked.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 9.2 MB), in `media/videos/ppo_flat_terrain_20261203-211808/`.
- These terms and the fine-tuning stages change graded content; the README must explain them.

### My video observations

- In both Run G and Run I the body stays low and never rises by itself.
- In Run I it is worse, and the body is tilted.
- In Run I the right back leg moves a little, but it is not proper walking.
- In Run I it makes a slow circle: every few steps it turns a bit to the left.
- In Run I the front legs are twisted toward the center, so it is not stable.
- What I expect: legs firm, straight and extended, and the body level, as in the standing pose.

## Joint-angle check (Runs G and I)

Read-only check with the new script `scripts/joint_stats.py` (prints only; writes no files): Run G final and Run I final, 20 episodes, seed 0, deterministic, each run's own config (the same 20 commands as before). Command: `python scripts/joint_stats.py --checkpoint models/<run_id>_final.zip`.

**Settings (the same for both runs, read from the env):** action_scale 0.5 rad per action unit, and actions are clipped to [−1, 1]. So a joint target can be at most ±0.5 rad (±28.6°) from the standing pose. kp 100 N m/rad on every joint (MuJoCo position actuators, with no kv of their own). The damping ("kd") comes from the joints themselves: 1 N m s/rad for the hip (side-swing) joints and 2 for the thigh and calf joints. Torque limits: 23.7 N m (hip, thigh) and 35.55 N m (calf). Joint signs: hip > 0 moves the foot to the robot's left (outward for left legs, inward for right legs); thigh > 0 swings the foot backward (the standing pose is already +51.6°); calf is the knee bend (more negative = more bent).

Columns: angle in degrees; "diff" = mean − standing; "target" = mean joint target the policy asks for (standing + 0.5 × action); "at limit" = share of steps with |action| ≥ 0.99; "torque at limit" = share of steps with the motor at its torque limit.

**Run G final** (`ppo_flat_terrain_20261203-170607`)

| Joint | Standing | Mean | Std | Diff | Target | Mean \|action\| | Action at limit | Mean \|torque\| | Torque at limit |
|---|---|---|---|---|---|---|---|---|---|
| FR_hip | 0.0 | −27.8 | 3.5 | −27.8 | −21.6 | 0.84 | 79.5 % | 7.9 N m | 20.3 % |
| FR_thigh | 51.6 | 78.7 | 2.6 | +27.1 | 66.5 | 0.69 | 60.2 % | 11.0 N m | 39.8 % |
| FR_calf | −103.1 | −83.9 | 5.1 | +19.3 | −82.3 | 0.73 | 40.1 % | 12.0 N m | 0.1 % |
| FL_hip | 0.0 | 30.6 | 1.6 | +30.6 | 28.2 | 0.98 | 90.8 % | 4.3 N m | 0.1 % |
| FL_thigh | 51.6 | 84.3 | 4.4 | **+32.8** | 79.7 | 0.99 | 97.6 % | 8.3 N m | 0.6 % |
| FL_calf | −103.1 | −118.2 | 3.0 | −15.1 | −113.7 | 0.53 | 0.0 % | 13.6 N m | 19.6 % |
| RR_hip | 0.0 | 29.0 | 2.0 | +29.0 | 28.5 | 1.00 | 99.1 % | 1.0 N m | 0.2 % |
| RR_thigh | 51.6 | 82.4 | 1.7 | **+30.8** | 80.2 | 1.00 | 99.4 % | 4.1 N m | 0.3 % |
| RR_calf | −103.1 | −73.3 | 3.1 | +29.9 | −74.7 | 0.99 | 99.0 % | 2.8 N m | 0.2 % |
| RL_hip | 0.0 | 28.2 | 1.0 | +28.2 | 28.6 | 1.00 | 99.6 % | 1.2 N m | 0.2 % |
| RL_thigh | 51.6 | 76.9 | 3.6 | +25.3 | 77.3 | 0.90 | 79.2 % | 7.5 N m | 0.5 % |
| RL_calf | −103.1 | −74.7 | 1.9 | +28.5 | −74.6 | 1.00 | 99.4 % | 0.8 N m | 0.0 % |

Largest differences from standing: **FL_thigh +32.8°, RR_thigh +30.8°, FL_hip +30.6°**.

**Run I final** (`ppo_flat_terrain_20261203-211808`)

| Joint | Standing | Mean | Std | Diff | Target | Mean \|action\| | Action at limit | Mean \|torque\| | Torque at limit |
|---|---|---|---|---|---|---|---|---|---|
| FR_hip | 0.0 | −27.8 | 3.7 | −27.8 | −21.7 | 0.85 | 76.4 % | 7.2 N m | 18.1 % |
| FR_thigh | 51.6 | 79.9 | 2.4 | +28.3 | 73.0 | 0.84 | 73.6 % | 7.2 N m | 19.8 % |
| FR_calf | −103.1 | −85.5 | 6.1 | +17.6 | −83.2 | 0.70 | 36.9 % | 13.4 N m | 2.6 % |
| FL_hip | 0.0 | 29.5 | 2.0 | **+29.5** | 26.7 | 0.93 | 83.6 % | 5.0 N m | 5.2 % |
| FL_thigh | 51.6 | 63.6 | 7.0 | +12.0 | 61.8 | 0.41 | 14.9 % | 10.8 N m | 17.1 % |
| FL_calf | −103.1 | −131.5 | 3.3 | −28.3 | −124.6 | 0.78 | 60.2 % | 10.0 N m | 16.4 % |
| RR_hip | 0.0 | 29.6 | 3.0 | **+29.6** | 28.3 | 0.99 | 96.1 % | 2.4 N m | 0.1 % |
| RR_thigh | 51.6 | 82.5 | 2.3 | **+30.9** | 79.6 | 0.98 | 89.7 % | 5.3 N m | 1.2 % |
| RR_calf | −103.1 | −81.8 | 5.4 | +21.3 | −83.0 | 0.72 | 31.3 % | 11.8 N m | 5.3 % |
| RL_hip | 0.0 | 28.2 | 1.0 | +28.2 | 28.6 | 1.00 | 99.9 % | 1.3 N m | 0.1 % |
| RL_thigh | 51.6 | 77.1 | 5.6 | +25.6 | 77.3 | 0.91 | 82.0 % | 6.2 N m | 4.9 % |
| RL_calf | −103.1 | −74.7 | 1.8 | +28.5 | −74.6 | 1.00 | 99.4 % | 0.7 N m | 0.1 % |

Largest differences from standing: **RR_thigh +30.9°, RR_hip +29.6°, FL_hip +29.5°**.

**Foot positions relative to the trunk** (trunk frame; sideways > 0 = to the robot's left; "below" = distance under the trunk centre):

| Foot | Standing sideways | G sideways | I sideways | Standing below trunk | G below trunk | I below trunk |
|---|---|---|---|---|---|---|
| FL | +0.127 m | +0.216 m | +0.202 m | 0.265 m | 0.129 m | 0.112 m |
| FR | −0.127 m | −0.235 m | −0.233 m | 0.265 m | 0.187 m | 0.182 m |
| RL | +0.127 m | +0.240 m | +0.239 m | 0.265 m | 0.192 m | 0.190 m |
| RR | −0.127 m | −0.002 m | +0.002 m | 0.265 m | 0.247 m | 0.248 m |

What the numbers say:
- **Most joints sit at the edge of the action range.** In both runs most joints are 25–33° from standing, close to the ±28.6° that the action limit allows. Many joints have |action| ≥ 0.99 on 80–99 % of steps (for example RL_hip 99.6–99.9 %, RL_calf 99.4 %, RR_hip 96.1–99.1 %). The posture is set by the action limit, not by a pose in the middle of the range.
- **"Body low":** all four hip (side-swing) joints are at about ±28–30°, so the legs point out sideways at an angle instead of straight down. Three feet are 0.08–0.11 m further out than standing (FL, FR, RL), and the thighs are rotated 25–33° from standing (12° for FL in Run I). The front-left leg is the most folded: its calf is bent 15° more than standing in Run G and 28° more in Run I, and its foot is only 0.129 m (G) / 0.112 m (I) below the trunk, against 0.265 m standing. That short front-left leg also fits the left-down tilt.
- **"Front legs twisted toward the center":** the numbers do **not** show the front feet moving toward the centre. Relative to the trunk, both front feet are further **out** than standing (FL +0.202 m against +0.127 m, FR −0.233 m against −0.127 m in Run I), because the front hip joints are at +29.5° (FL) and −27.8° (FR). Legs splayed out at about 28° and bent at the knee may be what looks twisted. Measured here: the only foot near the centre line is the **rear-right** foot (sideways +0.002 m against −0.127 m standing), pushed there by RR_hip at +29.6°, the action limit. Between G and I, the front-left leg changed most (FL_thigh +32.8° → +12.0°, FL_calf −15.1° → −28.3°).
- The joints follow their targets closely (mean angle within about 7° of the mean target, except FR_thigh in Run G, 12°). So the motors are doing what the policy asks; the posture comes from the policy's actions. FR_thigh in Run G was at its torque limit on 39.8 % of steps.

## Run J: fresh run with a smaller action range (action_scale 0.25), `ppo_flat_terrain_20261203-220529`

**Command:** `python src/train.py --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' --set env.action_scale=0.25` (with `MUJOCO_GL=egl` for this command only). This is Run E's command plus the last `--set`; no `--init-from` (trained from scratch).
**Ran:** 3,014,656 steps in 1358.1 s (2220 steps/s), git commit 332e094, `git_uncommitted_changes: false`
**Compared with:** Run E (`ppo_flat_terrain_20261203-114018`). Its `config.yaml` differs from Run E's only in `env.action_scale` and in the keys added since Run E (the stepping, body-height and stance settings), which are at their defaults with all seven weights 0; same seed 42.

| Setting | Before (Run E) | After | Reason |
|---|---|---|---|
| env.action_scale | 0.5 | 0.25 | The joint check showed joints pinned at the ±28.6° action limit in Runs G and I, with the legs splayed and the body low. A smaller range keeps even a pinned policy within ±14.3° of the standing pose |

### Results

Training (first logged update at or after each point; Run E at the same points for comparison):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed | Run E ep_rew_mean / ep_len_mean |
|---|---|---|---|---|---|---|---|---|---|
| 507,904 | 6.625 | 564.8 | 2276 | 0.0139 | 0.160 | 0.2500 | 0.902 | 223 s | 0.000 / 45.9 |
| 1,015,808 | 129.236 | 929.9 | 2266 | 0.0132 | 0.170 | 0.0700 | 0.753 | 448 s | 0.000 / 62.0 |
| 1,507,328 | 482.798 | 999.4 | 2256 | 0.0121 | 0.182 | 0.0046 | 0.611 | 668 s | 0.008 / 120.1 |
| 2,015,232 | 633.598 | 984.3 | 2244 | 0.0135 | 0.206 | 0.0013 | 0.506 | 898 s | 2.265 / 667.0 |
| 2,506,752 | 718.548 | 1000.0 | 2235 | 0.0134 | 0.195 | 0.0004 | 0.431 | 1121 s | |
| 3,014,656 (last) | 766.663 | 990.2 | 2222 | 0.0178 | 0.218 | 0.0002 | 0.369 | 1356 s | |

ep_rew_mean first passed 1 at 360,448 steps (Run E: 1,949,696). Returns are comparable with Run E (same reward weights), but not with Runs G, H, I (stepping terms).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), the same 20 commands (0.503–0.954 m/s) as before, each run's own config (so Run J uses action_scale 0.25). Trunk height and roll for Run E come from the read-only measurement (its committed gait file predates those fields and was not rerun). The action-limit share and the 3 joints come from `scripts/joint_stats.py` (final checkpoints only). Speed bands use Run E's edges (0.67 / 0.83).

| | Run E final | Run G final | J 1M | J 2M | J final |
|---|---|---|---|---|---|
| Length | 20.00 s | 20.00 s | 3.70 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | **95 %** | 0 % | 0 % |
| Forward velocity | +0.660 m/s | +0.670 m/s | +0.402 m/s | +0.693 m/s | **+0.715 m/s** |
| Yaw rate (mean \|rate\|) | 0.697 rad/s | 0.133 rad/s | 0.729 rad/s | 0.656 rad/s | 0.234 rad/s |
| Spin episodes | 20/20 | 0/20 | 1/20 | 20/20 | 0/20 |
| Speed, command 0.50–0.67 (9 episodes) | +0.478 m/s | +0.561 m/s | +0.298 m/s (9 falls) | +0.571 m/s | +0.585 m/s |
| Speed, command 0.67–0.83 (8 episodes) | +0.753 m/s | +0.718 m/s | +0.453 m/s (8 falls) | +0.755 m/s | +0.777 m/s |
| Speed, command 0.83–1.00 (3 episodes) | +0.956 m/s | +0.869 m/s | +0.582 m/s (2 falls) | +0.890 m/s | +0.939 m/s |
| Real walking | 20/20 | 20/20 | 0/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | −10.23 rad | +0.82 rad | +3.14 rad | +12.89 rad | +1.00 rad |
| Start-to-end distance | 2.28 m | 12.20 m | 0.63 m | 1.89 m | **12.76 m** |
| Steps with a positive sum before clipping (own weights) | 91.8 % | 78.8 % | 76.2 % | 99.6 % | 99.6 % |
| FL / FR / RL / RR on the ground | 92.6 / 95.3 / 0.9 / 99.6 % | 99.0 / 40.1 / 13.4 / 99.4 % | 96.3 / 78.7 / 62.1 / 49.7 % | 97.1 / 73.9 / 96.8 / 78.0 % | 95.7 / 70.4 / 99.9 / 83.5 % |
| Lifts per s (FL / FR / RL / RR) | 1.90 / 1.07 / 0.14 / 0.07 | 0.07 / 9.95 / 6.51 / 0.07 | 0.74 / 2.57 / 2.45 / 3.18 | 0.81 / 4.25 / 0.47 / 4.20 | 1.93 / 6.30 / 0.02 / 6.18 |
| Real steps per s (air time over 0.1 s) | 0.04 / 0.05 / 0.06 / 0.01 | 0.05 / 0.04 / 1.07 / 0.02 | 0.04 / 0.76 / 0.55 / 0.77 | 0.01 / 0.03 / 0.05 / 0.00 | 0.02 / 0.03 / 0.00 / 0.00 |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 0.1 / 90.6 / 7.0 / 2.2 / 0.1 | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 | 23.8 / 41.9 / 31.7 / 2.7 / 0.0 | 48.8 / 48.4 / 2.7 / 0.1 / 0.0 | 53.5 / 42.4 / 4.1 / 0.0 / 0.0 |
| Both diagonal pairs agree | 2.1 % | 71.9 % | 26.0 % | 50.9 % | 57.3 % |
| Mean trunk height (standing 0.27 m) | 0.172 m | 0.180 m | 0.267 m | 0.276 m | **0.281 m** |
| Mean roll angle (negative = left side down) | −1.54° | −6.79° | −4.81° | −8.52° | −7.09° |
| Action at limit (\|action\| ≥ 0.99, mean over the 12 joints) | 76.4 % | 78.7 % | not measured | not measured | 77.4 % |
| Mean \|raw policy output\| (before clipping), and share beyond 1 | 1.53, 76.2 % | 1.59, 78.6 % | not measured | not measured | 1.36, 77.0 % |
| 3 joints most different from standing | RR_thigh +33.0°, FL_hip +31.7°, RR_calf +31.1° | FL_thigh +32.8°, RR_thigh +30.8°, FL_hip +30.6° | not measured | not measured | RL_thigh +16.1°, RL_calf +14.9°, FL_hip +14.7° |

**Run J final, joint check** (`scripts/joint_stats.py`; action_scale 0.25, so a joint can be at most ±14.3° from standing):

| Joint | Standing | Mean | Std | Diff | Target | Mean \|action\| | Action at limit | Mean \|raw output\| | Raw output beyond 1 | Mean \|torque\| | Torque at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FR_hip | 0.0 | 14.6 | 1.1 | +14.6 | 14.2 | 0.99 | 91.3 % | 1.41 | 89.4 % | 0.8 N m | 0.0 % |
| FR_thigh | 51.6 | 65.5 | 3.9 | +14.0 | 64.4 | 0.90 | 69.9 % | 1.28 | 69.6 % | 4.1 N m | 0.0 % |
| FR_calf | −103.1 | −101.2 | 5.5 | +1.9 | −97.7 | 0.69 | 41.6 % | 0.97 | 41.3 % | 12.1 N m | 0.0 % |
| FL_hip | 0.0 | 14.7 | 0.8 | +14.7 | 14.3 | 1.00 | 99.8 % | 1.65 | 99.8 % | 1.0 N m | 0.0 % |
| FL_thigh | 51.6 | 63.0 | 4.8 | +11.4 | 62.5 | 0.79 | 56.8 % | 1.03 | 56.0 % | 5.9 N m | 0.0 % |
| FL_calf | −103.1 | −96.3 | 3.0 | +6.9 | −93.5 | 0.69 | 51.6 % | 0.90 | 51.2 % | 8.9 N m | 0.0 % |
| RR_hip | 0.0 | 14.1 | 0.9 | +14.1 | 14.3 | 1.00 | 99.3 % | 1.87 | 99.2 % | 0.5 N m | 0.0 % |
| RR_thigh | 51.6 | 64.6 | 3.8 | +13.0 | 64.3 | 0.89 | 67.8 % | 1.28 | 67.3 % | 4.8 N m | 0.1 % |
| RR_calf | −103.1 | −96.0 | 3.6 | +7.2 | −93.7 | 0.71 | 52.0 % | 0.86 | 51.9 % | 8.7 N m | 0.0 % |
| RL_hip | 0.0 | 14.6 | 1.3 | +14.6 | 14.2 | 1.00 | 99.3 % | 1.77 | 99.3 % | 0.7 N m | 0.0 % |
| RL_thigh | 51.6 | 67.7 | 1.4 | **+16.1** | 65.8 | 1.00 | 99.7 % | 1.83 | 99.7 % | 3.4 N m | 0.1 % |
| RL_calf | −103.1 | −88.2 | 1.2 | **+14.9** | −88.8 | 1.00 | 99.3 % | 1.47 | 99.3 % | 1.4 N m | 0.0 % |

Foot positions relative to the trunk (Run J final; standing: sideways ±0.127 m, 0.265 m below the trunk): FL +0.194 m / 0.244 m below, FR −0.059 m / 0.272 m, RL +0.195 m / 0.251 m, RR −0.058 m / 0.283 m. Run E final for comparison: FL +0.217 / 0.124, FR −0.238 / 0.168, RL +0.235 / 0.183, RR −0.010 / 0.238.

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script sent through stdin; no files written. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own weights. Its deterministic numbers match the saved eval files (Run J) and the earlier Run E values (forward velocity, yaw rate, heading change, start-to-end distance, gait).

**Extra check, not part of the standard evaluation: J final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | J final, deterministic | J final, stochastic |
|---|---|---|
| Falls / real walking | 0/20 / 20/20 | 0/20 / 20/20 |
| Forward velocity | +0.715 m/s | +0.666 m/s |
| Yaw rate / spin episodes | 0.234 rad/s / 0 of 20 | 0.304 rad/s / 10 of 20 |
| Heading change / start-to-end | +1.00 rad / 12.76 m | +2.04 rad / 10.69 m |
| Sideways velocity / roll/pitch rate | −0.041 m/s / 0.338 rad/s | −0.005 m/s / 0.577 rad/s |
| Speed by band | +0.585 / +0.777 / +0.939 m/s | +0.550 / +0.719 / +0.873 m/s |
| FL / FR / RL / RR on the ground | 95.7 / 70.4 / 99.9 / 83.5 % | 89.3 / 67.7 / 94.1 / 84.3 % |
| Real steps per s | 0.02 / 0.03 / 0.00 / 0.00 | 0.01 / 0.06 / 0.06 / 0.00 |
| Feet down 4 / 3 / 2 / 1 / 0 | 53.5 / 42.4 / 4.1 / 0.0 / 0.0 | 44.1 / 47.8 / 7.6 / 0.5 / 0.0 |
| Diagonal pairs agree | 57.3 % | 50.1 % |
| Trunk height / roll angle | 0.281 m / −7.09° | 0.280 m / −5.70° |

### `scripts/joint_stats.py`: raw policy output column

Added two columns: the mean |raw policy output| before clipping, and the share of steps where it is beyond 1. `model.predict` clips actions to [−1, 1]; the raw output is read with the policy's public `get_distribution(...).get_actions(deterministic=True)`, with no env change. Existing columns are unchanged (Run G's numbers match the joint-angle check above).

The raw output does drift well past ±1: mean |raw output| 1.53 (Run E), 1.59 (Run G), 1.36 (Run J), and beyond 1 on 76–79 % of steps, with single joints up to 2.10 (RR_thigh, Run E). So the pinned joints are pinned because the policy asks for more than the action range allows, not because of the motors.

Notes:
- **Higher body, faster learning.** The trunk is at 0.281 m (Run E 0.172 m, Run G 0.180 m; standing 0.27 m). Training got going much earlier than Run E (ep_rew_mean above 1 at 0.36M against 1.95M steps), and the final model is the fastest so far (+0.715 m/s) with 0 falls and 20/20 real walking. It also walks almost straight: yaw rate 0.234 rad/s, 12.76 m start-to-end (Run E 2.28 m).
- **Joints still pinned, but now near standing.** 77.4 % of joint actions are at the limit (Run E 76.4 %), so the policy still pushes past the range. With the smaller range, that means at most about 14–16° from standing instead of 28–33°.
- **No real steps.** Real steps per second are 0.00–0.03 for every foot, and 3 or 4 feet are down 95.9 % of the time. FR and RR lift often (6.30 and 6.18 times per s) but only for 0.047 / 0.027 s, and RL is on the ground 99.9 % of the time. Run J has no stepping terms (all weights 0), like Run E.
- **Left tilt again.** Roll −7.09° (Run E −1.54°). All four hip joints are at about +14° (the limit in the same direction), which moves all feet to the robot's left relative to the trunk: the left feet out (+0.194 m) and the right feet in (−0.059 m).
- **J 1M fell in 19 of 20 episodes** (mean length 3.70 s), even though training episodes were 929.9 steps long at that point. At 2M it no longer fell but spun in all 20 episodes (heading +12.89 rad). The final turned much less. So no 2M video was recorded.
- approx_kl stayed at 0.012–0.018 at the milestones (target 0.02).
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 8.9 MB), in `media/videos/ppo_flat_terrain_20261203-220529/`.
- A change of action_scale changes graded content; the README must explain it.

### My video observations

- The rear-left leg does not move.
- All the other legs move.
- The quadruped is getting close to a real walking movement.

This matches the measurement: RL is on the ground 99.9 % of the time and makes 0.00 real steps per s.

## Run K: fine-tune Run J with the stepping terms, a stuck-foot term and a body-height guard, `ppo_flat_terrain_20261204-142435`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261203-220529_final.zip --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set 'env.command_ranges.lin_vel_x=[0.5,1.0]' --set env.action_scale=0.25 --set env.reward_scales.feet_air_time=1.0 --set env.reward_scales.diagonal_mismatch=-0.2 --set env.reward_scales.feet_support=-0.5 --set env.reward_scales.base_height=-3.0 --set env.reward_scales.feet_stance_time=-0.1` (with `MUJOCO_GL=egl` for this command only). action_scale 0.25 is set again, because a fine-tune run uses the config default unless it is overridden. feet_slip and default_pose stay 0.
**Ran:** 3,014,656 further steps in 1529.4 s (1971 steps/s), git commit 9a862da, `git_uncommitted_changes: true`. The only uncommitted change at the start was the "My video observations" text for Run J in this file (`results/SETTINGS_CHANGES.md`), written just before training. No code or config file was changed.
**Compared with:** Run J (`ppo_flat_terrain_20261203-220529`), its parent. Same seed 42.

| Setting | Before (Run J) | After | Reason |
|---|---|---|---|
| Starting point | trained from scratch | Run J's final model and its normalization statistics (`--init-from`) | Run J was the fastest, straightest and highest-standing model so far |
| env.reward_scales.feet_air_time | 0 | 1.0 | Run J made almost no real steps (0.00–0.03 per s for every foot) |
| env.reward_scales.diagonal_mismatch | 0 | −0.2 | Push towards a trot (diagonal pairs moving together); Run J's pairs agreed 57.3 % of the time |
| env.reward_scales.feet_support | 0 | −0.5 | Same stepping terms as Runs G and I |
| env.reward_scales.base_height | 0 | −3.0 | A guard: at Run J's 0.281 m it costs only about −0.03 per step, so it should only act if the body drops again |
| env.reward_scales.feet_stance_time | 0 | −0.1 | Run J's rear-left leg was on the ground 99.9 % of the time |
| env.action_scale | 0.25 | 0.25 (set again) | Keep Run J's smaller action range |
| Training steps | 3M | 3M further steps (counter starts at 0) | Same length as Run J |

**Returns are not comparable** with Run J (different reward). With Run K's weights, Run J's own final model had the reward above 0 before clipping on 19,900/20,000 steps (99.5 %), mean sum +0.542 per step (measured before this run). The new terms cost Run J's final model: feet_stance_time −0.118, diagonal_mismatch −0.086, feet_air_time −0.062, base_height −0.034, feet_support −0.000 per step.

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 615.376 | 1000.0 | 1894 | 0.0180 | 0.236 | 0.0005 | 0.330 | 268 s |
| 1,015,808 | 658.656 | 1000.0 | 1895 | 0.0173 | 0.240 | 0.0006 | 0.293 | 535 s |
| 1,507,328 | 685.756 | 1000.0 | 1910 | 0.0198 | 0.271 | 0.0008 | 0.269 | 788 s |
| 2,015,232 | 695.130 | 1000.0 | 1935 | 0.0235 | 0.284 | 0.0007 | 0.252 | 1041 s |
| 2,506,752 | 703.319 | 1000.0 | 1956 | 0.0268 | 0.292 | 0.0006 | 0.240 | 1281 s |
| 3,014,656 (last) | 719.453 | 1000.0 | 1972 | 0.0263 | 0.290 | 0.0007 | 0.229 | 1527 s |

The first logged update (16,384 steps) had ep_rew_mean 541.5; that was the lowest value of the run. ep_len_mean was 1000.0 (full 20 s) in all 184 logged updates, so it never came near 300. approx_kl was above 0.03 in 10 of the logged updates (highest 0.0384, at the start).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), the same 20 commands (0.503–0.954 m/s) as before, each run's own config. evaluate.py and gait_stats.py for 1M, 2M and final; joint_stats.py for the final. The rest comes from the read-only measurement below. Speed bands use Run E's edges (0.67 / 0.83). Term sizes are at Run K's weights for every column (gait_stats' planned weights), so they are not what Runs G and J were trained on.

| | Run J final | Run G final | K 1M | K 2M | K final |
|---|---|---|---|---|---|
| Length | 20.00 s | 20.00 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % | 0 % | 0 % |
| Forward velocity | +0.715 m/s | +0.670 m/s | +0.681 m/s | +0.684 m/s | +0.692 m/s |
| Yaw rate (mean \|rate\|) | 0.234 rad/s | 0.133 rad/s | 0.312 rad/s | 0.300 rad/s | 0.316 rad/s |
| Spin episodes (mean \|yaw rate\| > 0.3) | 0/20 | 0/20 | 10/20 | 10/20 | 19/20 |
| Speed, command 0.50–0.67 (9 episodes) | +0.585 m/s | +0.561 m/s | +0.569 m/s | +0.569 m/s | +0.580 m/s |
| Speed, command 0.67–0.83 (8 episodes) | +0.777 m/s | +0.718 m/s | +0.732 m/s | +0.736 m/s | +0.738 m/s |
| Speed, command 0.83–1.00 (3 episodes) | +0.939 m/s | +0.869 m/s | +0.886 m/s | +0.891 m/s | +0.900 m/s |
| Real walking | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | +1.00 rad | +0.82 rad | −2.97 rad | −3.07 rad | −2.16 rad |
| Start-to-end distance | 12.76 m | 12.20 m | 8.33 m | 8.42 m | 11.14 m |
| Steps with a positive sum before clipping (own weights) | 19,927/20,000 (99.6 %) | 15,759/20,000 (78.8 %) | 19,907/20,000 (99.5 %) | 19,913/20,000 (99.6 %) | 19,917/20,000 (99.6 %) |
| FL / FR / RL / RR on the ground | 95.7 / 70.4 / 99.9 / 83.5 % | 99.0 / 40.1 / 13.4 / 99.4 % | 99.6 / 96.8 / 99.8 / 99.8 % | 99.6 / 99.3 / 99.6 / 99.9 % | 97.6 / 98.4 / 99.6 / 98.7 % |
| Lifts per s (FL / FR / RL / RR) | 1.93 / 6.30 / 0.02 / 6.18 | 0.07 / 9.95 / 6.51 / 0.07 | 0.06 / 0.83 / 0.04 / 0.05 | 0.06 / 0.05 / 0.05 / 0.04 | 1.06 / 0.45 / 0.06 / 0.63 |
| Air time per landing (FL / FR / RL / RR) | 0.023 / 0.047 / 0.049 / 0.027 s | 0.148 / 0.060 / 0.099 / 0.075 s | 0.072 / 0.038 / 0.061 / 0.031 s | 0.071 / 0.130 / 0.075 / 0.030 s | 0.022 / 0.035 / 0.063 / 0.020 s |
| Real steps per s (air time over 0.1 s; FL / FR / RL / RR) | 0.02 / 0.03 / 0.00 / 0.00 | 0.05 / 0.04 / 1.07 / 0.02 | 0.01 / 0.02 / 0.01 / 0.00 | 0.00 / 0.04 / 0.01 / 0.00 | 0.00 / 0.03 / 0.01 / 0.00 |
| Feet down 4 / 3 / 2 / 1 / 0 (% of time) | 53.5 / 42.4 / 4.1 / 0.0 / 0.0 | 12.9 / 26.9 / 59.5 / 0.6 / 0.1 | 96.5 / 3.1 / 0.4 / 0.0 / 0.0 | 99.0 / 0.4 / 0.5 / 0.1 / 0.0 | **95.6** / 3.2 / 1.2 / 0.0 / 0.0 |
| Both diagonal pairs agree | 57.3 % | 71.9 % | 96.7 % | 99.4 % | 96.7 % |
| Mean trunk height (standing 0.27 m) | 0.281 m | 0.180 m | 0.276 m | 0.272 m | 0.272 m |
| Mean roll angle (negative = left side down) | −7.09° | −6.79° | −5.54° | −4.25° | **−3.89°** |
| Action at limit (\|action\| ≥ 0.99, mean over the 12 joints) | 77.4 % | 78.7 % | 74.8 % | 70.3 % | 67.4 % |
| feet_air_time, mean per step | −0.062 | −0.058 | −0.004 | −0.001 | −0.010 |
| diagonal_mismatch, mean per step | −0.086 | −0.058 | −0.007 | −0.001 | −0.007 |
| feet_support, mean per step | −0.000 | −0.004 | −0.000 | −0.000 | −0.000 |
| base_height, mean per step | −0.034 | −0.271 | −0.018 | −0.006 | −0.006 |
| feet_stance_time, mean per step | −0.118 | −0.188 | −0.336 | −0.377 | −0.294 |
| feet_slip, mean per step (at −0.04, not used in Run K) | −0.088 | −0.072 | −0.150 | −0.158 | −0.159 |
| default_pose, mean per step (at −0.05, not used in Run K) | −0.031 | −0.139 | −0.030 | −0.030 | −0.029 |
| tracking_lin_vel, mean per step (for comparison) | +0.975 | +0.951 | +0.981 | +0.983 | +0.984 |

"Both diagonal pairs agree" is high in Run K only because all four feet are down together almost all the time, not because of a trot.

**Run K final, joint check** (`scripts/joint_stats.py`; action_scale 0.25, so a joint can be at most ±14.3° from standing):

| Joint | Standing | Mean | Std | Diff | Target | Mean \|action\| | Action at limit | Mean \|raw output\| | Raw output beyond 1 | Mean \|torque\| | Torque at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FR_hip | 0.0 | 14.5 | 0.6 | +14.5 | 14.3 | 1.00 | 97.3 % | 1.34 | 96.4 % | 0.5 N m | 0.0 % |
| FR_thigh | 51.6 | 63.0 | 4.7 | +11.4 | 62.3 | 0.76 | 51.5 % | 1.00 | 50.9 % | 6.1 N m | 0.0 % |
| FR_calf | −103.1 | −108.8 | 2.2 | −5.6 | −105.0 | 0.40 | 0.5 % | 0.41 | 0.5 % | 9.3 N m | 0.0 % |
| FL_hip | 0.0 | 15.6 | 0.8 | **+15.6** | 14.3 | 1.00 | 99.9 % | 1.63 | 99.9 % | 2.3 N m | 0.0 % |
| FL_thigh | 51.6 | 65.0 | 3.4 | +13.4 | 63.8 | 0.85 | 66.5 % | 1.21 | 66.2 % | 5.5 N m | 0.0 % |
| FL_calf | −103.1 | −95.2 | 3.4 | +8.0 | −92.9 | 0.73 | 57.9 % | 0.97 | 57.7 % | 8.7 N m | 0.0 % |
| RR_hip | 0.0 | 14.0 | 0.7 | +14.0 | 14.3 | 1.00 | 99.7 % | 1.82 | 99.7 % | 0.8 N m | 0.0 % |
| RR_thigh | 51.6 | 65.3 | 3.3 | +13.8 | 64.5 | 0.91 | 67.2 % | 1.26 | 66.4 % | 4.6 N m | 0.2 % |
| RR_calf | −103.1 | −97.6 | 2.9 | +5.6 | −94.9 | 0.59 | 30.4 % | 0.66 | 29.5 % | 8.8 N m | 0.0 % |
| RL_hip | 0.0 | 14.3 | 0.8 | +14.3 | 14.3 | 1.00 | 99.7 % | 1.74 | 99.7 % | 0.7 N m | 0.0 % |
| RL_thigh | 51.6 | 64.0 | 2.2 | +12.4 | 63.4 | 0.82 | 43.0 % | 1.00 | 42.6 % | 2.6 N m | 0.1 % |
| RL_calf | −103.1 | −88.6 | 1.1 | **+14.5** | −88.9 | 0.99 | 95.5 % | 1.71 | 95.2 % | 0.7 N m | 0.0 % |

Average over the 12 joints: action at the limit on 67.4 % of steps (Run J 77.4 %); mean |raw output| 1.23, beyond 1 on 67.0 % (Run J 1.36, 77.0 %). Foot positions relative to the trunk (standing: sideways ±0.127 m, 0.265 m below the trunk): FL +0.197 m / 0.241 m below, FR −0.063 m / 0.256 m, RL +0.195 m / 0.258 m, RR −0.059 m / 0.280 m. All four hip joints are still at about +14° (the limit, all in the same direction), as in Run J.

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script outside the repo; it wrote no files in the repo. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own weights (Run J also with Run K's weights). Its deterministic numbers match the saved eval files (forward velocity, yaw rate, heading change, start-to-end distance, gait) and the known Run G and Run J values. FL on the ground for Run J reads 95.6 % here against 95.7 % before (rounding).

**Extra check, not part of the standard evaluation: K final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | K final, deterministic | K final, stochastic |
|---|---|---|
| Falls / real walking | 0/20 / 20/20 | 0/20 / 20/20 |
| Forward velocity | +0.692 m/s | +0.681 m/s |
| Yaw rate / spin episodes | 0.316 rad/s / 19 of 20 | 0.345 rad/s / 20 of 20 |
| Heading change / start-to-end | −2.16 rad / 11.14 m | −0.76 rad / 13.14 m |
| Speed by band | +0.580 / +0.738 / +0.900 m/s | +0.569 / +0.731 / +0.884 m/s |
| Steps with a positive sum before clipping | 19,917/20,000 (99.6 %) | 19,915/20,000 (99.6 %) |
| FL / FR / RL / RR on the ground | 97.6 / 98.4 / 99.6 / 98.7 % | 95.4 / 92.7 / 93.5 / 95.4 % |
| Lifts per s | 1.06 / 0.45 / 0.06 / 0.63 | 1.87 / 1.80 / 1.44 / 1.84 |
| Real steps per s | 0.00 / 0.03 / 0.01 / 0.00 | 0.00 / 0.04 / 0.00 / 0.00 |
| Feet down 4 / 3 / 2 / 1 / 0 | 95.6 / 3.2 / 1.2 / 0.0 / 0.0 | 83.3 / 10.4 / 6.2 / 0.0 / 0.0 |
| Diagonal pairs agree | 96.7 % | 89.3 % |
| Trunk height / roll angle | 0.272 m / −3.89° | 0.271 m / −3.11° |
| Action at limit | 67.4 % | 63.2 % |

Notes:
- **The stepping terms made the feet lift less, not more.** All four feet are down 95.6 % of the time in K final (Run J 53.5 %), and real steps per second are still 0.00–0.03 for every foot. FR and RR, which lifted about 6 times per s in Run J, now lift 0.45 and 0.63 times per s. The rear-left foot is still on the ground 99.6 % of the time. At 2M it was even more: 4 feet down 99.0 %.
- **Why, from the term sizes:** the short lifts in Run J were costly under the new weights. diagonal_mismatch (−0.086) and feet_air_time (−0.062, which is negative for landings under its threshold) together cost about −0.15 per step. Keeping all feet down cut those to −0.007 and −0.010. feet_stance_time grew from −0.118 to −0.294, so the policy pays the stuck-foot cost instead of stepping. This is like base_height in Run I and default_pose in Run H: the cost is paid, not fixed. The sum before clipping stayed positive on 99.6 % of steps, so the clip to 0 did not hide the cost.
- **The feet seem to slide.** The robot still moves at +0.692 m/s with almost all feet on the ground. The feet_slip size (not used in training) nearly doubled: −0.159 per step against −0.088 in Run J. So it most likely slides or shuffles forward. This should be checked in the video.
- **Body height held, tilt smaller.** The base_height guard did not have to work hard: trunk 0.272 m (Run J 0.281 m, standing 0.27 m), base_height cost −0.006 per step. The left tilt went down from −7.09° to −3.89°.
- **Slightly slower and more turning.** Forward velocity +0.692 m/s (Run J +0.715); yaw rate 0.316 rad/s (Run J 0.234). 19 of 20 episodes count as spin (mean |yaw rate| above 0.3), but the heading change is only −2.16 rad and start-to-end is 11.14 m, so it mostly wobbles left and right instead of making circles. It now drifts clockwise (negative heading change); Run J drifted counter-clockwise (+1.00 rad).
- **Fewer joints at the limit:** 67.4 % (Run J 77.4 %), but all four hip joints still sit at the +14.3° limit.
- **Training was smooth:** ep_rew_mean rose steadily from 541.5 to 719.5, ep_len_mean stayed at 1000.0, approx_kl 0.017–0.027 at the milestones (target 0.02; above 0.03 in 10 of 184 updates). Whether any update stopped early: not checked.
- **Intermediate checkpoints:** neither 1M nor 2M was clearly better than the final in the numbers (both keep four feet down even more, 96.5 % and 99.0 %, and end closer to the start, 8.33 / 8.42 m), so only the final was recorded.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 8.7 MB), in `media/videos/ppo_flat_terrain_20261204-142435/`. It was made with a separate `--episodes 3` call, which also wrote a 3-episode `results/ppo_flat_terrain_20261204-142435/eval/ppo_flat_terrain_20261204-142435_final.json` (the 20-episode results are in `..._final_n20.json`).
- These terms and the fine-tuning stages change graded content; the README must explain them.

### My video observations


## Code change: gait clock, trot timing and foot clearance

Commit 3bed802. A one-time exception to the "--set only" rule: new code in `src/envs/quadruped_env.py`, new keys in `configs/train_config.yaml` and new output in `scripts/gait_stats.py`. `train.py` and `evaluate.py` were not changed: neither assumes 48 observation numbers.

**What:**
- **Gait clock** (`gait_clock`, default false; `gait_period`, default 0.5 s). The phase is (steps since reset × 0.02 s / gait_period) mod 1, starting at 0 at reset. When the clock is on, the observation gets 2 more numbers, sin(2π phase) and cos(2π phase), so 50 instead of 48. When it is off, the observation is the same 48 numbers as before.
- **trot_timing** reward (weight default 0, 0 to 1). In phase [0, 0.5) the pair FR + RL should be in the air and FL + RR on the ground; in [0.5, 1) it is swapped. The term is the share of the 4 feet whose contact matches. In the first 0.05 of each half (right after a switch) every foot counts as matching.
- **foot_clearance** reward (weight default 0, 0 to 4). For each foot in the air: min(height above its resting height, `foot_clearance_target`) / `foot_clearance_target`, summed over the feet. `foot_clearance_target` default 0.08 m. The resting height is the foot's height in the `home` keyframe (foot centre z = 0.005 m). A robot that has settled while standing has its foot centres at about 0.009–0.010 m, so a foot resting on the floor reads about +0.004 m.
- Both terms use the same command gate as the stepping terms (only when the forward command is above `air_time_min_command`). Both are in `info["reward_terms"]`. They are skipped (reported as 0) when their weight is 0, to keep the env fast.
- `scripts/gait_stats.py` also reports the two new terms (planned weights trot_timing 1.0, foot_clearance 0.5), the share of time with all four feet in the air (flight), and the mean peak foot height per swing for each foot.

**Defaults:** everything is off (gait_clock false, both weights 0), so Runs A to K are unchanged. Planned values (in the YAML comments): gait_clock true, gait_period 0.5, trot_timing 1.0, foot_clearance 0.5, foot_clearance_target 0.08.

**Checks** (all passed):

| Check | Result |
|---|---|
| (a) Switches off: old env (commit 6818d17) against new env, random actions, fixed seeds, 3 configs (default, Run J, Run K) | Max difference 0.0 over 1,369 steps (observation, reward, every reward term, qpos, contacts, episode end); observation 48 |
| (b) Clock on | Observation 50; sin 0 / cos 1 at reset; the phase moves 0.04 per step and wraps to exactly 0.0 at steps 25 and 50 |
| (c) trot_timing, hand-made cases | 14/14: all correct 1, all wrong 0, one wrong 0.75; the margin [0, 0.05) and [0.5, 0.55) counts as matching, 0.05 and 0.55 do not |
| (d) foot_clearance, hand-made cases | 7/7: foot in contact 0, at or above target 1, half height 0.5, below resting height 0 |
| Command gate | Both terms 0 at command 0.05 m/s, on at 1.0 m/s |
| (e) Smoke training with Run L settings | 65,536 steps (50k rounded up to whole updates), no error |
| (f) evaluate.py, gait_stats.py, joint_stats.py, `--record` on the 50-dim smoke checkpoint | All ran |
| (g) Speed (single env, random actions, best of 3) | Switches off: 0.8 % slower than the old env (noise). Run L settings: 5.0 % slower than the old env at the same action_scale 0.25. The first try was 16 % slower, because the terms were computed even at weight 0 and the benchmark compared different action_scales; fixed once |
| `scripts/check_env.py` | ok, observation 48 |

A note found by the smoke run: a robot with all four feet down still scores about 0.5 on trot_timing (the two stance feet always match), plus the margin, so about 0.56. Runs J and K, which do not trot, score 0.56.

## Run L: fresh run with the gait clock, trot timing and foot clearance, `ppo_flat_terrain_20261204-164443`

**Command:** `python src/train.py --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[0.8,1.6]' --set env.gait_clock=true --set env.gait_period=0.5 --set env.reward_scales.trot_timing=1.0 --set env.reward_scales.foot_clearance=0.5` (with `MUJOCO_GL=egl` for this command only). This is Run J's command with the command range changed and the new switches on. No `--init-from` (trained from scratch). All older stepping terms (feet_air_time, diagonal_mismatch, feet_support, feet_slip, default_pose, base_height, feet_stance_time) stay 0.
**Ran:** 3,014,656 steps in 1177.3 s (2561 steps/s), git commit 3bed802, `git_uncommitted_changes: false`
**Compared with:** Run J (`ppo_flat_terrain_20261203-220529`), same seed 42.

| Setting | Before (Run J) | After | Reason |
|---|---|---|---|
| env.command_ranges.lin_vel_x | [0.5, 1.0] | [0.8, 1.6] | My video notes on Runs J and K: the robot only walks slowly; it should run |
| env.gait_clock / gait_period | off | on, 0.5 s (observation 48 → 50) | The policy needs to know when each diagonal pair should be in the air |
| env.reward_scales.trot_timing | 0 (did not exist) | 1.0 | Reward the right foot pattern (a trot) instead of punishing wrong ones |
| env.reward_scales.foot_clearance | 0 (did not exist) | 0.5 | My video notes: the thigh/leg does not lift each step |
| Starting point | from scratch | from scratch | The stepping penalties were paid, not fixed, in Runs H, I and K; a fresh start with rewards for the right behaviour instead |

**Returns are not comparable** with any earlier run (new reward terms and a new command range).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 248.099 | 692.5 | 2561 | 0.0132 | 0.164 | 0.0811 | 0.896 | 198 s |
| 1,015,808 | 597.722 | 825.7 | 2567 | 0.0143 | 0.177 | 0.0453 | 0.785 | 395 s |
| 1,507,328 | 1006.178 | 880.1 | 2549 | 0.0131 | 0.170 | 0.0210 | 0.690 | 591 s |
| 2,015,232 | 1510.695 | 977.7 | 2568 | 0.0148 | 0.188 | 0.0202 | 0.614 | 784 s |
| 2,506,752 | 1957.113 | 990.7 | 2551 | 0.0171 | 0.207 | 0.0026 | 0.550 | 982 s |
| 3,014,656 (last) | 2228.695 | 991.7 | 2563 | 0.0173 | 0.210 | 0.0018 | 0.484 | 1175 s |

The first logged update (16,384 steps) had ep_rew_mean 21.8 and ep_len_mean 145.7. ep_rew_mean was never near 0 at the milestones. approx_kl never went above 0.03 (highest 0.0201).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), each run's own config. **Commands differ:** Runs J and K are evaluated on their own range, 0.5–1.0 m/s (commands 0.503–0.954); Run L on its own range, 0.8–1.6 m/s (commands 0.805–1.526). So the speeds in the first table are not directly comparable. Speed bands split each run's range into thirds (J, K: Run E's edges 0.67 / 0.83; L: 1.07 / 1.33). Term sizes use gait_stats' planned weights in every column, so they are not what each run was trained on. Peak foot height is per swing, above the foot's resting height in the standing pose. "Real walking" = no fall and forward velocity at least 70 % of the command. "Spin" = a non-falling episode with mean |yaw rate| above 0.3 rad/s.

| | Run J final | Run K final | L 1M | L 2M | L final |
|---|---|---|---|---|---|
| Command range | 0.5–1.0 | 0.5–1.0 | 0.8–1.6 | 0.8–1.6 | 0.8–1.6 |
| Length | 20.00 s | 20.00 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % | 0 % | 0 % |
| Forward velocity | +0.715 m/s | +0.692 m/s | +0.194 m/s | +1.176 m/s | **+1.129 m/s** |
| Speed, lowest third (9 episodes) | +0.585 m/s | +0.580 m/s | +0.215 m/s | +1.337 m/s | +0.939 m/s |
| Speed, middle third (J, K: 8 episodes; L: 9) | +0.777 m/s | +0.738 m/s | +0.193 m/s | +1.108 m/s | +1.246 m/s |
| Speed, top third (J, K: 3 episodes; L: 2) | +0.939 m/s | +0.900 m/s | +0.102 m/s | +0.759 m/s | +1.452 m/s |
| Real walking | 20/20 | 20/20 | 0/20 | 18/20 | 20/20 |
| Yaw rate (mean \|rate\|) | 0.234 rad/s | 0.316 rad/s | 0.473 rad/s | 0.445 rad/s | **0.526 rad/s** |
| Spin episodes | 0/20 | 19/20 | 19/20 | 20/20 | 20/20 |
| Heading change (mean per episode) | +1.00 rad | −2.16 rad | +0.91 rad | +4.69 rad | **+10.29 rad** |
| Start-to-end distance | 12.76 m | 11.14 m | 2.47 m | 8.47 m | **3.30 m** |
| Steps with a positive sum before clipping (own weights) | 19,927/20,000 (99.6 %) | 19,917/20,000 (99.6 %) | 19,305/20,000 (96.5 %) | 19,998/20,000 (100.0 %) | 19,998/20,000 (100.0 %) |
| FL / FR / RL / RR on the ground | 95.7 / 70.4 / 99.9 / 83.5 % | 97.6 / 98.4 / 99.6 / 98.7 % | 47.3 / 43.1 / 46.8 / 50.0 % | 41.6 / 47.0 / 34.9 / 29.7 % | 39.3 / 40.3 / 41.3 / 33.5 % |
| Lifts per s | 1.93 / 6.30 / 0.02 / 6.18 | 1.06 / 0.45 / 0.06 / 0.63 | 3.25 / 2.89 / 2.88 / 3.52 | 3.92 / 2.00 / 2.05 / 2.00 | 3.96 / 2.06 / 2.02 / 2.00 |
| Air time per landing | 0.023 / 0.047 / 0.049 / 0.027 s | 0.022 / 0.035 / 0.063 / 0.020 s | 0.161 / 0.198 / 0.186 / 0.141 s | 0.149 / 0.264 / 0.324 / 0.352 s | 0.153 / 0.294 / 0.293 / 0.333 s |
| Mean peak foot height per swing | 0.021 / 0.032 / 0.020 / 0.022 m | 0.021 / 0.022 / 0.028 / 0.020 m | 0.095 / 0.092 / 0.090 / 0.071 m | 0.081 / 0.097 / 0.121 / 0.095 m | **0.096 / 0.122 / 0.120 / 0.092 m** |
| Real steps per s (air time over 0.1 s) | 0.02 / 0.03 / 0.00 / 0.00 | 0.00 / 0.03 / 0.01 / 0.00 | 2.05 / 2.15 / 2.05 / 1.78 | 2.00 / 2.00 / 2.00 / 1.95 | **2.00 / 2.00 / 2.00 / 1.95** |
| Feet down 4 / 3 / 2 / 1 / 0 (0 = flight) | 53.5 / 42.4 / 4.1 / 0.0 / 0.0 | 95.6 / 3.2 / 1.2 / 0.0 / 0.0 | 5.5 / 16.2 / 49.2 / 18.4 / 10.7 | 0.0 / 1.0 / 67.7 / 14.8 / 16.5 | 0.0 / 6.3 / 54.4 / 26.6 / 12.6 |
| trot_timing score (0–1) | 0.560 | 0.562 | 0.834 | 0.872 | **0.884** |
| Both diagonal pairs agree | 57.3 % | 96.7 % | 60.6 % | 73.2 % | 65.3 % |
| Mean trunk height (standing 0.27 m) | 0.281 m | 0.272 m | 0.284 m | 0.276 m | 0.284 m |
| Mean roll angle (negative = left side down) | −7.09° | −3.89° | −0.27° | +4.91° | +2.43° |
| Action at limit (mean over the 12 joints) | 77.4 % | 67.4 % | 32.2 % | 62.3 % | 72.2 % |
| tracking_lin_vel, mean per step | +0.975 | +0.984 | +0.095 | +0.572 | +0.907 |
| lin_vel_z | −0.003 | −0.006 | −0.135 | −0.088 | −0.064 |
| ang_vel_xy | −0.008 | −0.005 | −0.080 | −0.109 | −0.066 |
| orientation | −0.016 | −0.008 | −0.016 | −0.013 | −0.005 |
| torques | −0.097 | −0.094 | −0.142 | −0.224 | −0.221 |
| action_rate | −0.008 | −0.007 | −0.008 | −0.015 | −0.019 |
| trot_timing (at 1.0) | +0.560 | +0.562 | +0.834 | +0.872 | +0.884 |
| foot_clearance (at 0.5) | +0.083 | +0.008 | +0.845 | +1.033 | +1.095 |
| feet_air_time (at 1.0, not used) | −0.062 | −0.010 | −0.020 | −0.000 | −0.001 |
| diagonal_mismatch (at −0.2, not used) | −0.086 | −0.007 | −0.088 | −0.076 | −0.073 |
| feet_support (at −0.5, not used) | −0.000 | −0.000 | −0.199 | −0.239 | −0.259 |
| feet_slip (at −0.04, not used) | −0.088 | −0.159 | −0.034 | −0.055 | −0.051 |
| default_pose (at −0.05, not used) | −0.031 | −0.029 | −0.017 | −0.027 | −0.028 |
| base_height (at −3.0, not used) | −0.034 | −0.006 | −0.045 | −0.024 | −0.044 |
| feet_stance_time (at −0.1, not used) | −0.118 | −0.294 | −0.000 | +0.000 | +0.000 |

**Run L on the old command range (0.5–1.0 m/s)**, so that its speed can be compared with Runs J and K: the same 20 seeds and commands (0.503–0.954) as J and K. This used the read-only measurement below with the command range overridden; evaluate.py could do the same without code edits (with `--config` and a copy of the config), but that would write another eval file.

| On 0.5–1.0 m/s | Run J final | Run K final | L 1M | L 2M | L final |
|---|---|---|---|---|---|
| Falls | 0/20 | 0/20 | 0/20 | 2/20 | 0/20 |
| Forward velocity | +0.715 m/s | +0.692 m/s | +0.218 m/s | +1.314 m/s | **+0.742 m/s** |
| Speed by band (0.50–0.67 / 0.67–0.83 / 0.83–1.00) | +0.585 / +0.777 / +0.939 | +0.580 / +0.738 / +0.900 | +0.183 / +0.255 / +0.224 | +1.264 / +1.358 / +1.350 | +0.622 / +0.801 / +0.942 |
| Real walking | 20/20 | 20/20 | 0/20 | 18/20 | 20/20 |
| Yaw rate / heading change | 0.234 / +1.00 rad | 0.316 / −2.16 rad | 0.307 / +2.33 rad | 0.459 / +3.11 rad | 0.417 / +6.47 rad |
| Start-to-end | 12.76 m | 11.14 m | 3.01 m | 13.10 m | 5.57 m |
| Real steps per s (FL / FR / RL / RR) | 0.02 / 0.03 / 0.00 / 0.00 | 0.00 / 0.03 / 0.01 / 0.00 | 1.98 / 1.52 / 2.01 / 1.95 | 1.93 / 1.93 / 1.99 / 1.92 | 1.96 / 2.00 / 2.00 / 1.95 |
| Peak foot height per swing | 0.021 / 0.032 / 0.020 / 0.022 m | 0.021 / 0.022 / 0.028 / 0.020 m | 0.076 / 0.061 / 0.069 / 0.082 m | 0.077 / 0.067 / 0.111 / 0.099 m | 0.104 / 0.134 / 0.109 / 0.100 m |
| Flight (0 feet down) | 0.0 % | 0.0 % | 3.6 % | 19.2 % | 8.5 % |
| trot_timing score | 0.560 | 0.562 | 0.880 | 0.821 | 0.910 |
| Trunk height / roll angle | 0.281 m / −7.09° | 0.272 m / −3.89° | 0.282 m / −6.09° | 0.267 m / +3.18° | 0.292 m / +2.66° |

**Run L final, joint check** (`scripts/joint_stats.py`; action_scale 0.25, so a joint can be at most ±14.3° from standing):

| Joint | Standing | Mean | Std | Diff | Target | Mean \|action\| | Action at limit | Mean \|raw output\| | Raw output beyond 1 | Mean \|torque\| | Torque at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FR_hip | 0.0 | −13.7 | 1.5 | **−13.7** | −13.1 | 0.92 | 71.3 % | 1.23 | 70.0 % | 2.4 N m | 0.0 % |
| FR_thigh | 51.6 | 48.1 | 13.1 | −3.5 | 46.6 | 0.79 | 60.9 % | 1.19 | 60.6 % | 5.3 N m | 3.3 % |
| FR_calf | −103.1 | −106.0 | 12.0 | −2.9 | −104.9 | 0.94 | 86.5 % | 1.78 | 85.7 % | 6.1 N m | 0.2 % |
| FL_hip | 0.0 | −1.4 | 12.3 | −1.4 | −2.0 | 0.78 | 52.9 % | 1.00 | 52.1 % | 5.5 N m | 0.0 % |
| FL_thigh | 51.6 | 46.0 | 9.7 | −5.6 | 46.4 | 0.70 | 48.2 % | 0.95 | 47.9 % | 7.9 N m | 6.4 % |
| FL_calf | −103.1 | −108.4 | 9.1 | −5.2 | −105.0 | 0.91 | 81.1 % | 1.44 | 80.9 % | 10.2 N m | 1.8 % |
| RR_hip | 0.0 | −4.7 | 11.3 | −4.7 | −4.6 | 0.79 | 59.3 % | 1.16 | 59.0 % | 3.4 N m | 0.0 % |
| RR_thigh | 51.6 | 49.2 | 11.9 | −2.4 | 50.4 | 0.85 | 67.3 % | 1.30 | 67.0 % | 6.9 N m | 7.4 % |
| RR_calf | −103.1 | −111.1 | 7.8 | −8.0 | −107.8 | 0.93 | 87.2 % | 1.62 | 87.1 % | 8.4 N m | 0.0 % |
| RL_hip | 0.0 | 1.2 | 13.5 | +1.2 | 1.4 | 0.90 | 80.4 % | 1.51 | 80.2 % | 4.0 N m | 0.0 % |
| RL_thigh | 51.6 | 48.5 | 12.6 | −3.1 | 49.8 | 0.91 | 81.1 % | 1.35 | 80.8 % | 5.6 N m | 5.9 % |
| RL_calf | −103.1 | −107.2 | 10.6 | −4.0 | −104.4 | 0.94 | 90.7 % | 2.01 | 90.7 % | 8.2 N m | 0.0 % |

Average over the 12 joints: action at the limit on 72.2 % of steps; mean |raw output| 1.38, beyond 1 on 71.8 %. Foot positions relative to the trunk (standing: sideways ±0.127 m, 0.265 m below the trunk): FL +0.113 m / 0.237 m below, FR −0.181 m / 0.216 m, RL +0.123 m / 0.232 m, RR −0.139 m / 0.221 m.

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script outside the repo; it wrote no files in the repo. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own config (plus the old-range check above). Its deterministic numbers match the saved eval and gait files (forward velocity, yaw rate, heading change, start-to-end, gait), and the known Run J and Run K values.

**Extra check, not part of the standard evaluation: L final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`), commands 0.8–1.6:

| | L final, deterministic | L final, stochastic |
|---|---|---|
| Falls / real walking | 0/20 / 20/20 | 0/20 / 20/20 |
| Forward velocity | +1.129 m/s | +1.068 m/s |
| Speed by band | +0.939 / +1.246 / +1.452 m/s | +0.904 / +1.166 / +1.361 m/s |
| Yaw rate / spin episodes | 0.526 rad/s / 20 of 20 | 0.534 rad/s / 20 of 20 |
| Heading change / start-to-end | +10.29 rad / 3.30 m | +7.27 rad / 4.11 m |
| FL / FR / RL / RR on the ground | 39.3 / 40.3 / 41.3 / 33.5 % | 40.2 / 37.7 / 42.0 / 31.0 % |
| Real steps per s | 2.00 / 2.00 / 2.00 / 1.95 | 2.06 / 2.03 / 2.00 / 1.96 |
| Peak foot height per swing | 0.096 / 0.122 / 0.120 / 0.092 m | 0.094 / 0.096 / 0.115 / 0.100 m |
| Feet down 4 / 3 / 2 / 1 / 0 | 0.0 / 6.3 / 54.4 / 26.6 / 12.6 | 0.0 / 4.5 / 52.5 / 32.3 / 10.7 |
| trot_timing score / diagonal pairs agree | 0.884 / 65.3 % | 0.877 / 60.3 % |
| Trunk height / roll angle | 0.284 m / +2.43° | 0.284 m / +2.49° |

Notes:
- **The feet now lift and step.** Every foot makes about 2 real steps per second (one per 0.5 s gait cycle), with 0.15–0.33 s in the air and a peak of 0.09–0.12 m per swing (Runs J and K: 0.00–0.03 real steps per s, about 0.02 m). All four feet are in the air together 12.6 % of the time (flight), and all four are almost never down together (0.0 %). trot_timing is 0.884 (a robot that does not trot scores about 0.56).
- **It runs faster and follows the command.** +1.129 m/s on commands 0.8–1.6, with speed rising with the command (0.94 / 1.25 / 1.45 m/s by band), 0 falls and 20/20 real walking. On Run J's commands (0.5–1.0) it does +0.742 m/s, a little faster than Run J (+0.715), with 0 falls.
- **But it turns a lot.** Yaw rate 0.526 rad/s, heading change +10.29 rad (counter-clockwise, more than 1.5 turns in 20 s), and it ends only 3.30 m from the start after 22.60 m travelled. All 20 episodes count as spin. Turning is not rewarded or punished (tracking_ang_vel is 0, as since Run C). One sign of a cause: FR_hip is held at −13.7° (std 1.5°, near the −14.3° limit), so the front-right foot sits 0.054 m further out than standing, while the other hips swing freely (std 11–14°).
- **The joints swing instead of being pinned.** The joints' std is 8–14° (Run J: 1–6°), and the trunk stays at standing height (0.284 m) with a small tilt (+2.43°). 72.2 % of actions are still at the limit, so the policy mostly swings each joint between the two ends of its range.
- **Diagonal pairs agree only 65.3 %:** FL lifts about 4 times per s, twice as often as the other feet (2.0), with shorter air times (0.153 s). So FL takes an extra short lift each cycle.
- **L 1M stepped on the spot:** feet lifted 0.07–0.10 m with trot_timing 0.834, but forward speed was only +0.194 m/s (0/20 real walking). The trot and clearance rewards paid more than the velocity reward at that point. By 2M it ran.
- **L 2M** turned less (heading +4.69 rad, start-to-end 8.47 m), but its speed did not follow the command (1.34 / 1.11 / 0.76 m/s, falling as the command rose), and 2 of 20 episodes were not real walking. On the old range, 2 of 20 episodes fell. So it is not clearly better than the final, and only the final was recorded, as planned.
- Training was smooth: approx_kl 0.013–0.017 at the milestones, never above 0.03. ep_len_mean rose from 145.7 to 991.7.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 10.7 MB), in `media/videos/ppo_flat_terrain_20261204-164443/`. It was made with `--episodes 20 --tag n20` (the video holds the first 3 episodes), so it rewrote `..._final_n20.json` with the same 20 episodes; I checked that the file's averages and per-episode values are unchanged. A 3-episode call with `--tag n20` would have overwritten the 20-episode file.
- These terms, the gait clock and the new command range change graded content; the README must explain them.

### My video observations

- The legs do not work together properly.
- The walk is not good.
- The feet are in the air too much, so it does not look like running.
- It turns.
- It walks weirdly.

## Run M: fine-tune Run L with corrected reward weights, `ppo_flat_terrain_20261204-171950`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261204-164443_final.zip --timesteps 2000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[0.8,1.6]' --set env.gait_clock=true --set env.gait_period=0.5 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.15` (with `MUJOCO_GL=egl` for this command only). Run L's command with three weight changes, plus `--init-from` and 2M steps. No earlier Run M training had been started, so none had to be stopped.
**Ran:** 2,015,232 further steps in 795.0 s (2535 steps/s), git commit 6bfec23, `git_uncommitted_changes: false`. (My Run L video notes were added to this file after training had started.)
**Compared with:** Run L (`ppo_flat_terrain_20261204-164443`), its parent. Same seed 42.

| Setting | Before (Run L) | After | Reason |
|---|---|---|---|
| Starting point | from scratch | Run L's final model and its normalization statistics (`--init-from`) | Run L already trots and runs; only the weights needed fixing |
| env.reward_scales.tracking_ang_vel | 0 | 0.5 | Run L turned +10.3 rad per episode and ended only 3.30 m from the start |
| env.reward_scales.trot_timing | 1.0 | 1.5 | Make the right foot pattern worth more than time in the air |
| env.reward_scales.foot_clearance | 0.5 | 0.15 | Run L's feet were on the ground only 34–41 % of the time, only one foot was down 26.6 % of the time, and FL lifted twice as often as the others. The clearance reward pays for time in the air, so at weight 0.5 four feet up (up to 2.0 per step) earned more than perfect trot timing (1.0) |
| Training steps | 3M | 2M further steps (counter starts at 0) | |

**Returns are not comparable** with Run L (different weights). Standing still with all four feet down would earn about 0.85 per step from trot_timing at 1.5, so the 1M checkpoint was checked for that: it ran at +1.085 m/s.

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 2434.254 | 1000.0 | 2384 | 0.0202 | 0.245 | 0.0003 | 0.423 | 212 s |
| 1,015,808 | 2541.802 | 994.3 | 2534 | 0.0190 | 0.250 | 0.0003 | 0.376 | 400 s |
| 1,507,328 | 2645.757 | 1000.0 | 2491 | 0.0229 | 0.276 | 0.0001 | 0.334 | 604 s |
| 2,015,232 (last) | 2694.524 | 997.0 | 2535 | 0.0185 | 0.229 | 0.0002 | 0.307 | 794 s |

The first logged update (16,384 steps) had ep_rew_mean 2197.3, the lowest of the run. ep_len_mean never fell below 978.4 (the alert level was 500). approx_kl was above 0.03 in 3 of 123 logged updates (highest 0.0334).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), each run's own config, commands 0.8–1.6 m/s (0.805–1.526; the same 20 commands as Run L). evaluate.py and gait_stats.py for 1M and final; joint_stats.py for the final. FR_hip mean angle, path length and the rest come from the read-only measurement. Speed bands split 0.8–1.6 into thirds (edges 1.07 / 1.33). Peak foot height is per swing, above the foot's resting height in the standing pose.

| | Run L final | M 1M | M final |
|---|---|---|---|
| Length | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % |
| Forward velocity | +1.129 m/s | +1.085 m/s | +1.107 m/s |
| Speed, command 0.80–1.07 (9 episodes) | +0.939 m/s | +0.893 m/s | +0.924 m/s |
| Speed, command 1.07–1.33 (9 episodes) | +1.246 m/s | +1.191 m/s | +1.207 m/s |
| Speed, command 1.33–1.60 (2 episodes) | +1.452 m/s | +1.468 m/s | +1.484 m/s |
| Real walking | 20/20 | 20/20 | 20/20 |
| Yaw rate (mean \|rate\|) | 0.526 rad/s | 0.163 rad/s | **0.104 rad/s** |
| Spin episodes | 20/20 | 0/20 | 0/20 |
| Heading change (mean per episode) | +10.29 rad | −0.53 rad | **−0.57 rad** |
| Start-to-end distance | 3.30 m | 19.94 m | **21.69 m** |
| Path length | 22.60 m | 21.71 m | 22.16 m |
| Steps with a positive sum before clipping (own weights) | 19,998/20,000 | 20,000/20,000 | 20,000/20,000 |
| FL / FR / RL / RR on the ground | 39.3 / 40.3 / 41.3 / 33.5 % | 45.3 / 43.2 / 40.6 / 36.9 % | 52.4 / 45.1 / 41.1 / 37.3 % |
| Lifts per s | 3.96 / 2.06 / 2.02 / 2.00 | 3.76 / 2.02 / 2.01 / 2.00 | **2.58** / 2.08 / 2.04 / 2.00 |
| Air time per landing | 0.153 / 0.294 / 0.293 / 0.333 s | 0.145 / 0.284 / 0.297 / 0.316 s | 0.184 / 0.267 / 0.294 / 0.314 s |
| Mean peak foot height per swing | 0.096 / 0.122 / 0.120 / 0.092 m | 0.084 / 0.105 / 0.125 / 0.088 m | 0.101 / 0.097 / 0.119 / 0.095 m |
| Real steps per s (air time over 0.1 s) | 2.00 / 2.00 / 2.00 / 1.95 | 2.00 / 2.00 / 2.00 / 1.95 | 2.00 / 2.00 / 2.00 / 1.95 |
| Feet down 4 / 3 / 2 / 1 / 0 (0 = flight) | 0.0 / 6.3 / 54.4 / 26.6 / 12.6 | 0.0 / 4.6 / 64.0 / 24.1 / 7.3 | 0.0 / 3.5 / **72.8 / 19.6 / 4.0** |
| trot_timing score (0–1) | 0.884 | 0.927 | **0.959** |
| Both diagonal pairs agree | 65.3 % | 70.6 % | 76.0 % |
| Mean trunk height (standing 0.27 m) | 0.284 m | 0.287 m | 0.286 m |
| Mean roll angle (negative = left side down) | +2.43° | +3.87° | +3.34° |
| FR_hip mean angle (standing 0°, limit ±14.3°) | −13.7° | −12.9° | −9.9° |
| Action at limit (mean over the 12 joints) | 72.2 % | 70.6 % | 68.8 % |
| tracking_lin_vel, mean per step | +0.907 | +0.943 | +0.950 |
| tracking_ang_vel (at 0.5) | not used (0) | +0.433 | +0.468 |
| trot_timing (at 1.0, gait_stats' weight) | +0.884 | +0.927 | +0.959 |
| foot_clearance (at 0.5, gait_stats' weight) | +1.095 | +1.032 | +1.005 |

Term sizes use gait_stats' planned weights (trot_timing 1.0, foot_clearance 0.5), not Run M's 1.5 and 0.15. tracking_ang_vel is at Run M's 0.5 (from gait_stats, which keeps the run's own value for it).

**Run M final, joint check** (`scripts/joint_stats.py`): average over the 12 joints, action at the limit on 68.8 % of steps; mean |raw output| 1.33, beyond 1 on 68.6 %. FR_hip −9.9° (std 4.7°; Run L −13.7°, std 1.5°), so it is no longer held at the limit. The other hips swing with std 10.7–12.9°. Largest differences from standing: FR_hip −9.9°, RR_calf −6.0°, FL_hip −4.7°. FR foot sideways −0.164 m (Run L −0.181 m, standing −0.127 m).

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script outside the repo; it wrote no files in the repo. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own config. Its deterministic numbers match the saved eval and gait files and the known Run L values.

**Extra check, not part of the standard evaluation: M final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | M final, deterministic | M final, stochastic |
|---|---|---|
| Falls / real walking | 0/20 / 20/20 | 0/20 / 20/20 |
| Forward velocity | +1.107 m/s | +1.068 m/s |
| Speed by band | +0.924 / +1.207 / +1.484 m/s | +0.898 / +1.159 / +1.422 m/s |
| Yaw rate / spin episodes | 0.104 rad/s / 0 of 20 | 0.170 rad/s / 0 of 20 |
| Heading change / start-to-end / path | −0.57 rad / 21.69 m / 22.16 m | −0.70 rad / 20.84 m / 21.38 m |
| FL / FR / RL / RR on the ground | 52.4 / 45.1 / 41.1 / 37.3 % | 52.4 / 43.7 / 41.0 / 37.1 % |
| Lifts per s | 2.58 / 2.08 / 2.04 / 2.00 | 3.06 / 2.25 / 2.04 / 2.01 |
| Feet down 4 / 3 / 2 / 1 / 0 | 0.0 / 3.5 / 72.8 / 19.6 / 4.0 | 0.0 / 3.1 / 71.4 / 22.1 / 3.4 |
| trot_timing score / diagonal pairs agree | 0.959 / 76.0 % | 0.948 / 73.0 % |
| Trunk height / roll / FR_hip | 0.286 m / +3.34° / −9.9° | 0.287 m / +3.00° / −9.6° |

Notes:
- **The turning is fixed.** Heading change −0.57 rad per episode (Run L +10.29), yaw rate 0.104 rad/s, and it ends 21.69 m from the start after 22.16 m: an almost straight line. No spin episodes. It was already straight at 1M (−0.53 rad, 19.94 m). FR_hip is no longer held at the limit (−9.9° against −13.7°).
- **Closer to a trot, but not there yet.** Two feet are down 72.8 % of the time (Run L 54.4 %), one foot 19.6 % (26.6 %) and flight 4.0 % (12.6 %). trot_timing 0.959 and diagonal pairs agree 76.0 %. Each foot is on the ground 37–52 % of the time (hoped for: about 50 %); the rear feet, RR 37.3 % and RL 41.1 %, are still up more than half the time.
- **FL still lifts more often:** 2.58 times per s against about 2.0 for the others (Run L 3.96). So the extra short FL lift became less common, but did not go away.
- **Speed unchanged:** +1.107 m/s (Run L +1.129), and it still follows the command (0.92 / 1.21 / 1.48 m/s by band). No falls, trunk at 0.286 m, small right-side-up tilt (+3.34°).
- No standing-still trap: the 1M checkpoint ran at +1.085 m/s, and ep_len_mean stayed above 978.
- approx_kl 0.019–0.023 at the milestones; above 0.03 in 3 of 123 updates.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 10.2 MB), in `media/videos/ppo_flat_terrain_20261204-171950/`. Made in the same call as the 20-episode evaluation (`--episodes 20 --tag n20 --record`), so no extra eval file was written.
- The weight changes and the fine-tuning stage change graded content; the README must explain them.

### My video observations

- The feet are in the air too long.
- Reduce the air time and make it walk fast.

## Run N: fine-tune Run M with a faster gait clock (0.35 s), lower lift reward and faster commands, `ppo_flat_terrain_20261204-175432`

**Command:** `python src/train.py --init-from models/ppo_flat_terrain_20261204-171950_final.zip --timesteps 3000000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05` (with `MUJOCO_GL=egl` for this command only). Run M's command with three changes, plus `--init-from` and 3M steps.
**Ran:** 3,014,656 further steps in 1072.4 s (2811 steps/s), git commit 745c305, `git_uncommitted_changes: false`. (My Run M video notes were added to this file after training had started.)
**Compared with:** Run M (`ppo_flat_terrain_20261204-171950`), its parent. Same seed 42.

| Setting | Before (Run M) | After | Reason |
|---|---|---|---|
| Starting point | Run L's final model | Run M's final model and its normalization statistics (`--init-from`) | Run M was the best model so far |
| env.gait_period | 0.5 s | 0.35 s | In Run M three feet were in the air 0.27–0.31 s per step, more than half of the 0.5 s cycle. A shorter cycle shortens the air time and makes higher speed easier |
| env.reward_scales.foot_clearance | 0.15 | 0.05 | Pay less for time in the air |
| env.command_ranges.lin_vel_x | [0.8, 1.6] | [1.0, 2.0] | Make it run faster |
| Training steps | 2M | 3M further steps (counter starts at 0) | |

**Returns are not comparable** with Run M (different weights, clock and commands).

### Results

Training (first logged update at or after each point):

| Steps | ep_rew_mean | ep_len_mean | steps/s | approx_kl | clip_fraction | value loss | action std | Elapsed |
|---|---|---|---|---|---|---|---|---|
| 507,904 | 2392.693 | 1000.0 | 2789 | 0.0307 | 0.317 | 0.0002 | 0.298 | 182 s |
| 1,015,808 | 2461.610 | 1000.0 | 2830 | 0.0265 | 0.286 | 0.0001 | 0.284 | 358 s |
| 1,507,328 | 2517.831 | 1000.0 | 2788 | 0.0260 | 0.274 | 0.0001 | 0.269 | 540 s |
| 2,015,232 | 2551.243 | 1000.0 | 2806 | 0.0297 | 0.325 | 0.0001 | 0.253 | 717 s |
| 2,506,752 | 2574.972 | 1000.0 | 2795 | 0.0258 | 0.304 | 0.0001 | 0.243 | 896 s |
| 3,014,656 (last) | 2601.867 | 1000.0 | 2811 | 0.0157 | 0.208 | 0.0001 | 0.233 | 1072 s |

The first logged update (16,384 steps) had ep_rew_mean 2117.0, the lowest of the run. ep_len_mean never fell below 989.5 (alert level 500). approx_kl was above 0.03 in 39 of 184 logged updates (highest 0.0604). That is more than in earlier runs; each such update was cut short by target_kl (SB3 stops at 1.5 × 0.02). The 1M checkpoint ran at +1.397 m/s (alert level 0.8 m/s).

Evaluation: 20 episodes, seed 0, deterministic (`--episodes 20 --seed 0 --tag n20`), each run's own config. Run M is shown on its own commands (0.8–1.6) and, for a fair speed comparison, on Run N's commands (1.0–2.0; commands 1.006–1.907, mean 1.378 m/s). The second Run M column comes from the read-only measurement with the command range overridden (no code edit); Run M keeps its own 0.5 s clock there. evaluate.py and gait_stats.py for N 1M, 2M and final; joint_stats.py for the final. Speed bands split each range into thirds (Run N: edges 1.33 / 1.67). Peak foot height is per swing, above the foot's resting height in the standing pose.

| | Run M final (0.8–1.6) | Run M final on 1.0–2.0 | N 1M | N 2M | N final |
|---|---|---|---|---|---|
| Gait period | 0.5 s | 0.5 s | 0.35 s | 0.35 s | 0.35 s |
| Length | 20.00 s | 20.00 s | 20.00 s | 20.00 s | 20.00 s |
| Fall rate | 0 % | 0 % | 0 % | 0 % | 0 % |
| Forward velocity | +1.107 m/s | +1.335 m/s | +1.397 m/s | +1.390 m/s | +1.382 m/s |
| Speed, lowest third (9 episodes) | +0.924 m/s | +1.138 m/s | +1.169 m/s | +1.150 m/s | +1.140 m/s |
| Speed, middle third (9 episodes) | +1.207 m/s | +1.463 m/s | +1.537 m/s | +1.540 m/s | +1.530 m/s |
| Speed, top third (2 episodes) | +1.484 m/s | +1.646 m/s | +1.792 m/s | +1.799 m/s | **+1.807 m/s** |
| Real walking | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Yaw rate (mean \|rate\|) | 0.104 rad/s | 0.123 rad/s | 0.110 rad/s | 0.094 rad/s | **0.080 rad/s** |
| Spin episodes | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Heading change (mean per episode) | −0.57 rad | −0.17 rad | −0.63 rad | −0.08 rad | **−0.10 rad** |
| Start-to-end distance | 21.69 m | 26.26 m | 27.54 m | 27.72 m | 27.51 m |
| Path length | 22.16 m | 26.73 m | 27.94 m | 27.81 m | 27.64 m |
| FL / FR / RL / RR on the ground | 52.4 / 45.1 / 41.1 / 37.3 % | 49.7 / 42.6 / 38.5 / 38.7 % | 51.2 / 43.3 / 39.2 / 33.9 % | 52.8 / 45.9 / 41.5 / 36.3 % | 53.4 / 45.5 / 42.5 / 39.0 % |
| Lifts per s | 2.58 / 2.08 / 2.04 / 2.00 | 3.27 / 2.43 / 2.05 / 2.00 | 3.40 / 2.90 / 2.90 / 2.85 | 3.06 / 2.90 / 2.90 / 2.85 | **3.07 / 2.90 / 2.90 / 2.85** |
| Air time per landing | 0.184 / 0.267 / 0.294 / 0.314 s | 0.154 / 0.240 / 0.307 / 0.307 s | 0.143 / 0.198 / 0.212 / 0.232 s | 0.154 / 0.189 / 0.204 / 0.223 s | **0.152 / 0.190 / 0.201 / 0.214 s** |
| Mean peak foot height per swing | 0.101 / 0.097 / 0.119 / 0.095 m | 0.084 / 0.090 / 0.119 / 0.097 m | 0.104 / 0.095 / 0.114 / 0.088 m | 0.116 / 0.093 / 0.113 / 0.088 m | 0.120 / 0.095 / 0.110 / 0.089 m |
| Real steps per s (air time over 0.1 s) | 2.00 / 2.00 / 2.00 / 1.95 | 2.00 / 2.00 / 2.00 / 1.95 | 2.85 / 2.85 / 2.85 / 2.83 | 2.85 / 2.85 / 2.85 / 2.85 | 2.85 / 2.85 / 2.85 / 2.85 |
| Feet down 4 / 3 / 2 / 1 / 0 (0 = flight) | 0.0 / 3.5 / 72.8 / 19.6 / 4.0 | 0.0 / 4.0 / 64.5 / 28.4 / 3.1 | 0.0 / 0.1 / 71.2 / 24.7 / 3.9 | 0.0 / 0.3 / 78.3 / 18.8 / 2.5 | 0.0 / 0.3 / **82.1 / 15.1 / 2.5** |
| trot_timing score (0–1) | 0.959 | 0.936 | 0.950 | 0.967 | **0.977** |
| Both diagonal pairs agree | 76.0 % | 66.7 % | 74.6 % | 78.9 % | **82.7 %** |
| Mean trunk height (standing 0.27 m) | 0.286 m | 0.285 m | 0.284 m | 0.284 m | 0.285 m |
| Mean roll angle (negative = left side down) | +3.34° | +2.57° | +3.80° | +4.19° | +3.87° |
| FR_hip mean angle | −9.9° | −9.3° | −11.4° | −11.6° | −11.1° |
| Action at limit (mean over the 12 joints) | 68.8 % | 68.9 % | 66.8 % | 64.0 % | 62.4 % |

The trot_timing score for each run uses its own gait period. With a 0.35 s cycle, one step per cycle per foot is 2.86 per s, which matches the 2.85 real steps per s.

**Run N final, joint check** (`scripts/joint_stats.py`): average over the 12 joints, action at the limit on 62.4 % of steps (Run M 68.8 %); mean |raw output| 1.26, beyond 1 on 62.0 %. FR_hip −11.1° (std 3.6°); the other hips −7.4° to −0.1° with std 7.6–11.6°. Largest differences from standing: FR_hip −11.1°, RR_hip −7.4°, FL_hip −5.8°. Foot positions relative to the trunk: FL +0.095 m sideways / 0.248 m below, FR −0.171 / 0.226, RL +0.119 / 0.240, RR −0.154 / 0.227 (standing ±0.127 / 0.265).

### Read-only measurement and an extra stochastic check

Read-only measurement: a throwaway script outside the repo; it wrote no files in the repo. Same loading as `evaluate.py`, 20 episodes, seeds 0–19, each run's own config (Run M also with the command range overridden to 1.0–2.0). Its deterministic numbers match the saved eval and gait files and the known Run M values.

**Extra check, not part of the standard evaluation: N final with stochastic actions** (sampled from the policy's noise, as in training; `deterministic=False`, `model.set_random_seed(0)`):

| | N final, deterministic | N final, stochastic |
|---|---|---|
| Falls / real walking | 0/20 / 20/20 | 0/20 / 20/20 |
| Forward velocity | +1.382 m/s | +1.341 m/s |
| Speed by band | +1.140 / +1.530 / +1.807 m/s | +1.119 / +1.472 / +1.750 m/s |
| Yaw rate / spin episodes | 0.080 rad/s / 0 of 20 | 0.135 rad/s / 0 of 20 |
| Heading change / start-to-end / path | −0.10 rad / 27.51 m / 27.64 m | +0.09 rad / 26.66 m / 26.82 m |
| FL / FR / RL / RR on the ground | 53.4 / 45.5 / 42.5 / 39.0 % | 52.8 / 44.6 / 43.2 / 38.6 % |
| Lifts per s | 3.07 / 2.90 / 2.90 / 2.85 | 3.42 / 2.90 / 2.90 / 2.85 |
| Air time per landing | 0.152 / 0.190 / 0.201 / 0.214 s | 0.138 / 0.193 / 0.198 / 0.215 s |
| Feet down 4 / 3 / 2 / 1 / 0 | 0.0 / 0.3 / 82.1 / 15.1 / 2.5 | 0.0 / 1.2 / 79.1 / 17.4 / 2.3 |
| trot_timing score / diagonal pairs agree | 0.977 / 82.7 % | 0.969 / 79.8 % |
| Trunk height / roll | 0.285 m / +3.87° | 0.285 m / +3.45° |

Notes:
- **Shorter air time.** Air time per landing is 0.15–0.21 s (Run M: 0.18–0.31 s). FL (0.152 s) is under the hoped-for 0.18 s; FR (0.190 s) is close; RL (0.201 s) and RR (0.214 s) are still a little above it. Each foot steps 2.85 times per second (Run M 2.0), one step per 0.35 s cycle.
- **The cleanest trot so far.** Two feet down 82.1 % of the time (Run M 72.8 %), one foot 15.1 % (19.6 %), flight 2.5 % (4.0 %). trot_timing 0.977 and diagonal pairs agree 82.7 % (Run M 0.959 / 76.0 %). Lifts per s are now almost equal (FL 3.07, others 2.85–2.90; Run M FL 2.58 against 2.0).
- **Faster, and it follows the command.** +1.382 m/s on commands 1.0–2.0, whose mean is 1.378 m/s, so on average it runs at the commanded speed; up to +1.807 m/s in the top band. On the same commands, Run M runs at +1.335 m/s (top band +1.646). The hoped-for 1.4+ m/s mean is held back by the commands themselves (mean 1.378), not by the robot.
- **Still straight:** heading change −0.10 rad, yaw rate 0.080 rad/s, 27.51 m start-to-end out of 27.64 m. No falls. Trunk 0.285 m, a small right-side-up tilt (+3.87°).
- **Still uneven ground time:** each foot is on the ground 39–53 % of the time (FL most, RR least), as in Run M.
- The 1M, 2M and final checkpoints are close to each other; the final is best on the gait numbers (82.1 % two feet down, 82.7 % diagonal agree). So only the final was recorded.
- approx_kl was above 0.03 in 39 of 184 updates (highest 0.060), so many updates were cut short by target_kl. Learning still went up steadily.
- **The video:** 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 10.7 MB), in `media/videos/ppo_flat_terrain_20261204-175432/`. Made in the same call as the 20-episode evaluation (`--episodes 20 --tag n20 --record`), so no extra eval file was written.
- The faster clock, the new command range and the weight changes are graded content; the README must explain them.

### My video observations


## Heading check (Run N)

Read-only check; no code change, no training. A throwaway script outside the repo loaded each checkpoint as `evaluate.py` does (own config, VecNormalize, deterministic, seeds 0–19, so the same 20 commands as the n20 evaluation) and recorded, per control step, the body heading (yaw angle in the world, unwrapped so it can pass ±180°), the yaw rate, the x/y position, the command and the forward speed.

Terms: **heading change** = final heading − start heading (+ = turned left). **Sideways drift** = how far the final position is from the straight line along the start heading (+ = left). **Slow part** of the yaw rate = its 1 s moving average (steady turning); **fast part** = the rest (wobble within each step). The first and last 1 s of each episode are left out of the slow/fast split.

Note: the earlier "heading change" (−0.10 rad for N final) added up the body-frame yaw rate over time. With the trunk slightly tilted that is not exactly the world heading; the world heading change is +0.06 rad for N final. The numbers below use the world heading.

| | Run M final (0.8–1.6) | N 2M (1.0–2.0) | N final (1.0–2.0) |
|---|---|---|---|
| Heading change, mean ± std | −0.49 ± 0.45 rad (−27.8°) | +0.10 ± 0.23 rad (+5.5°) | +0.06 ± 0.26 rad (+3.4°) |
| Episodes turning left / right | 2 / 18 | 16 / 4 | 17 / 3 |
| Mean \|heading change\| (left and right do not cancel) | 0.59 rad (33.9°) | 0.22 rad (12.5°) | **0.19 rad (11.0°)** |
| Biggest turn | 63.5° | 30.5° | 39.0° |
| Sideways drift, mean / mean \|·\| | −3.65 m / 5.60 m | +1.54 m / 3.24 m | +0.94 m / 2.99 m |
| Mean \|yaw rate\| | 0.104 rad/s | 0.094 rad/s | 0.080 rad/s |
| Slow part (drift), typical size (RMS) | 0.039 rad/s | 0.013 rad/s | **0.016 rad/s** |
| Fast part (wobble), RMS | 0.121 rad/s | 0.116 rad/s | **0.099 rad/s** |
| Wobble share of the yaw-rate power | 90.7 % | 98.8 % | 97.3 % |
| Wobble peak-to-peak per gait cycle: yaw rate / heading swing | 0.47 rad/s / 0.94° | 0.46 rad/s / 0.60° | 0.39 rad/s / **0.56°** |
| Main wobble frequencies (FFT) | 10.0, 6.0, 2.0 Hz | 8.56, 5.72, 14.28 Hz | 8.56, 2.83, 14.28 Hz |
| Foot rhythm (one step per foot per cycle) | 2.0 Hz | 2.86 Hz | 2.86 Hz |
| Correlation of command with heading change | +0.82 | −0.64 | **−0.74** |

N final, heading change by command: the 5 lowest commands (1.006–1.107 m/s) turn left 14.5–18.7°; of the 13 middle commands (1.155–1.663 m/s), 11 stay within ±6° and 2 (1.555 and 1.576 m/s) turn left 15.5° and 13.6°; the 2 highest (1.857 and 1.907 m/s) turn right 35.6° and 39.0°, ending 9.8 m and 10.7 m to the side.

**Verdict:**
- **Most of the yaw rate is per-step wobble, but it does not add up.** 97 % of the yaw-rate "energy" is the fast part, at the step rhythm (8.56 Hz = 3 × 2.86 Hz, and 2.83 Hz). It swings the heading by only about 0.56° per gait cycle and then swings back, so it does not change where the robot goes. It may be the small side-to-side turning visible in the video.
- **The real heading change is a slow drift whose direction depends on the command speed** (correlation −0.74): left at the slowest commands, about straight in the middle, right at the fastest. So it is neither one steady direction for all episodes nor random left/right; it is a steady drift per command. The drift rate is small (typical 0.016 rad/s, under 1° per second) but over 20 s it adds up to 11° on average and up to 39° at the fastest commands.
- **Better than Run M:** the drift part is 2.4 times smaller (0.016 against 0.039 rad/s) and the mean |heading change| 3 times smaller (11° against 34°).
- **Which fix it points to:** a stronger tracking_ang_vel weight is unlikely to help much. At a drift of 0.016 rad/s the reward exp(−error²/0.25) is 0.9990, so the policy barely feels the drift, at any weight. A heading-hold reward (code change: reward for keeping the start heading) would see the accumulated error directly. Accepting it is also reasonable: on 11 of the 20 commands the robot ends within ±6° and about 2 m of the straight line.


## Code change: heading_hold reward, heading_stats.py and world-heading metric

No training. Everything new is off by default, so every older run still reproduces exactly.

**What changed**
- `src/envs/quadruped_env.py`: a new reward term **heading_hold** (weight 0 by default) and a new setting **heading_sigma** (default 0.25).
  - At reset the env stores the trunk's world heading (yaw angle, from its orientation quaternion, after the reset noise) as the target heading.
  - Each step: heading error = current world heading − target, wrapped to [−π, π] (so +179° against −179° is an error of 2°, not 358°). Term = exp(−(error squared) / heading_sigma): 1 when the robot points the same way as at the start, falling smoothly towards 0 as the error grows. With sigma 0.25: 11° error → 0.86, 20° → 0.61, 39° → 0.16.
  - It uses the true world heading, not the yaw rate added up over time.
  - The target heading is **not** in the observation: it stays 50 numbers (with the gait clock), so `--init-from` from Run N still works.
  - Like the other optional terms, it is skipped (always 0) when its weight is 0. New helpers: `base_heading()`, `heading_error()`, `wrap_angle()`.
- `configs/train_config.yaml`: `heading_sigma: 0.25` and `reward_scales.heading_hold: 0.0`, with the planned value in brackets (heading_hold 0.5, heading_sigma 0.25).
- `scripts/gait_stats.py`: "heading change" now uses the **world heading** (end − start, unwrapped from the quaternion). The old number (body-frame yaw rate × time, added up) is still saved as `heading_change_yaw_rate_integral_rad`, so old reports can be compared. Older gait files hold the old number under `heading_change_rad`. Also new: `heading_change_abs_rad_mean` (left and right turns do not cancel) and heading_hold in the reported terms at its planned weight 0.5.
- `scripts/heading_stats.py` (new): the throwaway script from the heading check, made into a proper script. Same loading as `evaluate.py` (`--checkpoint`, the run's own config and VecNormalize, deterministic, seeds 0–19 = the n20 commands). It prints and saves `results/<run_id>/eval/<run_id>_<steps>_heading[_<tag>].json`: a per-episode table (command, heading change, sideways drift, mean |yaw rate|, forward speed) and a summary (mean and std of heading change, left/right counts, mean |heading change|, biggest turn, mean sideways drift, slow-drift RMS, wobble RMS, wobble per gait cycle, wobble frequencies, correlation of command with heading change).

**Why**
- Run N's turning is a slow drift whose direction depends on the command speed (see "Heading check (Run N)"). tracking_ang_vel sees only the turning rate, and at a drift of 0.016 rad/s it already pays 0.999, so it barely feels the drift. heading_hold sees the heading error that builds up over the episode.

**Checks (no training)**
- Import and unit check: the wrapped error is −2° for heading +179° against target −179°, +2° the other way, −20° for +170° against −170°, +20° for +10° against −10°. Rotating the trunk in the env gives the expected heading, error and term (30° → 0.334). The observation is 50 numbers with the gait clock. `scripts/check_env.py`: API check ok.
- Regression: Run N final with heading_hold at weight 0 (its own config has no heading keys, so the defaults apply), seeds 0–2, deterministic: returns 2637.6401, 2738.7207, 2710.063 and forward speeds 1.7982, 1.3405, 1.4482 m/s, **exactly** the same as `ppo_flat_terrain_20261204-175432_final_n20.json`. No eval file was written in the repo.
- The new scripts on Run N final reproduce the heading check: mean |heading change| 11.0°, biggest turn 39.0°, mean |sideways drift| 2.99 m, correlation −0.743, slow drift RMS 0.0164 rad/s, wobble RMS 0.0988 rad/s, 0.56° per gait cycle, 17 left / 3 right. gait_stats gives heading change +0.06 rad (world) and −0.10 rad (old yaw-rate integral), as before. Their output files were moved out of the repo.
- Under the planned weight 0.5, Run N final would already earn heading_hold +0.464 per step on average (term 0.93), because most episodes keep their heading within a few degrees. The big gains are in the episodes that turn 15–39°.
- Smoke test (`--smoke`, 4096 steps, heading_hold 0.5, heading_sigma 0.25, gait clock 0.35 s): ran to the end. Its config holds both keys, and env steps built from it show heading_hold in `info["reward_terms"]` (0.500, 0.4996, 0.4989 in the first 3 steps). It wrote `models/smoke_ppo_flat_terrain_20261204-184929_*` (2048, 4096 and final models with their VecNormalize files), `results/smoke_ppo_flat_terrain_20261204-184929/` (config, progress, reward curve, summary), `runs/smoke_ppo_flat_terrain_20261204-184929/` and `logs/smoke_heading_hold.log`, all git-ignored. Nothing was deleted.

## Run O: fine-tune Run N with a heading-hold reward, `ppo_flat_terrain_20261204-185311`

**Changes vs Run N** (everything else exactly as Run N):
- `--init-from models/ppo_flat_terrain_20261204-175432_final.zip` (Run N final), 1.5M further steps (1,507,328), checkpoints every 100k.
- `env.reward_scales.heading_hold`: 0 → **0.5**; `env.heading_sigma`: **0.25**.

**Reason:** Run N's turning is a slow drift whose direction depends on the command speed (left 15–19° at the slowest commands, right 36–39° at the fastest; see "Heading check (Run N)"). tracking_ang_vel cannot see it: at that drift it already pays 0.999. heading_hold sees the heading error that builds up. Note: the heading error is **not** in the observation, so the policy cannot see how far it has turned. It can only learn to cancel the speed-dependent bias of its gait, not correct a turn once it has happened.

Command:
```
python src/train.py --init-from models/ppo_flat_terrain_20261204-175432_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.reward_scales.heading_hold=0.5 --set env.heading_sigma=0.25
```
Trained on commit 1fcbd5a, `git_uncommitted_changes: false`. 8.0 min.

**Training:** ep_len_mean stayed 1000 the whole run. ep_rew_mean (now including heading_hold): 3040 at the start, down to about 2600, then 2740 at 500k, 2950 at 1M and 3070 at the end. approx_kl 0.018 at 500k, 0.029 at 1M, 0.031 at the end; above 0.03 in 23 of 91 updates (highest 0.161), so many updates were cut short by target_kl.

**Evaluation:** deterministic, 20 episodes, seeds 0–19 (the n20 commands), each checkpoint's own config: `evaluate.py`, `gait_stats.py` and `heading_stats.py` (`--tag n20`) on 500k, 1M and final; `joint_stats.py` and the video (`--episodes 20 --tag n20 --record --slowmo 0.25`) on the final only. Run N's heading numbers come from `heading_stats.py` run on Run N final (same numbers as the heading check).

| | Run N final | O 500k | O 1M | O final |
|---|---|---|---|---|
| Falls | 0/20 | 0/20 | 0/20 | 0/20 |
| Forward speed | +1.382 m/s | +1.382 m/s | +1.376 m/s | +1.381 m/s |
| Speed by band (1.0–1.33 / 1.33–1.67 / 1.67–2.0) | 1.14 / 1.53 / 1.81 | 1.21 / 1.48 / 1.71 | 1.16 / 1.50 / 1.78 | 1.15 / 1.52 / 1.80 |
| Mean \|heading change\| | 11.0° | 74.5° | 19.6° | **11.6°** |
| Heading change, mean (left / right episodes) | +3.4° (17 / 3) | +71.3° (17 / 3) | +17.9° (15 / 5) | +10.3° (17 / 3) |
| Biggest turn | 39.0° | 147.3° | 55.4° | **30.5°** |
| Mean \|sideways drift\| | 2.99 m | 11.66 m | 4.46 m | 3.11 m |
| Correlation of command with heading change | −0.74 | −0.98 | −0.72 | **−0.37** |
| Slow drift RMS | 0.0164 rad/s | 0.0786 rad/s | 0.0220 rad/s | **0.0128 rad/s** |
| Wobble RMS (heading swing per gait cycle) | 0.0988 rad/s (0.56°) | 0.2142 rad/s (1.71°) | 0.1206 rad/s (0.83°) | **0.0839 rad/s (0.43°)** |
| heading_hold term, mean per step (0–1) | 0.928 | 0.521 | 0.841 | 0.930 |
| FL / FR / RL / RR on the ground | 53.4 / 45.5 / 42.5 / 39.0 % | 52.0 / 45.0 / 44.9 / 44.0 % | 56.9 / 44.0 / 42.2 / 43.9 % | 57.7 / 45.2 / 42.9 / 42.6 % |
| Air time per landing | .152 / .190 / .201 / .214 s | .090 / .192 / .192 / .196 s | .144 / .196 / .202 / .197 s | .141 / .191 / .199 / .201 s |
| Lifts per s | 3.07 / 2.90 / 2.90 / 2.85 | 5.34 / 2.90 / 2.90 / 2.85 | 3.00 / 2.90 / 2.90 / 2.85 | 3.00 / 2.90 / 2.90 / 2.85 |
| Feet down 4 / 3 / 2 / 1 / 0 (%) | 0.0 / 0.3 / 82.1 / 15.1 / 2.5 | 0.0 / 5.4 / 75.6 / 18.4 / 0.5 | 0.0 / 1.6 / 85.0 / 11.8 / 1.5 | 0.0 / 2.9 / 83.6 / 12.4 / 1.1 |
| trot_timing / diagonal pairs agree | 0.977 / 82.7 % | 0.958 / 73.2 % | 0.981 / 84.9 % | 0.982 / 82.9 % |
| Trunk height / roll | 0.285 m / +3.87° | 0.280 m / +6.77° | 0.283 m / +6.03° | 0.283 m / +5.82° |
| Action at the limit (mean over 12 joints) | 62.4 % | – | – | 60.5 % |

O final, heading change by command: the two lowest commands (1.006 and 1.009 m/s) are now straight (−2.6° and +0.8°; Run N +15.8° and +18.7°); the 2 fastest (1.857 and 1.907 m/s) turn **left** 9.5° and 15.1° (Run N right 35.6° and 39.0°); 1.41–1.66 m/s stay within ±7.4°; but **1.082–1.330 m/s now turn left 18–31°** (Run N 2.5–18°), with the biggest turn (30.5°) at 1.185 m/s.

**Run O final, joint check** (`scripts/joint_stats.py`): action at the limit on 60.5 % of steps (Run N 62.4 %); mean |raw output| 1.26, beyond 1 on 60.0 %. FR_hip −13.3° (std 1.7°), RR_hip −9.7° (std 4.4°), FL_hip −7.5°; RL_hip +0.6° with std 11.5°.

**Extra check, not part of the standard evaluation: O final with stochastic actions** (read-only script outside the repo, same loading, `deterministic=False`, `model.set_random_seed(0)`; its deterministic numbers match the eval and gait files above): 0 falls, +1.344 m/s (1.13 / 1.47 / 1.74), mean |heading change| 6.8°, biggest turn 19.8°, mean |sideways drift| 2.15 m, correlation −0.36, trot_timing 0.973, diagonal agree 80.5 %, feet down 2 = 82.6 %, air time per landing .128 / .188 / .197 / .202 s. (Run N stochastic: +1.341 m/s, trot_timing 0.969, 79.8 %.)

**Success targets** (mean |heading change| ≤ 6°, biggest turn ≤ 20°, speed ≥ 1.30 m/s, trot_timing ≥ 0.95, 0 falls): O final meets speed, trot_timing and falls, but **not** the two heading targets (11.6° and 30.5°).

**Verdict:**
- **Run O does not beat Run N overall; Run N stays the best model.** The mean |heading change| is the same (11.6° against 11.0°), and the success targets for heading are missed.
- What did improve: the biggest turn (30.5° against 39.0°), the fastest commands no longer swing hard right, the slow drift (0.0128 against 0.0164 rad/s), the wobble (0.43° against 0.56° per cycle) and the link between command and heading (−0.37 against −0.74). Speed, gait and falls are as good as Run N.
- What got worse: commands 1.08–1.33 m/s now drift left 18–31°, the right-side-up roll grew (+5.8° against +3.9°) and FL is on the ground more (57.7 % against 53.4 %).
- **Training went through a bad phase first.** At 500k the robot turned left up to 147° (mean 74.5°) before recovering. This fits the heading error not being in the observation: the policy and its value estimate cannot tell how far the robot has turned, so the heading reward is a noisy signal. The mean heading_hold term ends at 0.930, the same as Run N would earn (0.928), so on average the policy did not gain anything from it.
- The video: 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 10.7 MB), in `media/videos/ppo_flat_terrain_20261204-185311/`. Made in the same call as the 20-episode evaluation (`--episodes 20 --tag n20 --record`), so no extra eval file was written.

### My video observations


## Code change: heading error in the observation (heading_obs) and widening with --init-from

No training. Everything new is off by default, so every older run still reproduces exactly.

**What changed**
- `src/envs/quadruped_env.py`: a new setting **heading_obs** (default false). When true, 2 numbers are added at the end of the observation: sin and cos of the heading error (world heading minus the heading stored at reset, the same error heading_hold uses). With the gait clock the observation grows from 50 to 52 numbers. At reset they are 0 and 1. A new method `observation_layout()` lists the observation's parts in order, with their sizes.
- `configs/train_config.yaml`: `heading_obs: false`, planned value `[true]`.
- `src/train.py`: `--init-from` can now **widen** the network. If the new run's observation is the parent's observation plus new parts at the end (checked by part name against the parent's own `results/<run_id>/config.yaml`), the parent's weights are copied and the new inputs get **zero weights** in the first layer of the policy network and of the value network. The new inputs start with mean 0 and variance 1 in the observation statistics. So at the start the new run acts exactly like the parent; training then decides how to use the new inputs. The run's `config.yaml` records `init_from.widened_inputs`. Any other change in the observation is refused with an error, as before.

**Why**
- Run O showed that a heading reward alone does not fix the drift: the policy cannot see how far it has turned. With the heading error in the observation it can steer back. Widening Run N keeps its gait and avoids a fresh run of about 5M steps.

**Checks (no training)**
- Unit check: with heading_obs the observation is 52 numbers, the last two are (0, 1) at reset and (0.5, 0.866) after the trunk is turned 30° left. `check_env` with heading_obs: ok. Without it the sizes are unchanged (48, or 50 with the gait clock).
- Regression: Run N final with the new code (heading_obs off), seeds 0–2: returns 2637.6401, 2738.7207, 2710.063 and forward speeds 1.7982, 1.3405, 1.4482 m/s, exactly as in `ppo_flat_terrain_20261204-175432_final_n20.json`.
- Widening: Run N final widened to 52 inputs (heading_obs on, heading_hold 0) gives **exactly** the same three returns and speeds. On random inputs, whatever the 2 new inputs hold, the actions and values are identical (largest difference 0).
- Error case: a new run without the gait clock but with heading_obs, from Run N (which has the clock), is refused, because its observation does not start with Run N's.
- Smoke test (`--smoke --init-from` Run N final, Run N's settings plus heading_hold 0.5 and heading_obs true, 8192 steps, n_steps 512): printed "Widened the network: new inputs ['heading_error'] start with zero weights", ran to the end (ep_len_mean 1000), and its `config.yaml` records `widened_inputs: [heading_error]`. Its saved observation statistics have 52 entries, with the new two still at mean 0 and variance 1.0. It wrote `models/smoke_ppo_flat_terrain_20261204-191052_*` (4096, 8192 and final models with their VecNormalize files), `results/smoke_ppo_flat_terrain_20261204-191052/`, `runs/smoke_ppo_flat_terrain_20261204-191052/` and `logs/smoke_heading_obs.log`, all git-ignored. Nothing was deleted.
- Note: the observation statistics carry Run N's count (about 8 million steps), so the new inputs' mean and variance will change only slowly during a 1.5M-step run. In practice the policy sees the heading error close to its raw sin and cos values, which are already between −1 and 1.

## Run P: Run N widened with the heading error in the observation, plus heading_hold, `ppo_flat_terrain_20261204-191258`

**Changes vs Run N** (everything else exactly as Run N):
- `--init-from models/ppo_flat_terrain_20261204-175432_final.zip` (Run N final), **widened** from 50 to 52 inputs (the new inputs start with zero weights, so it starts out acting exactly like Run N); 1.5M further steps (1,507,328), checkpoints every 100k.
- `env.heading_obs`: false → **true** (sin and cos of the heading error at the end of the observation).
- `env.reward_scales.heading_hold`: 0 → **0.5**; `env.heading_sigma`: **0.25**.

So the only difference from Run O is that the policy can now see its heading error.

**Reason:** Run O's heading reward did not reduce the mean drift (11.6° against 11.0°), most likely because the policy could not see how far it had turned. With the heading error in the observation it can steer back.

Command:
```
python src/train.py --init-from models/ppo_flat_terrain_20261204-175432_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.reward_scales.heading_hold=0.5 --set env.heading_sigma=0.25 --set env.heading_obs=true
```
Trained on commit 37ae0a8, `git_uncommitted_changes: false`. 7.7 min.

**Training:** ep_len_mean stayed 1000 the whole run. ep_rew_mean (including heading_hold): 3051 at the start, lowest 2526 (at 557k), 2570 at 500k, 2740 at 1M and 2984 at the end, so it had not yet climbed back to the start. approx_kl 0.023 at 500k, 0.036 at 1M; above 0.03 in 19 of 91 updates (highest 0.176).

**Evaluation:** as for Run O: deterministic, 20 episodes, seeds 0–19, own config; `evaluate.py`, `gait_stats.py` and `heading_stats.py` (`--tag n20`) on 500k, 1M and final; `joint_stats.py` and the video (`--episodes 20 --tag n20 --record --slowmo 0.25`) on the final only.

| | Run N final | Run O final | P 500k | P 1M | P final |
|---|---|---|---|---|---|
| Falls | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Forward speed | +1.382 m/s | +1.381 m/s | +1.398 m/s | +1.331 m/s | +1.349 m/s |
| Speed by band (1.0–1.33 / 1.33–1.67 / 1.67–2.0) | 1.14 / 1.53 / 1.81 | 1.15 / 1.52 / 1.80 | 1.25 / 1.48 / 1.69 | 1.10 / 1.46 / 1.76 | 1.11 / 1.49 / 1.77 |
| Mean \|heading change\| | 11.0° | 11.6° | 145.7° | 21.3° | **10.1°** |
| Heading change, mean (left / right episodes) | +3.4° (17 / 3) | +10.3° (17 / 3) | +145.7° (20 / 0) | −17.4° (5 / 15) | −1.4° (6 / 14) |
| Biggest turn | 39.0° | 30.5° | 181.6° | 65.2° | **23.4°** |
| Mean \|sideways drift\| | 2.99 m | 3.11 m | 18.64 m | 4.79 m | **2.15 m** |
| Correlation of command with heading change | −0.74 | −0.37 | +0.64 | −0.74 | −0.07 |
| Slow drift RMS | 0.0164 rad/s | 0.0128 rad/s | 0.1264 rad/s | 0.0367 rad/s | 0.0191 rad/s |
| Wobble RMS (heading swing per gait cycle) | 0.0988 rad/s (0.56°) | 0.0839 rad/s (0.43°) | 0.1760 rad/s (1.34°) | 0.2226 rad/s (1.98°) | 0.1540 rad/s (1.15°) |
| heading_hold term, mean per step (0–1) | 0.928 | 0.930 | 0.193 | 0.830 | 0.943 |
| FL / FR / RL / RR on the ground | 53.4 / 45.5 / 42.5 / 39.0 % | 57.7 / 45.2 / 42.9 / 42.6 % | 55.8 / 46.6 / 46.8 / 32.8 % | 52.3 / 44.0 / 43.6 / 36.2 % | 51.7 / 45.5 / 41.9 / 38.7 % |
| Air time per landing | .152 / .190 / .201 / .214 s | .141 / .191 / .199 / .201 s | .149 / .186 / .186 / .235 s | .152 / .196 / .197 / .224 s | .154 / .190 / .203 / .215 s |
| Lifts per s | 3.07 / 2.90 / 2.90 / 2.85 | 3.00 / 2.90 / 2.90 / 2.85 | 2.96 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 |
| Feet down 4 / 3 / 2 / 1 / 0 (%) | 0.0 / 0.3 / 82.1 / 15.1 / 2.5 | 0.0 / 2.9 / 83.6 / 12.4 / 1.1 | 0.0 / 2.8 / 76.9 / 19.8 / 0.5 | 0.0 / 0.7 / 77.2 / 19.6 / 2.5 | 0.0 / 0.6 / 79.6 / 16.8 / 3.0 |
| trot_timing / diagonal pairs agree | 0.977 / 82.7 % | 0.982 / 82.9 % | 0.959 / 75.7 % | 0.969 / 79.6 % | 0.972 / 81.6 % |
| Trunk height / roll | 0.285 m / +3.87° | 0.283 m / +5.82° | 0.289 m / −3.28° | 0.292 m / −0.97° | 0.291 m / **+0.91°** |
| Action at the limit (mean over 12 joints) | 62.4 % | 60.5 % | – | – | 59.1 % |

P final, heading change by command: 1.006–1.107 m/s within ±5.4° (Run N turned left 15–19° on most of these); 1.41–1.435 m/s within ±8°; but 1.255 and 1.330 m/s turn left 19.9° and 23.4°, 1.555–1.663 m/s turn right 14–21°, and the 2 fastest turn left 10.9° and 16.7° (Run N right 35.6° and 39.0°).

**Run P final, joint check** (`scripts/joint_stats.py`): action at the limit on 59.1 % of steps (Run N 62.4 %); mean |raw output| 1.21, beyond 1 on 58.7 %. **FR_hip is no longer held near its limit:** −5.5° with std 6.8° (Run N −11.1°, std 3.6°; Run O −13.3°, std 1.7°). The other hips −4.5° to −0.6°, std 10.7–11.7°.

**Extra check, not part of the standard evaluation: P final with stochastic actions** (read-only script outside the repo, same loading, `deterministic=False`, `model.set_random_seed(0)`; its deterministic numbers match the files above): 0 falls, +1.313 m/s (1.11 / 1.44 / 1.69), mean |heading change| 18.5°, biggest turn 36.6°, mean |sideways drift| 4.38 m, correlation −0.82, trot_timing 0.967, diagonal agree 79.5 %. So with the training noise it drifts more than deterministic (Run N stochastic: +1.341 m/s, trot_timing 0.969).

**Success targets** (mean |heading change| ≤ 6°, biggest turn ≤ 20°, speed ≥ 1.30 m/s, trot_timing ≥ 0.95, 0 falls): P final meets speed (1.349), trot_timing (0.972) and falls, but **not** the two heading targets (10.1° and 23.4°), though it is closer than Run N and Run O.

**Verdict:**
- **Run P does not meet the targets and is not a clear win over Run N, so Run N stays the best model for now.**
- Better than Run N: biggest turn 23.4° against 39.0°, mean |sideways drift| 2.15 m against 2.99 m, mean |heading change| 10.1° against 11.0°, no link left between command and heading (correlation −0.07), the trunk is almost level side to side (roll +0.9° against +3.9°), and FR_hip is no longer held near its limit.
- Worse than Run N: speed −0.033 m/s (1.349 against 1.382), a little less clean trot (0.972 / 81.6 % against 0.977 / 82.7 %), twice the per-step yaw wobble (1.15° against 0.56° per gait cycle), and with stochastic actions it drifts more than it does deterministically (18.5° mean |heading change|; Run N's stochastic pass was measured before heading_stats.py existed, so there is no matching Run N number).
- **Training went through the same bad phase as Run O, but deeper:** at 500k it turned left in all 20 episodes (up to 182°); at 1M it turned right at the faster commands (up to 65°); by the end it was back near straight. The reward had not yet climbed back to its starting level (2984 against 3051), so the run may not be finished learning.
- The video: 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps, 10.9 MB), in `media/videos/ppo_flat_terrain_20261204-191258/`. Made in the same call as the 20-episode evaluation (`--episodes 20 --tag n20 --record`), so no extra eval file was written.

### My video observations


### Multi-view check of Run N, O and P final

Read-only check: a script outside the repo replayed each final model as `evaluate.py` does (own config, VecNormalize, deterministic, seeds 0–19) and rendered extra camera views (top-down, front, rear, left side, and a wide high view), plotted all 20 paths from above, and plotted heading, roll, pitch and foot contacts over time. The pictures are in `logs/preview/` (git-ignored); nothing was written in the tracked repo.

- **Paths are smooth arcs in all three runs, with no S-shapes.** Each command gives its own steady turn: Run N curves left at the slow commands (3–4 m) and hard right at the two fastest (−10 m); Run O curves left on almost all commands (up to 6 m); Run P fans out both ways (up to 6 m left and 4.5 m right). So **Run P does not steer back** once it has turned, even though the heading error is now in its observation: on seed 1 (1.33 m/s) its heading climbs steadily to +23° over 20 s, while Run N stays at about +3°. Run P mostly learned a different per-command bias, not feedback, which is why it misses the heading targets.
- **The top-down view shows it too:** at 10 s on seed 1, Run N's trunk is lined up with the start direction, while Run P's is visibly turned left.
- **Side lean (roll):** each step rocks the trunk by about 4° peak-to-peak in all three runs. The middle of that rocking is +4° for Run N, +6° for Run O and +0.5° for Run P, so Run P runs almost level. Front and rear views agree.
- **Foot placement (sideways, body frame, seed 1):** Run N places its feet unevenly, FR 0.169 m out against FL 0.095 m (standing 0.127 m), so it steps wide on the right; Run P is more even (FL 0.102 / FR 0.141, RL 0.116 / RR 0.127). Run O is like Run N (FR 0.181).
- **Gait:** the foot-contact pattern is the same clean diagonal trot in all three (FL with RR, FR with RL), with FL on the ground longest. Pitch rocks by about ±2° in all three, and the trunk height moves by only 3–5 mm (very little bounce). Side views look nearly the same for N and P.
- **Yaw wobble:** over 2 s, Run P's heading wobbles by about ±1° with sharper spikes, Run N's by about ±0.4°. This matches the higher wobble RMS of Run P.

## Run Q: Run P continued for 1.5M more steps, `ppo_flat_terrain_20261204-193814`

**Changes vs Run P:** none in the settings. `--init-from models/ppo_flat_terrain_20261204-191258_final.zip` (Run P final, already 52 inputs, so no widening), 1.5M further steps (1,507,328). Together, Runs P and Q add 3M steps on top of Run N.

**Reason:** Run P's reward was still climbing at the end (2984 against 3051 at its start), and the multi-view check showed it had not yet learned to steer back; more training might teach it to use the heading input.

Command: Run P's command with `--init-from models/ppo_flat_terrain_20261204-191258_final.zip`. Trained on commit 17b292b, `git_uncommitted_changes: false`. 7.5 min.

**Training:** ep_len_mean stayed 1000. ep_rew_mean 2981 at the start, lowest 2664 (at 475k), 2690 at 500k, 2890 at 1M, 3014 at the end. approx_kl 0.019 at 500k, 0.027 at 1M; above 0.03 in 22 of 91 updates (highest 0.187).

**Evaluation:** as for Run P (deterministic, 20 episodes, seeds 0–19, own config; eval, gait and heading on 500k, 1M and final; joint check and video on the final).

| | Run N final | Run P final | Q 500k | Q 1M | Q final |
|---|---|---|---|---|---|
| Falls | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Forward speed | +1.382 m/s | +1.349 m/s | +1.300 m/s | +1.372 m/s | +1.387 m/s |
| Speed by band | 1.14 / 1.53 / 1.81 | 1.11 / 1.49 / 1.77 | 1.10 / 1.41 / 1.69 | 1.16 / 1.49 / 1.78 | 1.17 / 1.51 / 1.81 |
| Mean \|heading change\| | 11.0° | 10.1° | 72.7° | 36.9° | **25.5°** |
| Heading change, mean (left / right) | +3.4° (17 / 3) | −1.4° (6 / 14) | −36.2° (7 / 13) | −15.5° (6 / 14) | −22.7° (5 / 15) |
| Biggest turn | 39.0° | 23.4° | 120.4° | 59.3° | **46.6°** |
| Mean \|sideways drift\| | 2.99 m | 2.15 m | 13.47 m | 7.64 m | 6.05 m |
| Correlation of command with heading change | −0.74 | −0.07 | −0.93 | −0.67 | −0.52 |
| Slow drift / wobble RMS | 0.0164 / 0.0988 rad/s | 0.0191 / 0.1540 | 0.0712 / 0.2763 | 0.0420 / 0.2071 | 0.0341 / 0.1647 |
| Wobble per gait cycle | 0.56° | 1.15° | 2.18° | 1.36° | 1.15° |
| heading_hold term (0–1) | 0.928 | 0.943 | 0.407 | 0.646 | 0.774 |
| FL / FR / RL / RR on the ground | 53.4 / 45.5 / 42.5 / 39.0 % | 51.7 / 45.5 / 41.9 / 38.7 % | 51.0 / 49.1 / 44.0 / 36.4 % | 51.4 / 47.7 / 43.2 / 36.0 % | 51.4 / 47.0 / 43.0 / 36.9 % |
| Air time per landing | .152 / .190 / .201 / .214 s | .154 / .190 / .203 / .215 s | .168 / .177 / .196 / .223 s | .155 / .183 / .198 / .224 s | .155 / .185 / .199 / .221 s |
| Lifts per s | 3.07 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 | 2.92 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 |
| Feet down 4 / 3 / 2 / 1 / 0 (%) | 0.0 / 0.3 / 82.1 / 15.1 / 2.5 | 0.0 / 0.6 / 79.6 / 16.8 / 3.0 | 0.0 / 0.4 / 80.9 / 17.5 / 1.2 | 0.0 / 0.5 / 80.3 / 16.1 / 3.1 | 0.0 / 0.5 / 80.5 / 15.7 / 3.3 |
| trot_timing / diagonal agree | 0.977 / 82.7 % | 0.972 / 81.6 % | 0.972 / 80.3 % | 0.967 / 80.0 % | 0.971 / 81.3 % |
| Trunk height / roll | 0.285 m / +3.87° | 0.291 m / +0.91° | 0.290 m / +0.90° | 0.290 m / +0.67° | 0.290 m / +0.77° |
| Action at the limit | 62.4 % | 59.1 % | – | – | 59.7 % |

Q final, heading change by command: 1.006–1.107 m/s turn left 3–7°; everything from 1.155 m/s up turns **right**, most of all 1.255–1.435 m/s (−40° to −47°); the 2 fastest −19.7° and −21.6°.

**Joint check (Q final):** action at the limit 59.7 %; FR_hip −6.6° (std 5.8°), still free like Run P. **Stochastic pass (read-only script, not part of the standard evaluation):** 0 falls, +1.343 m/s, mean |heading change| 10.3°, biggest 30.5°, trot_timing 0.965.

**Paths and traces** (same read-only multi-view script as for Run P; pictures in `logs/preview/`, git-ignored): all 20 Run Q paths are again smooth arcs, now mostly curving right (up to 11 m to the side), with no S-shapes. On seed 1 (1.33 m/s) the heading falls steadily to −44° over 20 s. Roll stays near level (+1.5° mean on seed 1); pitch rocks a little more (up to +3.8°).

**Verdict:**
- **Run Q is worse than Run P and worse than Run N on heading** (mean 25.5°, biggest 46.6°), with the same speed and gait. **Run N stays the best model.** Run P remains the straightest of the heading runs.
- **Three fine-tuning runs (O, P, Q) all swung hard to one side in their first ~500k steps and then only partly came back**, each ending with a different per-command turn: O mostly left, P both ways, Q mostly right. The policy has still not learned to correct its heading from the observation. More training of the same kind moved the bias around instead of removing it.
- The video: 0.25×, final checkpoint, deterministic, first 3 episodes (120.0 s, 7503 frames, 62.5 fps), in `media/videos/ppo_flat_terrain_20261204-193814/`.

### My video observations


## Code change: heading command (turning-rate command from the heading error) and practice turns

No training. Everything new is off by default, so every older run still reproduces exactly.

**What changed**
- `src/envs/quadruped_env.py`, idea from legged_gym (Rudin et al., 2021; no code copied):
  - **heading_command** (default false): every step, before the reward and the observation, the turning-rate command (`command[2]`, already part of the observation and of tracking_ang_vel) is set to −heading_command_gain × heading error, limited to ±heading_command_max. Defaults: gain 0.5 (rad/s per rad), max 1.0 rad/s. So a heading 20° left of the target gives a command of −0.175 rad/s (turn right). It replaces the sampled ang_vel_yaw command.
  - **heading_target_range** (default [0, 0]): at reset the target heading is the start heading plus a random offset from this range, so the robot practises turning to a new heading. When the range is [0, 0] no random number is drawn, so older runs reproduce exactly, and the forward commands for each seed stay the same either way.
  - `evaluation_config()`: a copy of an env config with heading_target_range set to [0, 0]. `evaluate.py`, `gait_stats.py`, `heading_stats.py` and `joint_stats.py` now use it, so evaluation always holds the start heading and stays comparable with earlier runs.
- `configs/train_config.yaml`: `heading_command: false`, `heading_command_gain: 0.5`, `heading_command_max: 1.0`, `heading_target_range: [0.0, 0.0]`, planned values in brackets (true, 0.5, 1.0, [−0.52, 0.52] rad = ±30°).
- The observation does not change (50 numbers with the gait clock), so `--init-from` Run N works without widening.

**Why**
- Runs O, P and Q never learned to steer back: the heading reward and the heading input only moved the per-speed turn around. With a heading command, steering back is a fixed rule outside the network, and the policy only has to follow a turning-rate command, which tracking_ang_vel rewards at every step. The practice turns give it varied turning commands to learn from.

**Checks (no training)**
- Unit check: heading +20° → command −0.175 rad/s, −20° → +0.175, −90° → +0.785, 180° → limited to 1.0. Practice offsets over 200 resets lie in −29.7° to +29.8°, and the command at reset matches. The forward commands per seed are the same with and without offsets. `evaluation_config` sets the range to [0, 0]. `check_env` with the heading command and offsets: ok.
- Regression: Run N final with the new code, seeds 0–2: returns and forward speeds exactly as in `ppo_flat_terrain_20261204-175432_final_n20.json`.
- **Run N under the heading command, without any training** (read-only, seeds 0–19, deterministic): mean |heading change| **0.6°**, biggest turn 1.7°, mean |sideways drift| 1.63 m, 0 falls, but speed +1.375 m/s with the top band slowed to 1.64 m/s (Run N 1.81), trot_timing **0.945**, diagonal agree **69.2 %** (Run N 82.7 %), FL lifting 4.4 times per second, yaw rate 0.186 rad/s. Stochastic: 1.8° mean, 6.8° biggest, +1.258 m/s. With a +30° target offset it turned to the new heading within about 5 s without falling.
  - **Why it already works, and why the gait suffers:** Run N was always trained with a turning command of exactly 0, so its observation statistics give that input a spread of about 0. Any small command (for example 0.006 rad/s) is scaled up to the input limit (±10). So untrained Run N steers "full left" or "full right" all the time: the heading holds within 2°, but the turning rate swings by ±0.3–0.45 rad/s and the trot gets less clean.
- Smoke test (`--smoke --init-from` Run N final, Run N's settings plus heading_command true and heading_target_range [−0.52, 0.52], heading_hold 0, 8192 steps, n_steps 512): ran to the end (ep_len_mean 1000), no widening, the config holds the new keys, and resets give offsets such as +19.3°, +2.8° and −7.9° with matching commands. After the smoke run the turning-command input's spread in the observation statistics is still only 0.0019 (count about 8 million), so in a 1.5M-step run that input will stay mostly at its limit, telling the policy only which way to turn. It wrote `models/smoke_ppo_flat_terrain_20261204-195601_*`, `results/smoke_ppo_flat_terrain_20261204-195601/`, `runs/smoke_ppo_flat_terrain_20261204-195601/` and `logs/smoke_heading_command.log`, all git-ignored. Nothing was deleted.

## Run R: fine-tune Run N with the heading command and practice turns, `ppo_flat_terrain_20261204-201155`

**Changes vs Run N** (everything else exactly as Run N; heading_hold stays 0, heading_obs stays off):
- `--init-from models/ppo_flat_terrain_20261204-175432_final.zip` (Run N final; observation unchanged, no widening), 1.5M further steps (1,507,328).
- `env.heading_command`: false → **true** (turning-rate command = −0.5 × heading error, limited to ±1.0 rad/s).
- `env.heading_target_range`: [0, 0] → **[−0.52, 0.52]** rad (practice turns: random target offset of up to ±30° at each reset). Evaluation always uses offset 0.

**Reason:** Runs O, P and Q did not learn to steer back. With the heading command the steering-back is a fixed rule outside the network; the policy only has to follow a turning-rate command, which tracking_ang_vel rewards every step. Untrained Run N already held its heading this way but steered jerkily (trot_timing 0.945); training should make the steering smooth.

Command:
```
python src/train.py --init-from models/ppo_flat_terrain_20261204-175432_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.heading_command=true --set 'env.heading_target_range=[-0.52,0.52]'
```
Trained on commit 173bb0a, `git_uncommitted_changes: false`. 7.8 min.

**Training:** ep_rew_mean 2479 at the start (lower than Run N's runs, because tracking_ang_vel now has real commands to follow), 2330 at 500k, 2480 at 1M, 2554 at the end. **ep_len_mean dipped to 896 (at 442k)**: some training episodes fell during the practice turns; it was back at 1000 by 1M and stayed there. approx_kl 0.018 at 500k, 0.033 at 1M; above 0.03 in 16 of 91 updates (highest 0.136). Unlike Runs O, P and Q, there was **no hard swing to one side** early on (2.0° on the first 5 commands at 500k).

**Evaluation:** deterministic, 20 episodes, seeds 0–19, own config with the target offset forced to 0 (`evaluation_config`), so the robot is asked to hold its start heading; `evaluate.py`, `gait_stats.py` and `heading_stats.py` (`--tag n20`) on 500k, 1M and final; `joint_stats.py` and the video (`--episodes 20 --tag n20 --record --slowmo 0.25`) on the final only. "N + heading command" is untrained Run N final with heading_command switched on (read-only script, same seeds).

| | Run N final | N + heading command (no training) | R 500k | R 1M | R final |
|---|---|---|---|---|---|
| Falls | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Forward speed | +1.382 m/s | +1.375 m/s | +1.350 m/s | +1.334 m/s | **+1.359 m/s** |
| Speed by band (1.0–1.33 / 1.33–1.67 / 1.67–2.0) | 1.14 / 1.53 / 1.81 | 1.22 / 1.47 / 1.64 | 1.16 / 1.47 / 1.67 | 1.11 / 1.46 / 1.76 | 1.12 / 1.50 / 1.80 |
| Mean \|heading change\| | 11.0° | 0.6° | 1.4° | 2.2° | **1.7°** |
| Biggest turn | 39.0° | 1.7° | 2.8° | 3.1° | **1.9°** |
| Mean \|sideways drift\| | 2.99 m | 1.63 m | 0.78 m | 1.23 m | **0.42 m** |
| Mean \|yaw rate\| | 0.080 rad/s | 0.186 rad/s | 0.189 rad/s | 0.153 rad/s | 0.098 rad/s |
| Slow drift / wobble RMS | 0.0164 / 0.0988 rad/s | – | 0.0136 / 0.2253 | 0.0099 / 0.1868 | 0.0080 / 0.1258 |
| Wobble per gait cycle | 0.56° | – | 1.74° | 1.42° | 0.73° |
| FL / FR / RL / RR on the ground | 53.4 / 45.5 / 42.5 / 39.0 % | 52.5 / 49.8 / 38.9 / 40.2 % | 53.4 / 42.6 / 43.2 / 39.2 % | 53.3 / 43.0 / 42.1 / 39.0 % | 53.8 / 46.3 / 42.3 / 39.8 % |
| Air time per landing | .152 / .190 / .201 / .214 s | .108 / .175 / .213 / .210 s | .121 / .200 / .198 / .213 s | .149 / .199 / .202 / .214 s | .148 / .187 / .201 / .211 s |
| Lifts per s | 3.07 / 2.90 / 2.90 / 2.85 | 4.38 / 2.90 / 2.90 / 2.85 | 3.84 / 2.90 / 2.90 / 2.85 | 3.12 / 2.90 / 2.90 / 2.85 | 3.13 / 2.90 / 2.90 / 2.85 |
| Feet down 4 / 3 / 2 / 1 / 0 (%) | 0.0 / 0.3 / 82.1 / 15.1 / 2.5 | 0.0 / 4.6 / 72.7 / 22.2 / 0.5 | 0.0 / 0.6 / 78.0 / 20.7 / 0.7 | 0.0 / 0.4 / 79.7 / 16.9 / 3.0 | 0.0 / 0.2 / 83.6 / 14.5 / 1.8 |
| trot_timing / diagonal pairs agree | 0.977 / 82.7 % | 0.945 / 69.2 % | 0.963 / 76.9 % | 0.976 / 82.3 % | **0.980 / 82.7 %** |
| Trunk height / roll | 0.285 m / +3.87° | 0.283 m / +2.36° | 0.287 m / +0.26° | 0.288 m / +1.77° | 0.287 m / +3.25° |
| Action at the limit (mean over 12 joints) | 62.4 % | – | – | – | 60.0 % |

R final, by command: every one of the 20 episodes ends 1.5–1.9° left of the start heading and 0.2–0.7 m from the start line. That small steady offset is what a "turn back in proportion to the error" rule leaves when the gait has a slight turning tendency: the robot settles where the small command it gets just cancels that tendency.

**Turn test** (read-only script, 10 seeds per target, the target heading set to a fixed offset from the start, deterministic):

| Target offset | Run R final: time to within 3° / final error / falls / speed | N + heading command: time to within 3° / final error / falls |
|---|---|---|
| +30° | 1.71 s / 1.6° / 0 of 10 / +1.321 m/s | 5.84 s (9 of 10 reached) / 2.4° / 0 |
| −30° | 1.99 s / 1.6° / 0 of 10 / +1.306 m/s | 4.29 s / 0.8° / 0 |
| +60° | 3.60 s / 1.6° / 0 of 10 / +1.323 m/s | 12.40 s (9 of 10 reached) / 5.2° / 0 |
| −60° | 3.53 s / 1.6° / 0 of 10 / +1.289 m/s | 8.24 s / 0.8° / 0 |

So Run R also learned to **turn on command**, smoothly and evenly to both sides, about 2–3 times faster than untrained Run N, without falling.

**Run R final, joint check:** action at the limit 60.0 % (Run N 62.4 %); FR_hip −10.2° (std 4.6°), close to Run N (−11.1°). **Stochastic pass** (read-only script): 0 falls, +1.320 m/s, mean |heading change| 1.6°, biggest 3.6°, mean |sideways drift| 0.37 m, trot_timing 0.968, diagonal agree 78.8 %.

**Paths and traces** (read-only multi-view script; pictures in `logs/preview/`, git-ignored): all 20 Run R paths are straight lines (at most 0.69 m to the side after 21–36 m). Untrained N + heading command points straight but slides steadily to the right (up to 2.6 m), and its FL foot takes extra short steps (two touchdowns per cycle at times), which explains its 4.38 lifts per s. Run R's roll, pitch, yaw wobble and foot pattern look like Run N's.

**Success targets** (mean |heading change| ≤ 6°, biggest turn ≤ 20°, speed ≥ 1.30 m/s, trot_timing ≥ 0.95, 0 falls): **Run R final meets all five** (1.7°, 1.9°, 1.359 m/s, 0.980, 0 falls).

**Verdict:**
- **Run R beats Run N and is the new best model.** It runs straight on every command (mean 1.7° against 11.0°, biggest 1.9° against 39.0°, sideways drift 0.42 m against 2.99 m), keeps the same clean trot (0.980 / 82.7 % against 0.977 / 82.7 %), and can now also turn to a new heading on command.
- The cost: 0.023 m/s slower on average (1.359 against 1.382 m/s; the top band is the same, 1.80 against 1.81), and slightly more yaw wobble per step (0.73° against 0.56° per gait cycle). The trunk still leans a little (+3.25°, Run N +3.87°).
- Why it worked where O, P and Q did not: the steering-back rule is fixed and outside the network, so the policy only needs a skill it can learn from every step (follow a turning-rate command), and the practice turns gave it varied commands to learn that skill.
- The video: 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes (120.0 s, 7503 frames, 62.5 fps), in `media/videos/ppo_flat_terrain_20261204-201155/`. Made in the same call as the 20-episode evaluation, so no extra eval file was written.
- Note for the README: running Run R needs `heading_command: true` in its config (saved in `results/ppo_flat_terrain_20261204-201155/config.yaml`); the heading command idea comes from legged_gym (Rudin et al., 2021), which is already in the references.

### My video observations


## Code change: leap command, leap rewards and leap_stats.py

No training. Everything new is off by default, so every older run still reproduces exactly.

**What changed**
- `src/envs/quadruped_env.py`:
  - **leap_command** (default false): adds one number at the end of the observation, the leap signal. It is 1 during the leap window and 0 at all other times. With the gait clock the observation grows from 50 to 51 numbers.
  - At reset, with probability **leap_probability** (default 0.5), the episode gets one leap command at a random time in **leap_time_range** (default 3–15 s). The **leap window** lasts **leap_duration** (0.5 s) and is followed by the **recovery time**, **leap_recovery** (1.0 s). When leap_command is false no random number is drawn, so the forward commands per seed stay the same.
  - **Airborne** means no part of the robot touches the floor (not only the feet), so landing on the knees or the trunk does not count as flight.
  - New reward terms, all weight 0 by default:
    - **leap_flight**: 1 for every step in the window where the robot is airborne.
    - **leap_height**: trunk height above **leap_height_ref** (0.30 m) during the window, 0 below it. Run R runs with the trunk at 0.287 m, so it pays only for a real rise.
    - **leap_landing**: 1, once, at the end of the recovery time, if the robot flew at least **leap_min_flight** (0.1 s) in the window and has not fallen.
  - During the window and the recovery time, the gait terms that would punish a leap are switched off (lin_vel_z, feet_air_time, diagonal_mismatch, feet_support, feet_stance_time, base_height, trot_timing, foot_clearance). Speed tracking, heading, orientation and the fall check stay on, so the robot must keep running forward and land upright.
  - `evaluation_config(env_cfg, leap_time=None)`: no leap at all by default, so running evaluations stay comparable with Run R; with `leap_time` every episode gets one leap command at that time. It refuses `leap_time` for a run trained without leap_command.
  - `info` gains `leap_phase` (None when there is no leap, else before, window, recovery or after) and `airborne`.
- `src/evaluate.py`: new `--leap-time` option (one leap command in every episode at that time).
- `scripts/leap_stats.py` (new): runs a checkpoint with one leap command per episode (default at 5 s, 20 episodes, seed 0, deterministic) and measures, per episode, the flight time, leap length, peak rise, speed and trot score before and after, and falls. Success means a flight of at least 0.2 s and no fall. Output: `results/<run_id>/eval/<run_id>_<steps>_leap[_tag].json`.
- `configs/train_config.yaml`: `leap_command: false`, `leap_probability: 0.5`, `leap_time_range: [3.0, 15.0]`, `leap_duration: 0.5`, `leap_recovery: 1.0`, `leap_height_ref: 0.30`, `leap_min_flight: 0.1`; reward weights `leap_flight`, `leap_height` and `leap_landing` at 0, planned values in brackets: [true], 2.0, 10.0, 20.0.

**Why**
- The goal is a forward leap while running, on command, with a safe and stable landing. The policy needs to know when to leap, so the command is an input. It needs a reason to leave the ground (flight and height rewards), a reason to land well (landing bonus, falls still end the episode) and freedom to break the trot for a moment (gait terms off for 1.5 s).
- The feasibility test (scripted push, read-only) showed that action_scale 0.25 already allows about 0.30 s of flight and 0.18 m of rise from running, so Run R's action_scale stays.

**Checks (no training)**
- Unit check, leap at 1.0 s: the window covers steps 50–74 (0.5 s), the recovery time steps 75–124 (1.0 s), and the leap signal is 1 only in the window. trot_timing is 0.75 before, 0 during the window and recovery, and 1.5 after. With the robot lifted 0.3 m by hand in the window, it is airborne, leap_flight pays 2.0 and leap_height 2.64; leap_landing pays 20 once, at step 125, after 11 flight steps. With probability 0.5, 196 of 400 resets got a leap, at 3.00–14.88 s. The forward commands per seed are the same with and without leaps. `check_env` with leap_command: ok.
- Regression: Run N final and Run R final with the new code, seeds 0–2: returns and forward speeds exactly as in their `_final_n20.json` files (Run R: 2607.7273, 2739.081, 2717.6577 and 1.7911, 1.327, 1.4215 m/s).
- Widening: Run R widened to 51 inputs (leap input with zero weights, mean 0 / variance 1) gives exactly the same returns and speeds on seeds 0–2, and the same action with the leap signal at 0 or 1.
- Smoke test (`--smoke --init-from` Run R final, Run R's settings plus leap_command true and the planned leap weights, 8192 steps, n_steps 512): ran to the end (ep_len_mean 1000). It printed the widening message, and the config records `widened_inputs: [leap]` and the leap keys. The first update hit target_kl (approx_kl 0.128) and stopped early, so the new rewards push the policy hard. Worth watching in the first 100k steps of Run S, as in Runs O–Q.
- `leap_stats.py` on the smoke model (almost Run R, 5 episodes): 0 % success, no falls, flight 0.02 s, rise 0.005 m, speed 1.51 → 1.50 m/s, trot 0.97 → 0.97. So the untrained policy ignores the command, and the 0.02 s is the normal one-step gap in a fast trot, well below the 0.2 s success line.
- The smoke run wrote `models/smoke_ppo_flat_terrain_20261204-205109_*`, `results/smoke_ppo_flat_terrain_20261204-205109/` (including the leap_stats file) and `runs/smoke_ppo_flat_terrain_20261204-205109/`, all git-ignored. Nothing was deleted.
- Note on the leap input's statistics: the signal is 1 for about 0.5 s in half of the 20 s episodes, so its running mean will be near 0.0125 and its spread near 0.11. A 1 then becomes about +9 after normalization, close to the ±10 limit: a strong, clear signal.

## Run S: Run R widened with the leap command and leap rewards, `ppo_flat_terrain_20261204-205926`

Run R's command (with `--init-from` Run R final instead of Run N) plus `--set env.leap_command=true --set env.reward_scales.leap_flight=2.0 --set env.reward_scales.leap_height=10.0 --set env.reward_scales.leap_landing=20.0`, 1.5M steps, on commit 8d7472d:

```bash
python src/train.py --init-from models/ppo_flat_terrain_20261204-201155_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.heading_command=true --set 'env.heading_target_range=[-0.52,0.52]' --set env.leap_command=true --set env.reward_scales.leap_flight=2.0 --set env.reward_scales.leap_height=10.0 --set env.reward_scales.leap_landing=20.0
```

7.7 min, 1,507,328 steps. The network was widened from 50 to 51 inputs (leap input with zero weights).

**Training:** approx_kl was high in the first updates (0.167 at 49k, each update stopped early by target_kl), and ep_len_mean dipped to 972 at 33k. Both settled by 131k (ep_len_mean 1000, approx_kl 0.038). Final ep_rew_mean 2481.7, ep_len_mean 1000.

**Leap** (`scripts/leap_stats.py`, 20 episodes, leap command at 5 s, success = flight of at least 0.2 s and no fall; 100k on 10 episodes):

| | 100k | 500k | 1M | final |
|---|---|---|---|---|
| Success | 0 % | 0 % | 0 % | 0 % |
| Flight, mean (max) | 0.012 s (0.02) | 0.015 s (0.02) | 0.002 s (0.02) | 0.015 s (0.02) |
| Peak rise | 0.005 m | 0.008 m | 0.005 m | 0.005 m |
| Falls | 0 | 0 | 0 | 0 |
| Speed before → after | 1.283 → 1.283 | 1.384 → 1.381 | 1.404 → 1.405 | 1.395 → 1.397 |

Only the final file is kept in the repo (`..._final_leap_n20.json`); the 100k, 500k and 1M numbers come from runs whose files I moved out of the repo.

**Running** (final, no leap command; evaluate.py, heading_stats.py, gait_stats.py, 20 episodes, seed 0):

| | Run R final | Run S final |
|---|---|---|
| Forward speed | +1.359 m/s | +1.378 m/s |
| Falls | 0 | 0 |
| Mean / biggest turn | 1.7° / 1.9° | 1.8° / 4.5° |
| Mean \|sideways drift\| | 0.42 m | 1.24 m |
| Correlation command – heading change | 0.051 | 0.948 |
| Wobble per gait cycle | 0.73° | 0.72° |
| trot_timing / diagonal agree | 0.980 / 82.7 % | 0.976 / 81.4 % |
| Trunk height / roll | 0.287 m / +3.25° | 0.287 m / +3.11° |

**Result: Run S did not learn to leap.** It runs like Run R (slightly more sideways drift, 18 of 20 episodes end left of the line) and ignores the leap command.

**Why (checked on the 1M checkpoint):**
- The policy barely uses the leap input: the first-layer weights on it have a size of 0.051, against a median of 1.52 for the other inputs. Turning the signal from 0 to 1 changes the action by 0.002 on average.
- The leap input's normalization stayed almost where the widening put it: mean 0.0012, variance 0.906 (I expected about 0.0125 and 0.012). VecNormalize keeps one step count for all inputs, and Run R's count is in the millions, so the new input's statistics move very slowly. A leap signal of 1 reaches the network as about 1.05 instead of about 9, so it is a weak input. The same probably held for the heading input in Runs P and Q.
- The leap rewards almost never pay: the trunk runs at 0.287 m, below leap_height_ref 0.30 m, and the landing bonus needs 0.1 s of flight, which a trot never reaches. In one leap window leap_flight paid 4.0 (from the normal one-step trot gaps) out of a total of 32.4, and leap_height 0. The action spread stayed small (std 0.225), so the robot never stumbled into a jump.
- Run S stays in the repo as a negative result. Its model is not committed.

- Videos (added later, same as for the running runs: 0.25×, final checkpoint, deterministic, up to 10 s of each of the first 3 episodes, in `media/videos/ppo_flat_terrain_20261204-205926/`, git-ignored): `..._final_n20.mp4` (no leap command; made with `--tag n20`, its numbers came out identical) and `..._final_n20_leap5.mp4` (leap command at 5 s, `--leap-time 5 --tag n20_leap5`; return 2579.03, +1.378 m/s, 0 falls). In the leap video the robot keeps trotting through the leap window.

### My video observations

## Code change: measured normalization statistics for widened inputs (widen_stats_steps)

No training. Off by default (0), so every older run still reproduces exactly.

**What changed**
- `src/train.py`:
  - `measure_new_inputs()`: runs the parent policy (deterministic, on the parent's own inputs) in the new env for `widen_stats_steps` steps, with episode i seeded 10000 + seed + i, and returns the mean and variance of the new inputs (variance at least 1e-4).
  - `widen_parent()` takes these as the new inputs' normalization statistics; without them it uses mean 0 / variance 1, as before.
  - The measured values are saved in `config.yaml` under `init_from.widened_stats` and printed at the start of training.
- `configs/train_config.yaml`: `algorithm.widen_stats_steps: 0`, planned value [20_000].

**Why**
- Run S ignored the leap input. VecNormalize keeps one step count for all inputs, and a fine-tuned parent's count is in the millions, so statistics set at widening barely move during training. With mean 0 / variance 1, a leap signal of 1 reached the network as about 1.05; measured statistics make it about 6.

**Checks (no training)**
- With `widen_stats_steps: 0`, Run R widened with the leap input gets mean 0.0 / variance 1.0 and zero leap weights, as before, and the record has no `widened_stats`.
- With 20000 steps (about 15 s), the first 50 inputs' statistics are unchanged. The leap input measures mean 0.0088 / variance 0.0087 with leap_probability 0.5 (a signal of 1 becomes 10.6, cut to the ±10 limit), and mean 0.0250 / variance 0.0244 with leap_probability 1.0 (a signal of 1 becomes 6.2).
- Smoke test (`--smoke --init-from` Run R final, Run S's settings plus leap_probability 1.0, leap_height_ref 0.27, widen_stats_steps 20000; 8192 steps, n_steps 512): ran to the end (ep_len_mean 1000), printed the measured statistics, and the config records `widened_stats` (mean 0.025, variance 0.024375), `leap_probability: 1.0`, `leap_height_ref: 0.27` and `widen_stats_steps: 20000`. The first update again hit target_kl (approx_kl 0.181).
- After 2 updates the leap input's weights are as small as in Run S's smoke run (size 0.0075 against 0.0073): Adam moves each weight by about the same amount whatever the input size. The difference is that each unit of weight now moves the action about 6 times more.
- It wrote `models/smoke_ppo_flat_terrain_20261204-211212_*`, `results/smoke_ppo_flat_terrain_20261204-211212/` and `runs/smoke_ppo_flat_terrain_20261204-211212/`, all git-ignored. Nothing was deleted.

**Planned Run T** (from Run R final, not Run S, because Run S learned nothing about leaping and drifts more): Run S's command plus `--set env.leap_probability=1.0 --set env.leap_height_ref=0.27 --set algorithm.widen_stats_steps=20000`, 1.5M steps. leap_height_ref 0.27 sits below Run R's running height (0.287 m), so every bit of rise in the leap window pays, and with a leap in every episode the robot gets twice the practice.

## Run T: Run R widened with measured statistics, a leap in every episode and a lower height line, `ppo_flat_terrain_20261204-213220`

Run S's command plus `--set env.leap_probability=1.0 --set env.leap_height_ref=0.27 --set algorithm.widen_stats_steps=20000`, from Run R final, 1.5M steps, on commit b6db8c1:

```bash
python src/train.py --init-from models/ppo_flat_terrain_20261204-201155_final.zip --timesteps 1500000 --save-every 100000 --set algorithm.batch_size=2048 --set algorithm.n_epochs=5 --set algorithm.target_kl=0.02 --set env.tracking_sigma=0.25 --set env.reward_scales.tracking_ang_vel=0.5 --set env.action_scale=0.25 --set 'env.command_ranges.lin_vel_x=[1.0,2.0]' --set env.gait_clock=true --set env.gait_period=0.35 --set env.reward_scales.trot_timing=1.5 --set env.reward_scales.foot_clearance=0.05 --set env.heading_command=true --set 'env.heading_target_range=[-0.52,0.52]' --set env.leap_command=true --set env.reward_scales.leap_flight=2.0 --set env.reward_scales.leap_height=10.0 --set env.reward_scales.leap_landing=20.0 --set env.leap_probability=1.0 --set env.leap_height_ref=0.27 --set algorithm.widen_stats_steps=20000
```

9.8 min (the Run S videos were being recorded at the same time), 1,507,328 steps. Leap input statistics measured over 20000 steps: mean 0.025, variance 0.024375.

**Training:** ep_len_mean stayed at 1000 except one dip to 982 near 1.1M. ep_rew_mean went from 2450 down to about 2270 by 200k and ended at 2360 (Run S: 2480). approx_kl stayed between 0.015 and 0.032.

**Leap** (`scripts/leap_stats.py`, 20 episodes, leap command at 5 s):

| | 500k | 1M | final |
|---|---|---|---|
| Success | 0 % | 0 % | 0 % |
| Flight, mean (max) | 0.013 s (0.02) | 0.011 s (0.02) | 0.009 s (0.02) |
| Peak rise | 0.009 m | 0.010 m | 0.010 m |
| Falls | 0 | 0 | 0 |
| Speed before → after | 1.400 → 1.400 | 1.400 → 1.402 | 1.388 → 1.385 |

**Running** (final, no leap command, 20 episodes, seed 0):

| | Run R final | Run S final | Run T final |
|---|---|---|---|
| Return | 2726.46 | 2693.67 | 2623.38 |
| Forward speed | +1.359 m/s | +1.378 m/s | +1.369 m/s |
| Falls | 0 | 0 | 0 |
| Mean / biggest turn | 1.7° / 1.9° | 1.8° / 4.5° | 1.5° / 4.6° |
| Mean \|sideways drift\| | 0.42 m | 1.24 m | 0.72 m |
| Mean \|yaw rate\| | 0.098 rad/s | 0.100 rad/s | 0.146 rad/s |
| Wobble per gait cycle | 0.73° | 0.72° | 1.05° |
| trot_timing / diagonal agree | 0.980 / 82.7 % | 0.976 / 81.4 % | 0.965 / 74.9 % |
| Trunk height / roll | 0.287 m / +3.25° | 0.287 m / +3.11° | 0.285 m / +2.27° |

**Result: Run T did not learn to leap either.** Its running got a little worse than Run R's (more wobble, diagonal agree 74.9 %).

**Why (checked on the final checkpoint, 10 episodes with a leap at 5 s):**
- The policy now reacts to the leap signal, but only a little: switching the signal changes the action by 0.022 on average (Run S: 0.002). The leap input's statistics stayed at the measured values (mean 0.025, variance 0.0244).
- In the window it gets leap_height +0.18 per step (small bounces above 0.27 m, peak trunk height 0.295 m) and leap_flight +0.04. Stochastic actions do the same: longest flight 0.02 s.
- **The real problem is exploration.** The action spread is std 0.225, times action_scale 0.25, so about 0.06 rad of random variation per joint. A leap needs all four legs to crouch and then push together for about 0.3 s. Random variation of this size never produces that, so the flight and landing rewards never pay, and the height reward only teaches small bounces.

**The scripted leap works from almost any running moment** (read-only test): Run R running on seeds 0–9, the script taking over at 8 different times (3.0–4.8 s, so different trot phases). The script crouches (thigh +1, calf −1) for 0.16 s, pushes (thigh −1, calf +1) for 0.16 s, then holds the standing pose for 1 s, and then Run R takes over again for 2 s. Over 80 starts: flight of at least 0.2 s in 99 %, mean 0.31 s (0.16–0.36 s), mean rise 0.180 m. 10 of 80 fell during the scripted part, and 1 more in the 2 s after Run R took over. So 69 of 80 (86 %) leaped and stayed up.

- Run T stays in the repo as a negative result. Its model is not committed.
- Videos: `media/videos/ppo_flat_terrain_20261204-213220/` (git-ignored), `..._final_n20.mp4` (no leap command) and `..._final_n20_leap5.mp4` (leap command at 5 s, `--leap-time 5 --tag n20_leap5`; return 2513.78, +1.368 m/s, 0 falls). The `_n20.json` file was written again by the video call with identical numbers.

### My video observations

## Timed scripted leap: Run R plus a fixed crouch-and-push at a set time (`scripts/scripted_leap.py`)

No training, no change to the env or to train.py. Runs S and T could not learn the leap (see above), so the leap is now a fixed, hand-made pattern on top of Run R, started by a timer instead of a command input.

**How it works** (`scripts/scripted_leap.py`, new, read-only):
- Run R final runs as in `evaluate.py` (own config, VecNormalize, deterministic, episode i seeded seed + i).
- From `--leap-time` (default 5.0 s) the script waits for a good point in the trot cycle: the gait-clock phase within 0.06 of 0.143 or 0.6. With the defaults that is a wait of 0–0.2 s; at 5.0 s it starts at 5.1 s (phase 0.571).
- Then a fixed pattern replaces the policy, the same for all four legs (hips 0; actions are offsets from the standing pose, times action_scale 0.25):
  1. crouch: thigh +1, calf −1 for 8 control steps (0.16 s);
  2. push: thigh −0.5, calf +1 for 8 steps (0.16 s);
  3. land and hold: thigh 0, calf −0.5 (knees a little bent) for 50 steps (1.0 s);
  then Run R takes over again.
- It measures per episode the flight (longest stretch with no part of the robot touching the floor), leap length, peak rise, lowest uprightness, falls, and speed and trot score before and after (the "after" second starts 1 s after Run R takes over). Success = flight of at least 0.2 s and no fall in the whole episode.
- Output: `results/<run_id>/eval/<run_id>_<steps>_scripted_leap[_tag].json`; `--record` saves a 0.25× video of the first 3 episodes in `media/videos/<run_id>/`. All pattern values are options (`--crouch`, `--push`, `--hold`, `--*-steps`, `--phase-centers`, `--phase-width`; `--phase-width 0` starts exactly at `--leap-time`).

**How I chose the pattern** (all read-only, from Run R running; no files kept in the repo):
1. The feasibility pattern (crouch thigh +1 / calf −1, push thigh −1 / calf +1, hold the standing pose), started exactly at 5.0 s, seeds 0–19: **80 % success**. All 4 falls were at fast commands (1.66–1.91 m/s): the robot landed with too much forward speed and tipped over during the scripted part (uprightness down to about 0.45). None fell after Run R took over.
2. A search over 180 push and landing poses (push thigh −1 / −0.75 / −0.5, calf 0.5 / 1, 6 or 8 steps; landing thigh −0.5 to +0.5, calf −0.5 / 0 / +0.5), same 20 starts: best 18 of 20 (push thigh −0.75, calf 1, landing calf −0.5).
3. On new seeds (20–39) the result depended on the leap time: 4.0 s and 7.5 s gave the same 35–40 %, 6.0 s gave 100 %. 4.0 s and 7.5 s are exactly 10 trot cycles apart, so **success depends on the point in the trot cycle where the leap starts**.
4. A search over all 18 start steps of one trot cycle (0.35 s) after 5 s, seeds 0–39, three patterns. With push thigh −0.5 / calf 1 and landing calf −0.5: **40 of 40** for phases 0.086–0.200 and 0.514–0.686, down to 12–16 of 40 at phases 0.857–0.971. The two good windows are half a cycle apart, one for each diagonal leg pair. The stronger pushes had narrower good windows.
5. Check on episodes and times the searches never used (seeds 40–59, earliest leap times 4.0, 5.0, 6.0 and 7.5 s): **100 % success, 0 falls** at all four times (flight 0.26–0.36 s, rise 0.14–0.16 m).

**Result** (`python scripts/scripted_leap.py --tag n20 --record`: Run R final, seeds 0–19, earliest 5.0 s, so the leap starts at 5.1 s):

| | Value |
|---|---|
| Success (flight ≥ 0.2 s, no fall) | **100 %** (20 of 20) |
| Falls | 0 |
| Flight | mean 0.283 s (0.26–0.30 s) |
| Peak trunk rise | mean 0.144 m |
| Lowest uprightness during the leap | 0.951–0.978 |
| Leap length (forward, in the air) | mean 0.022 m (−0.02 to +0.11 m) |
| Speed before → after | 1.377 → 1.364 m/s |
| Trot score before → after | 0.978 → 0.978 |

- The leap is mostly **upward**: the crouch slows the trunk first, so it moves only a few centimetres forward while in the air (most at the fastest commands, +0.10 and +0.11 m at 1.86 and 1.91 m/s). Pushing harder backwards (push thigh −1) gave about 0.16 m but more falls.
- The landing is stable: no part of the robot except the feet touches the floor, the trunk stays upright, and Run R gets back to its normal speed and trot within 2 s.
- This is a hand-made controller, not a learned skill: PPO learned the running (Run R), the timer and the leap pattern are fixed.
- Files: `results/ppo_flat_terrain_20261204-201155/eval/ppo_flat_terrain_20261204-201155_final_scripted_leap_n20.json`; video `media/videos/ppo_flat_terrain_20261204-201155/ppo_flat_terrain_20261204-201155_final_scripted_leap_n20.mp4` (git-ignored).

### My video observations

## Final folders: `running/` and `leap/`

No training and no code change, except that `scripts/scripted_leap.py` moved to `leap/scripted_leap.py`. Its default checkpoint is now the copy in `running/model/`, and its usage line says `python leap/scripted_leap.py`. The sections above still name the old path.

- `running/`: README.md, Run R's final model and normalization statistics (`model/`), `config.yaml`, `reward_curve.png`, the final evaluation, gait and heading files (`eval/`), the 0.25× video and a real-speed GIF (`videos/`). All are copies; the originals stay in `models/`, `results/ppo_flat_terrain_20261204-201155/` and `media/videos/`.
- `leap/`: README.md, `scripted_leap.py`, the final scripted-leap result (`eval/`), the 0.25× video and two half-speed GIFs (`videos/`).
- The shared code stays in `src/` (course template layout).
- Videos: 10.5 MB (running) and 10.1 MB (leap), under the course's 20 MB limit. These two are committed on purpose; the per-run video folders in `media/videos/` stay git-ignored.
- Check: `python src/evaluate.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 3` gives exactly the returns and speeds of `ppo_flat_terrain_20261204-201155_final_n20.json` (2607.73, 2739.08, 2717.66). `python leap/scripted_leap.py --episodes 3` gives exactly the flights and rises of the saved leap result. Their check files were deleted.
