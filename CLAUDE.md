# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`go1-run-leap`: a Unitree Go1 in MuJoCo, trained with PPO (Stable-Baselines3). The baseline is the running policy
**Run R** plus a **scripted (hand-written, not learned) leap**. The project goal is a **learned** leap:
A record the scripted leap, B imitation, C RL fine-tune, D run -> leap -> run (`docs/ROADMAP.md`).

The learned leap exists (final model L4, see `docs/LEAP_LEARNING.md`). Always word it honestly: "imitated from a script, then RL fine-tuned"; the trigger and the leap clock come from outside the network, so never call it fully learned. Do not invent numbers: take them
from files in this repo (`docs/BASELINE_RESULTS.md` lists the sources).

## How the code fits together

- `src/envs/quadruped_env.py` (`QuadrupedEnv`): Gymnasium env. Physics 250 Hz (`sim_dt` 0.004), policy 50 Hz
  (`control_dt` 0.02, 5 physics steps per action). Run R: 50 observation values (gait clock, 0.35 s cycle),
  12 actions = standing pose + 0.25 rad x action, PD control. Reward terms and weights are in the YAML
  (`reward_scales`); an unknown term name raises an error.
- Envs are built from the `env:` section of a config with `QuadrupedEnv.from_config`. New env parameters go in both
  the constructor and the YAML.
- `src/train.py`: PPO, 8 `SubprocVecEnv`, `VecNormalize`. `--init-from <zip>` fine-tunes, `--set key=value` overrides config.
  Each run writes `results/<run_id>/` (config, progress.csv, reward_curve.png, eval/) and a row in `results/runs_index.csv`.
  `--smoke` makes throwaway runs (`smoke_*`, git-ignored).
- `src/evaluate.py`: loads a checkpoint **with its VecNormalize stats** and the run's own
  `results/<run_id>/config.yaml`. Without that config folder it silently falls back to the base config and gives
  wrong numbers, so never delete `results/ppo_flat_terrain_20261204-201155/`.
- Leap inputs of the env (default off): `leap_command` adds one observation value at the end; with `leap_clock` it is the leap clock (0 outside the 66-step leap, then (k+1)/66), with `leap_phase_windows` the leap starts in valid gait-phase windows. `src/train.py` options `algorithm.freeze_actor_steps` (critic warm-up) and `algorithm.fix_last_input_stats` (keep the clock's normalization at mean 0 / variance 1). RL settings: `configs/leap_rl_config.yaml`; checks: `scripts/check_leap_env.py`.
- Leap scripts (all in `scripts/`): `record_leap_demos.py` (A), `train_leap_clone.py` (B), `eval_leap_policy.py` (paired eval), `eval_leap_chain.py` (run-leap-run, 10 s), `check_running_drift.py`, `make_leap_media.py`, `make_leap_plots.py`, `make_final_tables.py` (final test set T = seeds 5000-5099, never use it for a decision). Env option `leap_pulse` (flag-only input) and `configs/leap_flag_rl_config.yaml`; `load_learner` reads the input mode from `config.json` or `config.yaml`. Run log: `results/RUNLOG.md`. Run them as `python scripts/x.py`, not `python -I` (they import each other).
- `leap/scripted_leap.py`: Run R plus a timed crouch-and-push, starting in trot-phase windows. It is the teacher for imitation.
- `assets/unitree_go1/` is MuJoCo Menagerie's Go1, copied unchanged (commit in `MENAGERIE_COMMIT`). Keep its LICENSE.
- `models/` and `running/model/` hold the same Run R files. A model always needs its `..._vecnormalize_final.pkl`.

## Commands (from the repo root, venv active)

```bash
source .venv/bin/activate
export MUJOCO_GL=egl                      # headless rendering (WSL)
python scripts/check_env.py               # full health check incl. Run R baseline (+1.359 m/s, 0 falls)
python scripts/check_env.py --quick
python src/evaluate.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20 --seed 0 --tag <name>
python leap/scripted_leap.py --episodes 20 --leap-time 5.0
```

There are no unit tests or linter; `scripts/check_env.py` is the check to run after changing the env or the code.

## Things that bite

- `evaluate.py` and the stats scripts write JSON into `results/<run_id>/eval/`. Use `--tag <name>` so stored baseline files are not overwritten.
- No GPU: install CPU PyTorch first (see `docs/SETUP.md`). Python 3.12 is required (numpy 2.5.4).
- A run takes 12 to 25 minutes on CPU with 8 environments.
- `src/envs/__init__.py` still lists `JumpEnv`, `BackflipEnv`, `FlipEnv` (lazy imports of `envs/jump_env.py`, which is not in this repo). They are never reached for Run R.
- Do not commit secrets or large files (GitHub rejects files over 100 MB). Videos in `media/videos/<run_id>/` are git-ignored; copy a showcase clip into `media/videos/`.

## Working rules

- The owner runs all git write commands (init, add, commit, push, ...). Suggest commit messages; do not add a Co-Authored-By line or tool attribution.
- Keep changes small and focused; explain new terms in one line.
