# How the leap was learned (imitation + RL)

**Short version:** a neural network (Run R's network plus one extra input, the *leap clock*) now produces the leap.
It was **imitated from the hand-written script, then fine-tuned with RL**. It is **not fully learned**: *when* the leap
starts (the trigger) and the leap clock come from outside the network. Every number below comes from a file in
`results/` (the run log with all settings is [results/RUNLOG.md](../results/RUNLOG.md)).

New terms: **behaviour cloning** = supervised learning that copies a teacher's actions. **RL fine-tune** = PPO that
starts from the copied network and is rewarded for leaping. **Leap clock** = one extra input, 0 while running and
(k+1)/66 during the 66 control steps (1.32 s) of the leap. **Chained** = Run R runs, the new network acts only in the
66 leap steps. **Combined** = the new network acts all the time. **Paired** = script and network are tested on the same
seeds and the same trigger step.

## The path

| Step | Run | What | Result |
|---|---|---|---|
| A | demos v1 | Run the script and record observation + action per step (`data/leap_demos/`, git-ignored): 600 episodes, 159,197 samples, noise 0 / 0.05 / 0.10 | script re-run reproduced the stored baseline |
| B | L1 | Behaviour cloning, 40 epochs | passed the baseline set, failed 6 of 20 held-out episodes (first crouch step too weak) |
| B | L2 | Same, 200 epochs (validation loss 0.00387 to 0.00064) | **all criteria met** on both sets, chained and combined; matches the script, does not beat it |
| C | L3 | RL, critic warm-up with the actor frozen | actor unchanged, criteria still met |
| C | L4 | RL, learning rate 3e-5, 1M steps | no falls; trunk rise +0.0025 m over the script (100 paired episodes) |
| C | L5 | RL, learning rate 1e-4, 2M steps | taller leap but worse running, shorter forward, 2 falls in 100 (chained); **not used** |
| D | D1 | run -> leap -> run, L4, 100 episodes, 10 s after the leap | **minimum goal met 100/100** in both modes |

Success of a leap: at least 0.2 s with no part of the robot touching the floor, and no fall.

## Final model: L4 (`leap_rl_L4_20261206-220815`)

100 paired episodes, seeds 2000-2099, random trigger in the valid gait windows (`results/<L4>/eval/chain_final.json`):

| | script | L4 chained | L4 combined |
|---|---|---|---|
| Leaps OK (>= 0.2 s airborne, no fall) | 100 | 100 | 100 |
| Falls | 0 | 0 | 0 |
| **Minimum goal: leap, land, stay standing 10 s** | **100** | **100** | **100** |
| Worst lowest-uprightness in the 10 s after | 0.914 | 0.981 | 0.978 |
| Mean speed error vs command, 10 s after (m/s) | 0.059 | 0.054 | 0.048 |
| Heading change, end of leap to 10 s after (deg) | 6.68 | 4.70 | 4.09 |

L4 against the script on 100 paired episodes (`results/<L4>/eval/E2_n100.json`, `E2_n100chained.json`): trunk rise
+0.0025 m combined and +0.0016 m chained (small, consistent), airborne time and forward distance unchanged within
the uncertainty. So: **L4 matches the script's leap and is slightly taller, it does not beat it in any way that matters.**

![trunk height](../media/images/leap_trunk_height_trace.png)
![models vs script](../media/images/leap_models_vs_script.png)
![chain](../media/images/leap_chain_10s.png)

## Why L5 was not used

L5 looked better at first (combined: +0.0111 m rise, +0.0104 m forward). Two checks showed why not
(`results/running_drift.json`, `results/<L5>/eval/E2_n100chained.json`):

- With no leap, L5 runs worse than Run R: 1.438 m/s (Run R 1.359), speed error 0.079 (0.019), heading change 14.05 deg
  (1.66). It also ran faster into the leap, which inflated the combined numbers.
- In the clean chained test L5 is +0.0114 m higher but -0.0054 m shorter forward, with 2 falls in 100 (L4: 0).

![running drift](../media/images/leap_running_drift.png)

## What is and is not learned

| Learned (in the network) | Given from outside |
|---|---|
| The crouch-push-land motion and the return to running, produced from the observations and the clock | **When** the leap starts (the trigger, in a valid trot-phase window) |
| Staying upright after landing | The leap clock (0 / (k+1)/66) |
| Running (Run R, unchanged weights as the starting point) | The success definition and the reward weights (5 / 20 / 20) |

## Limits

- One trained network per step (seed 0); no other seeds, no action noise, flat terrain only, simulation only.
- L4 does not beat the script by a useful margin; the gain over it is millimetres.
- The 10 s window comparison table has no confidence intervals; the L4 vs script paired numbers (E2) do.
- A variant where the network only gets a "leap now" flag (no clock) was not tried.

## Reproduce

```bash
source .venv/bin/activate && export MUJOCO_GL=egl
python scripts/train_leap_clone.py --name leap_clone_L2 --epochs 200
python scripts/eval_leap_policy.py --name leap_rl_L4_20261206-220815 --episodes 100 --sets E2 --label n100
python scripts/eval_leap_chain.py --name leap_rl_L4_20261206-220815 --episodes 100
python scripts/make_leap_media.py && python scripts/make_leap_plots.py
```
(The L3/L4 RL commands and settings are in `results/RUNLOG.md`; the demo data is rebuilt with `scripts/record_leap_demos.py`.)
