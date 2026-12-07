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
| variant | F1 | Flag-only imitation: the extra input is 1 on the first leap step only, 0 otherwise (no clock) | meets all criteria; about 1 mm lower than the clock version |
| variant | F2, F3 | RL on F1 (L3 / L4 recipe) | no gain: a bit lower, 1 to 3 falls in 100, mostly learned to run faster |
| P1 | T, seeds | Final test set (seeds 5000-5099) and imitation retrained with seeds 1, 2 (clock and flag) | L4 still +3 mm trunk rise; all six imitation networks 100/100, no falls |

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

## Final test, seeds and the flag-only variant (P1)

All tables are generated from result files into [RESULTS_FINAL.md](RESULTS_FINAL.md). Final test set T = seeds 5000-5099, never used for any
decision. L4 against the script on T (combined): trunk rise +0.0031 m (+0.0021 to +0.0041), airborne +0.0010 s and forward +0.0009 m (both
inside the uncertainty), 100/100 leaps, 0 falls. The flag-only network (F1, a one-step "leap now" pulse) also reproduces the script
(100/100, 0 falls, rise -0.0019 m) and is a little weaker than the clock version in all three training seeds. RL on it (F2, F3) did not help.

![final test](../media/images/final_test_models.png)
![clock vs flag](../media/images/clock_vs_flag_seeds.png)

## Limits

- Imitation was repeated over three training seeds (clock and flag); RL was run once per recipe. No action noise, flat terrain only, simulation only.
- L4 does not beat the script by a useful margin; the gain over it is millimetres.
- The 10 s window comparison table has no confidence intervals; the L4 vs script paired numbers (E2) do.
- Not tested: robustness to noise, pushes and friction; command and start-time sweeps; other RL settings; several RL seeds.
- On the final test L4 in chained mode had 1 fall in 100 episodes (script 0; combined 0). 100 episodes cannot rank the two modes.

## Reproduce

```bash
source .venv/bin/activate && export MUJOCO_GL=egl
python scripts/train_leap_clone.py --name leap_clone_L2 --epochs 200
python scripts/eval_leap_policy.py --name leap_rl_L4_20261206-220815 --episodes 100 --sets E2 --label n100
python scripts/eval_leap_chain.py --name leap_rl_L4_20261206-220815 --episodes 100
python scripts/make_leap_media.py && python scripts/make_leap_plots.py
```
(The L3/L4 RL commands and settings are in `results/RUNLOG.md`; the demo data is rebuilt with `scripts/record_leap_demos.py`.)
