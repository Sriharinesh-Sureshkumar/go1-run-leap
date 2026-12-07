# Roadmap: from a scripted leap to a learned leap

**Status (2026-12-07): A to D are done** (final model L4). Afterwards: flag-only variant (F1-F3), final test set and training-seed check (P1). Results and limits: [LEAP_LEARNING.md](LEAP_LEARNING.md). The text below is the original plan.

**Goal:** a policy that runs, leaps, and keeps running (run -> leap -> run), where the leap is **learned**,
not scripted. The baseline leap (`leap/`) is hand-written. Earlier attempts to learn it with RL alone
(Runs S and T, see `docs/BASELINE_RESULTS.md`) failed. So the plan uses the scripted leap as a teacher.

| Step | What | Why | Done when |
|---|---|---|---|
| **A. Record** | Run `leap/scripted_leap.py` many times and save, per control step, the observation and the action (the 12 numbers the policy would output), plus the phase and leap-stage labels. | Gives a dataset of expert behaviour. | A dataset file exists with the leaps from many episodes and start phases, and a note on how it was made. |
| **B. Imitate** | Train a network to output those actions from the observations (behavior cloning: supervised learning, like copying a teacher). | Gets a policy that already leaps, without RL having to discover it. | The network, in the simulator, leaps on its own at the success definition below, over 20 episodes. |
| **C. Fine-tune with RL** | Start PPO from the imitation policy with `--init-from` and a reward for leaping and for staying upright. | Imitation alone drifts after a few steps; RL fixes that and can improve on the script. | Leap success rate at least as good as the imitation policy, no new falls. |
| **D. Run-leap-run** | One policy that runs, leaps on a command (or at a good point of the trot cycle), and goes back to running. | The end goal. | 20 full episodes with run, leap and run again, no falls. |

**Success of a leap** (same definition as the baseline): at least 0.2 s with no part of the robot touching the
floor, and no fall in the whole episode. Compare against the baseline: 20/20, 0.283 s in the air, 0.144 m trunk
rise (`docs/BASELINE_RESULTS.md`).

## Open questions (decide when we get there)

- Should the policy decide *when* to leap (it has to find the right trot phase), or get a leap command input?
  Runs S and T used a command input and did not learn it, so this is the main risk.
- Which observation values does the imitation network see? The Run R observation has 50 values; a leap
  signal would add one.
- How many recorded leaps are enough? Decide by looking at the imitation result, not in advance.

## Media

Done: `media/videos/leap_scripted_vs_learned_0.25x.mp4` (+ GIF), plots in `media/images/`, write-up in `LEAP_LEARNING.md`.
