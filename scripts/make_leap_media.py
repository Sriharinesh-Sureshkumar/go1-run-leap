"""Step E: side-by-side clip, scripted leap vs learned leap (L4), same seed and same trigger step.

Usage (from the repository root, venv active, MUJOCO_GL=egl):
    python scripts/make_leap_media.py --name leap_rl_L4_20261206-220815

Records one episode twice (script: Run R + timed leap; learned: L4 network everywhere, clock = 0 outside the leap),
only the window from `--before` s before to `--after` s after the leap trigger, at physics sub-step resolution,
slowed to 0.25x. ffmpeg then labels the halves (blue frame = scripted, orange frame = learned, dark gap with 'vs') "scripted" and "learned (imitation + RL)" and puts them side by side.
Also saves the trunk-height / airborne traces of both runs (results/<name>/media_traces.json) for the plots.
Outputs: media/videos/leap_scripted_vs_learned_0.25x.mp4 and media/videos/leap_scripted_vs_learned.gif
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "leap"))

from evaluate import SubstepRecorder  # noqa: E402
from eval_leap_policy import LearnedCtrl, load_learner  # noqa: E402
from record_leap_demos import (CROUCH, CROUCH_STEPS, HOLD, HOLD_STEPS, PUSH, PUSH_STEPS,  # noqa: E402
                               load_run_r, random_trigger)
from scripted_leap import TimedLeap, leap_numbers  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


class WindowRecorder(SubstepRecorder):
    """SubstepRecorder that only records control steps first..last (the env itself is untouched)."""

    def __init__(self, env, path, slowmo, first, last):
        super().__init__(env, path, slowmo, 1e9)
        self.first, self.last, self.k = first, last, 0

    def before_step(self, action):
        inside = self.first <= self.k < self.last
        self.k += 1
        if inside:
            if not self.active:
                self.start_episode()  # first frame of the window, from the env's current state
            super().before_step(action)

    def start_episode(self):
        self.active, self.substeps = True, 0
        self._frame(self.env.data)


def record(env, ctrl, seed, first, last, path, slowmo):
    rec = {k: [] for k in ("stage", "airborne", "z", "xy", "heading", "fwd", "trot", "up")}
    recorder = WindowRecorder(env, str(path), slowmo, first, last)
    obs, _ = env.reset(seed=seed)
    step = 0
    try:
        while True:
            action = np.asarray(ctrl.action(obs, step), dtype=np.float64)
            rec["stage"].append(ctrl.stage(step))
            recorder.before_step(action)
            obs, _, terminated, truncated, info = env.step(action)
            recorder.after_step()
            rec["airborne"].append(not env._touching_floor())
            rec["z"].append(env.data.qpos[2]); rec["xy"].append(env.data.qpos[0:2].copy())
            rec["heading"].append(env.base_heading()); rec["fwd"].append(info["forward_vel"])
            rec["trot"].append(env._trot_timing_term(info["foot_contacts"], env.gait_phase()))
            rec["up"].append(env._body_rotation()[2, 2])
            step += 1
            if terminated or truncated or step >= last:
                break
    finally:
        recorder.close()
    rec = {k: np.array(v) for k, v in rec.items()}
    rec.update(command_vx=float(env.command[0]), fell=bool(terminated), steps=step)
    return rec, recorder


def label_and_stack(left, right, out_mp4, out_gif, gif_fps, gif_width, gif_start, gif_seconds):
    box = "drawtext=fontfile={f}:text='{t}':fontcolor=white:fontsize=30:box=1:boxcolor=black@0.55:boxborderw=8:x=14:y=12"
    frame = "drawbox=x=0:y=0:w=640:h=480:color={c}:t=5"
    # blue frame = scripted, orange frame = learned, dark gap (64 px) between them with "vs" in the middle
    flt = (f"[0:v]{box.format(f=FONT, t='scripted')},{frame.format(c='0x58a6ff')},pad=704:480:0:0:color=0x0d1117[a];"
           f"[1:v]{box.format(f=FONT, t='learned (imitation + RL)')},{frame.format(c='0xf0883e')}[b];"
           f"[a][b]hstack=inputs=2[v0];[v0]drawtext=fontfile={FONT}:text='vs':fontcolor=white:fontsize=28:x=672-text_w/2:y=(h-text_h)/2[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(left), "-i", str(right), "-filter_complex", flt, "-map", "[v]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(out_mp4)], check=True)
    pal = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
    # GIF: only the part around the leap (video seconds gif_start .. +gif_seconds), 25 fps, so it stays smooth and under 10 MB
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(gif_start), "-t", str(gif_seconds), "-i", str(out_mp4), "-vf",
                    f"{pal},split[s0][s1];[s0]palettegen=max_colors=56:stats_mode=diff[p];[s1][p]paletteuse=dither=none:diff_mode=rectangle",
                    str(out_gif)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="leap_rl_L4_20261206-220815")
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--before", type=float, default=1.5, help="seconds before the trigger")
    parser.add_argument("--after", type=float, default=4.5, help="seconds after the trigger")
    parser.add_argument("--slowmo", type=float, default=0.25)
    parser.add_argument("--gif-fps", type=int, default=25)
    parser.add_argument("--gif-start", type=float, default=5.0, help="GIF starts this many seconds into the (slow-motion) video")
    parser.add_argument("--gif-seconds", type=float, default=9.0)
    parser.add_argument("--gif-width", type=int, default=680)
    args = parser.parse_args()
    env, run_r = load_run_r()
    learner = load_learner(args.name)
    start = random_trigger(env, np.random.default_rng([2000, args.seed - 2000]), 4.0, 7.5)
    first, last = start - round(args.before / env.dt), start + round(args.after / env.dt)
    tmp = ROOT / "media" / "videos" / "_tmp_leap_media"
    tmp.mkdir(parents=True, exist_ok=True)
    out = {}
    for label, ctrl in (("scripted", TimedLeap(run_r, start, CROUCH_STEPS, PUSH_STEPS, HOLD_STEPS, CROUCH, PUSH, HOLD)),
                        ("learned", LearnedCtrl(learner, run_r, start, "combined"))):
        rec, recorder = record(env, ctrl, args.seed, first, last, tmp / f"{label}.mp4", args.slowmo)
        num = leap_numbers(rec, ctrl, env.dt)
        out[label] = {"numbers": num, "frames": recorder.frames, "fps": recorder.fps, "shadow_mismatches": recorder.mismatches,
                      "z": [round(float(v), 4) for v in rec["z"][first:last]], "airborne": [bool(v) for v in rec["airborne"][first:last]]}
        print(label, num, "| frames", recorder.frames, "fps", round(recorder.fps, 1), "mismatches", recorder.mismatches)
    env.close()
    with open(ROOT / "results" / args.name / "media_traces.json", "w") as f:
        json.dump({"name": args.name, "seed": args.seed, "trigger_step": start, "first_step": first, "last_step": last, "dt": 0.02,
                   "mode": "combined", **out}, f, indent=1)
    mp4 = ROOT / "media" / "videos" / "leap_scripted_vs_learned_0.25x.mp4"
    gif = ROOT / "media" / "videos" / "leap_scripted_vs_learned.gif"
    label_and_stack(tmp / "scripted.mp4", tmp / "learned.mp4", mp4, gif, args.gif_fps, args.gif_width, args.gif_start, args.gif_seconds)
    for p in (tmp / "scripted.mp4", tmp / "learned.mp4"):
        p.unlink()
    tmp.rmdir()
    print(f"{mp4.relative_to(ROOT)}: {mp4.stat().st_size / 1e6:.1f} MB | {gif.relative_to(ROOT)}: {gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
