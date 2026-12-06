# Setup (Ubuntu 22.04 on WSL2, CPU only)

Tested on Ubuntu 22.04.5 under WSL2, 12 cores, 19 GiB RAM, no GPU.

## 1. System packages (needs sudo, once)

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl wget unzip \
  python3-venv python3-pip python3-dev ffmpeg \
  libgl1 libegl1 libosmesa6 libglfw3 libglew-dev patchelf
```

The GitHub CLI (`gh`) is optional; install it from GitHub's apt repo (https://cli.github.com).

## 2. Python 3.12 (no sudo)

The pinned libraries need Python 3.12 (numpy 2.5.4 requires >= 3.12), and Ubuntu 22.04 ships 3.10.
`uv` (a Python installer) downloads 3.12 into your home folder:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
python --version        # Python 3.12.x
```

## 3. Libraries

Install the CPU build of PyTorch first. Otherwise pip downloads about 2 GB of CUDA libraries you cannot use.

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` has the top-level pins. `requirements-lock.txt` is the exact `pip freeze` of the working
environment (it lists `torch==2.15.0+cpu`).

## 4. Headless rendering

No screen on WSL, so render with EGL (falls back to OSMesa if EGL fails):

```bash
export MUJOCO_GL=egl
```

## 5. Check everything

Run from the repository root:

```bash
python scripts/check_env.py            # about 2 minutes
python scripts/check_env.py --quick    # versions, render, env steps only
```

It checks: library versions, a headless render to `check_env_out/frame.png`, the env API and 200 random
steps, an 8-environment training run of about 20k steps, and a 20-episode evaluation of Run R, which must
give +1.359 m/s, return 2726.46 and 0 falls. It deletes its temporary files.

## 6. Evaluate Run R by hand

```bash
export MUJOCO_GL=egl
python src/evaluate.py --checkpoint running/model/ppo_flat_terrain_20261204-201155_final.zip --episodes 20 --seed 0
python leap/scripted_leap.py --episodes 20 --leap-time 5.0
```

Note: `evaluate.py` writes a result JSON into `results/<run_id>/eval/`. Use `--tag <name>` so it does not
collide with the stored baseline files.

## 7. Training

```bash
python src/train.py --init-from running/model/ppo_flat_terrain_20261204-201155_final.zip \
    --timesteps 1000000 --set key=value
```

`--init-from` starts from a saved model; `--set key=value` overrides any config value. Eight parallel
environments take about 12 to 25 minutes per run on CPU (from `running/README.md`).
`src/train.py --help` lists all options.
