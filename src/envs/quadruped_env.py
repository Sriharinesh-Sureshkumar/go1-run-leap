"""Unitree Go1 environment in MuJoCo, wrapped in the Gymnasium API.

The robot model is MuJoCo Menagerie's Go1 (assets/unitree_go1/). The policy
controls the 12 joints through the model's position actuators: each action is
an offset from the standing pose, and each actuator's built-in PD controller
drives its joint towards that target.

Wrapping the simulator in the standard Gymnasium API (reset / step) keeps the
rest of the code independent of MuJoCo.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_XML = {"go1": REPO_ROOT / "assets" / "unitree_go1" / "scene.xml"}

# Velocity command ranges (sampled once per episode): forward speed (m/s),
# sideways speed (m/s) and turning rate (rad/s).
DEFAULT_COMMAND_RANGES = {
    "lin_vel_x": (0.0, 1.0),
    "lin_vel_y": (0.0, 0.0),
    "ang_vel_yaw": (0.0, 0.0),
}

# Reward weights. Each step's reward is the sum of weight * term; the terms are
# computed in QuadrupedEnv._compute_reward. Terms and starting weights follow
# legged_gym (Rudin et al., 2021). Positive weights reward, negative ones penalise.
# The stepping (gait) terms at the end are off (weight 0) unless a config turns them on.
DEFAULT_REWARD_SCALES = {
    "tracking_lin_vel": 1.0,   # forward/sideways body velocity matches the command
    "tracking_ang_vel": 0.5,   # turning rate matches the command
    "lin_vel_z": -2.0,         # vertical bouncing of the body
    "ang_vel_xy": -0.05,       # body rolling and pitching
    "orientation": -1.0,       # body tilted away from level
    "torques": -0.0002,        # motor effort (sum of squared joint torques)
    "action_rate": -0.01,      # jerky changes between consecutive actions
    # Stepping (gait) terms, all off by default:
    "feet_air_time": 0.0,      # feet stay in the air for a sensible time before landing
    "diagonal_mismatch": 0.0,  # diagonal feet (FL+RR, FR+RL) not moving together
    "feet_support": 0.0,       # fewer than 2 feet on the ground
    "feet_slip": 0.0,          # feet sliding while on the ground
    "default_pose": 0.0,       # joints far from the standing pose
    # Body height and feet stuck on the ground, also off by default:
    "base_height": 0.0,        # trunk height away from base_height_target
    "feet_stance_time": 0.0,   # feet kept on the ground for longer than stance_limit
    # Trot rewards that follow the gait clock, also off by default:
    "trot_timing": 0.0,        # foot contacts match the clock's trot pattern (0 to 1)
    "foot_clearance": 0.0,     # swing feet lifted towards foot_clearance_target (0 to 4)
    # Keep the start heading, also off by default:
    "heading_hold": 0.0,       # world heading stays at the heading from reset (0 to 1)
    # Leap terms (only with leap_command), also off by default:
    "leap_flight": 0.0,        # 1 per step in the leap window with no part of the robot on the floor
    "leap_height": 0.0,        # trunk height above leap_height_ref (m) in the leap window
    "leap_landing": 0.0,       # 1 once, at the end of the recovery time, after a real leap, if still upright
}

# Terms switched off during a leap window and the recovery time after it: they punish
# the vertical motion and the broken foot pattern that a leap needs.
LEAP_GATED_TERMS = ("lin_vel_z", "feet_air_time", "diagonal_mismatch", "feet_support",
                    "feet_stance_time", "base_height", "trot_timing", "foot_clearance")

# Feet, in this order everywhere: the names of the foot geoms in go1.xml.
FOOT_NAMES = ("FL", "FR", "RL", "RR")
# Diagonal pairs (indices into FOOT_NAMES) that move together in a trot.
DIAGONAL_PAIRS = ((0, 3), (1, 2))  # (FL, RR) and (FR, RL)
# Trot pattern for trot_timing: feet in the air (swing) in the first half of the gait
# cycle; the other diagonal pair swings in the second half.
FIRST_HALF_SWING = np.array([False, True, True, False])  # FR and RL swing, FL and RR on the ground
FIRST_HALF_STANCE = ~FIRST_HALF_SWING
TROT_SWITCH_MARGIN = 0.05  # share of the cycle after each switch in which every foot counts as matching


def evaluation_config(env_cfg, leap_time=None):
    """Copy of an env config for evaluation: random practice offsets of the target heading are off,
    so the target heading is the start heading and the results stay comparable between runs.
    Random leaps are off too; with leap_time (s) every episode gets one leap command at that time."""
    env_cfg = dict(env_cfg)
    if "heading_target_range" in env_cfg:
        env_cfg["heading_target_range"] = [0.0, 0.0]
    if env_cfg.get("leap_command"):
        env_cfg["leap_probability"] = 0.0 if leap_time is None else 1.0
        if leap_time is not None:
            env_cfg["leap_time_range"] = [float(leap_time), float(leap_time)]
    elif leap_time is not None:
        raise ValueError("leap_time needs a run trained with leap_command: true")
    return env_cfg


def wrap_angle(angle):
    """Wrap an angle (rad) to [-pi, pi]."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class QuadrupedEnv(gym.Env):
    """Go1 on flat ground, following a commanded body velocity.

    Observation (48 numbers, all in the robot's body frame):
        base linear velocity (3), base angular velocity (3),
        gravity direction (3), velocity command (3),
        joint positions relative to the standing pose (12),
        joint velocities (12), previous action (12).
        With gait_clock: 2 more numbers, sin and cos of 2 pi * gait phase (50 in all).
        With heading_obs: 2 more numbers at the end, sin and cos of the heading error
        (world heading minus the heading at reset), so the policy can see how far it has turned.

    Action (12 numbers in [-1, 1]):
        joint position targets = standing pose + action_scale * action.

    heading_hold (off by default) uses the world heading stored at reset as its target.
    The heading error is only in the observation with heading_obs (off by default).

    Heading command (off by default, idea from legged_gym, Rudin et al., 2021; no code copied):
    every step the turning-rate command (command[2]) is set to
    -heading_command_gain * heading error, limited to +-heading_command_max rad/s,
    so tracking_ang_vel rewards turning back towards the target heading. With
    heading_target_range the target heading is the start heading plus a random offset
    (practice turns); evaluation scripts set that range to 0 (evaluation_config).

    Leap command (off by default): with leap_command, one more observation number at the end
    is 1 during a leap window of leap_duration seconds and 0 otherwise. In a share
    leap_probability of the episodes the window starts once, at a random time in
    leap_time_range. During the window and leap_recovery seconds after it, the terms in
    LEAP_GATED_TERMS are switched off, and the leap terms pay for flight, height and a safe
    landing. Evaluation uses no random leaps, or one leap at a fixed time (evaluation_config).

    Reward (per step): sum of reward_scales[name] * term, for the terms listed
    in DEFAULT_REWARD_SCALES. With only_positive_rewards, a negative total is
    clipped to 0, so ending the episode early by falling never pays off.

    An episode ends when the robot falls (body tilted too far or too low),
    or is cut off after max_episode_steps.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        robot="go1",
        max_episode_steps=1000,
        render_mode=None,
        sim_dt=0.004,
        control_dt=0.02,
        action_scale=0.5,
        reset_noise=0.1,
        command_ranges=None,
        reward_scales=None,
        tracking_sigma=0.25,
        only_positive_rewards=True,
        air_time_target=0.25,
        air_time_cap=0.5,
        air_time_min_command=0.1,
        base_height_target=0.27,
        stance_limit=0.5,
        stance_cap=1.0,
        gait_clock=False,
        gait_period=0.5,
        foot_clearance_target=0.08,
        heading_sigma=0.25,
        heading_obs=False,
        heading_command=False,
        heading_command_gain=0.5,
        heading_command_max=1.0,
        heading_target_range=(0.0, 0.0),
        leap_command=False,
        leap_probability=0.5,
        leap_time_range=(3.0, 15.0),
        leap_duration=0.5,
        leap_recovery=1.0,
        leap_height_ref=0.30,
        leap_min_flight=0.1,
        leap_clock=False,
        leap_pulse=False,
        leap_phase_windows=None,
        min_base_height=0.15,
        max_tilt_deg=60.0,
        render_width=640,
        render_height=480,
    ):
        super().__init__()
        if robot not in ROBOT_XML:
            raise ValueError(f"unknown robot {robot!r}; available: {list(ROBOT_XML)}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")

        self.robot = robot
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.action_scale = action_scale
        self.reset_noise = reset_noise
        self.min_base_height = min_base_height
        self.min_up_z = np.cos(np.deg2rad(max_tilt_deg))
        self.render_width = render_width
        self.render_height = render_height
        self.command_ranges = {**DEFAULT_COMMAND_RANGES, **(command_ranges or {})}

        unknown = set(reward_scales or {}) - set(DEFAULT_REWARD_SCALES)
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}; available: {list(DEFAULT_REWARD_SCALES)}")
        self.reward_scales = {**DEFAULT_REWARD_SCALES, **(reward_scales or {})}
        self.tracking_sigma = tracking_sigma
        self.only_positive_rewards = only_positive_rewards
        self.air_time_target = air_time_target            # air time (s) that scores 0
        self.air_time_cap = air_time_cap                  # longer air times pay no more
        self.air_time_min_command = air_time_min_command  # no air-time reward below this command (m/s)
        self.base_height_target = base_height_target      # trunk height (m) that scores 0; Go1 standing pose
        self.stance_limit = stance_limit                  # time (s) a foot may stay down before it costs
        self.stance_cap = stance_cap                      # longer stances cost no more per foot
        self.gait_clock = bool(gait_clock)                # add the gait phase (sin, cos) to the observation
        self.gait_period = gait_period                    # one full trot cycle (s)
        self.foot_clearance_target = foot_clearance_target  # swing foot height (m) that scores the full 1
        self.heading_sigma = heading_sigma                # heading_hold: smaller = stricter (rad squared)
        self.heading_obs = bool(heading_obs)              # add the heading error (sin, cos) to the observation
        self.heading_command = bool(heading_command)      # turning-rate command from the heading error
        self.heading_command_gain = heading_command_gain  # rad/s of turning command per rad of heading error
        self.heading_command_max = heading_command_max    # largest turning command (rad/s)
        self.heading_target_range = tuple(heading_target_range)  # random offset (rad) of the target heading at reset
        self.leap_command = bool(leap_command)            # add the leap signal to the observation and use leap windows
        self.leap_probability = leap_probability          # share of episodes with one leap window
        self.leap_time_range = tuple(leap_time_range)     # start time (s) of the leap window
        self.leap_duration = leap_duration                # length (s) of the leap window (signal = 1)
        self.leap_recovery = leap_recovery                # time (s) after the window with the gait terms still off
        self.leap_height_ref = leap_height_ref            # leap_height: trunk height (m) that scores 0
        self.leap_min_flight = leap_min_flight            # leap_landing: flight (s) needed in the window to count as a leap
        self.leap_clock = bool(leap_clock)                # the leap input is a clock (0 outside the window, then (k+1)/window steps) instead of 0/1
        self.leap_phase_windows = None if leap_phase_windows is None else [tuple(w) for w in leap_phase_windows]
        self.leap_pulse = bool(leap_pulse)                # flag-only: the leap input is 1.0 on the first leap step only, else 0
        if self.leap_pulse and (not self.leap_command or self.leap_clock):
            raise ValueError("leap_pulse needs leap_command: true and leap_clock: false")
        if self.leap_clock and not self.leap_command:
            raise ValueError("leap_clock needs leap_command: true (it replaces the 0/1 leap signal by a clock)")
        if self.leap_phase_windows is not None and not self.leap_command:
            raise ValueError("leap_phase_windows needs leap_command: true")

        # Load the robot. The physics runs at sim_dt; the policy acts every
        # control_dt, holding each action for frame_skip physics steps.
        self.model = mujoco.MjModel.from_xml_path(str(ROBOT_XML[robot]))
        self.model.opt.timestep = sim_dt
        self.data = mujoco.MjData(self.model)
        self.frame_skip = max(1, round(control_dt / sim_dt))
        self.dt = self.frame_skip * sim_dt
        self.metadata = {**self.metadata, "render_fps": round(1.0 / self.dt)}

        # Standing pose from the model's "home" keyframe.
        # qpos layout: base position (3), base quaternion (4), 12 joint angles.
        home = self.model.key("home")
        self.home_qpos = home.qpos.copy()
        self.default_joint_pos = home.qpos[7:].copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.trunk_id = self.model.body("trunk").id
        self.floor_id = self.model.geom("floor").id
        self.foot_geom_ids = np.array([self.model.geom(name).id for name in FOOT_NAMES])
        # Resting height of each foot (world z of the foot geom) in the standing pose.
        rest = mujoco.MjData(self.model)
        rest.qpos[:] = self.home_qpos
        mujoco.mj_kinematics(self.model, rest)
        self.foot_rest_z = rest.geom_xpos[self.foot_geom_ids, 2].copy()

        n_act = self.model.nu
        obs_dim = sum(size for _, size in self.observation_layout())
        assert obs_dim == 3 + 3 + 3 + 3 + 3 * n_act + 2 * self.gait_clock + 2 * self.heading_obs + self.leap_command
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)

        self.command = np.zeros(3)
        self.last_action = np.zeros(n_act)
        self.step_count = 0
        self.foot_contact = np.zeros(len(FOOT_NAMES), dtype=bool)  # foot on the ground now
        self.foot_air_time = np.zeros(len(FOOT_NAMES))             # seconds since the foot left the ground
        self.foot_stance_steps = np.zeros(len(FOOT_NAMES), dtype=int)  # policy steps the foot has been on the ground
        self.target_heading = 0.0  # heading_hold: world heading (rad) stored at reset; not in the observation
        self.leap_start_step = None  # policy step at which the leap window starts (None: no leap this episode)
        self.leap_flight_steps = 0   # steps in the current leap window with the whole robot off the floor
        self.airborne = False        # no part of the robot touches the floor (after the last step)
        self._renderer = None
        self._viewer = None

    def observation_layout(self):
        """The observation's parts in order, as (name, size). Optional parts are always at the end."""
        n_act = self.model.nu
        parts = [("base_lin_vel", 3), ("base_ang_vel", 3), ("gravity", 3), ("command", 3),
                 ("joint_pos", n_act), ("joint_vel", n_act), ("last_action", n_act)]
        if self.gait_clock:
            parts.append(("gait_clock", 2))
        if self.heading_obs:
            parts.append(("heading_error", 2))
        if self.leap_command:
            parts.append(("leap", 1))
        return parts

    @classmethod
    def from_config(cls, env_cfg, render_mode=None):
        """Build the env from the `env:` section of a YAML config."""
        kwargs = {k: v for k, v in env_cfg.items() if k not in ("name", "render")}
        if "command_ranges" in kwargs:
            kwargs["command_ranges"] = {k: tuple(v) for k, v in kwargs["command_ranges"].items()}
        return cls(**kwargs, render_mode=render_mode)

    # ------------------------------------------------------------------ state

    def _body_rotation(self):
        """3x3 rotation matrix of the trunk: body frame -> world frame."""
        return self.data.xmat[self.trunk_id].reshape(3, 3)

    def base_velocity(self):
        """Linear and angular velocity of the trunk, in the body frame."""
        lin_vel = self._body_rotation().T @ self.data.qvel[0:3]  # free joint: world frame
        ang_vel = self.data.qvel[3:6].copy()                      # free joint: body frame
        return lin_vel, ang_vel

    def base_heading(self):
        """World heading (yaw, rad, in [-pi, pi]) of the trunk, from its orientation quaternion."""
        w, x, y, z = self.data.qpos[3:7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def heading_error(self):
        """Current world heading minus the target heading from reset, wrapped to [-pi, pi] (+ = turned left)."""
        return wrap_angle(self.base_heading() - self.target_heading)

    def _update_heading_command(self):
        """With heading_command, set the turning-rate command from the current heading error."""
        if self.heading_command:
            self.command[2] = float(np.clip(-self.heading_command_gain * self.heading_error(),
                                            -self.heading_command_max, self.heading_command_max))

    def leap_phase(self):
        """Where this step is relative to the leap window: None (no leap), "before", "window", "recovery" or "after"."""
        if self.leap_start_step is None:
            return None
        k = self.step_count - self.leap_start_step
        window, recovery = round(self.leap_duration / self.dt), round(self.leap_recovery / self.dt)
        if k < 0:
            return "before"
        if k < window:
            return "window"
        if k < window + recovery:
            return "recovery"
        return "after"

    def _touching_floor(self):
        """True if any part of the robot touches the floor."""
        return any(self.floor_id in pair for pair in self.data.contact.geom[: self.data.ncon].tolist())

    def gait_phase(self):
        """Gait clock phase in [0, 1): 0 at reset, one full cycle every gait_period seconds."""
        # Rounded first, so float error cannot turn an exact cycle end (e.g. 1.0) into 0.9999999.
        return round(self.step_count * self.dt / self.gait_period, 9) % 1.0

    def foot_heights(self):
        """Height (m) of each foot geom above its resting height in the standing pose (FOOT_NAMES order)."""
        return self.data.geom_xpos[self.foot_geom_ids, 2] - self.foot_rest_z

    def _get_obs(self):
        rot = self._body_rotation()
        lin_vel, ang_vel = self.base_velocity()
        gravity = rot.T @ np.array([0.0, 0.0, -1.0])
        joint_pos = self.data.qpos[7:] - self.default_joint_pos
        joint_vel = self.data.qvel[6:]
        parts = [lin_vel, ang_vel, gravity, self.command, joint_pos, joint_vel, self.last_action]
        if self.gait_clock:
            angle = 2 * np.pi * self.gait_phase()
            parts.append([np.sin(angle), np.cos(angle)])
        if self.heading_obs:
            error = self.heading_error()
            parts.append([np.sin(error), np.cos(error)])
        if self.leap_command:
            if self.leap_clock:
                parts.append([self._leap_clock_value()])
            elif self.leap_pulse:
                parts.append([1.0 if self.leap_phase() == "window" and self.step_count == self.leap_start_step else 0.0])
            else:
                parts.append([1.0 if self.leap_phase() == "window" else 0.0])
        return np.concatenate(parts).astype(np.float32)

    def _leap_clock_value(self):
        """0 outside the leap window; inside it (k + 1) / window_steps, k = steps since the leap start (0-based).

        Same definition as the leap clock of the recorded demos (scripts/train_leap_clone.py, leap_clock()):
        with a 66-step window the value runs from 1/66 at the first leap step to 1 at the last.
        """
        if self.leap_phase() != "window":
            return 0.0
        window = round(self.leap_duration / self.dt)
        return (self.step_count - self.leap_start_step + 1) / window

    def _phase_at(self, step):
        """Gait phase at a control step, as gait_phase() computes it."""
        return round(step * self.dt / self.gait_period, 9) % 1.0

    def _pick_leap_start(self, first):
        """First leap step: `first`, or with leap_phase_windows a random step at or after it whose gait phase is
        inside one of the windows (searched over the next two gait cycles)."""
        if self.leap_phase_windows is None:
            return first
        span = 2 * round(self.gait_period / self.dt) + 2
        cands = [s for s in range(first, first + span)
                 if any(lo - 1e-9 <= self._phase_at(s) <= hi + 1e-9 for lo, hi in self.leap_phase_windows)]
        if not cands:
            raise ValueError("leap_phase_windows contain no control-step phase")
        return int(self.np_random.choice(cands))

    def _trot_timing_term(self, contacts, phase):
        """Share (0 to 1) of feet whose contact matches the trot pattern at this phase.

        Phase [0, 0.5): FR and RL in the air, FL and RR on the ground; [0.5, 1): swapped.
        In the first TROT_SWITCH_MARGIN of each half every foot counts as matching.
        """
        if (phase % 0.5) < TROT_SWITCH_MARGIN:
            return 1.0
        expected_contact = FIRST_HALF_STANCE if phase < 0.5 else FIRST_HALF_SWING
        return np.count_nonzero(np.asarray(contacts, dtype=bool) == expected_contact) / 4.0

    def _foot_clearance_term(self, contacts, heights):
        """Sum over feet in the air of min(height above resting height, target) / target (0 to 4)."""
        heights = np.asarray(heights, dtype=float)[~np.asarray(contacts, dtype=bool)]
        return float(np.minimum(np.maximum(heights, 0.0), self.foot_clearance_target).sum()) / self.foot_clearance_target

    def _read_foot_contacts(self):
        """True for each foot (FOOT_NAMES order) whose geom touches the floor geom."""
        touching_floor = set()  # geoms in contact with the floor right now
        for geom1, geom2 in self.data.contact.geom[: self.data.ncon].tolist():
            if geom1 == self.floor_id:
                touching_floor.add(geom2)
            elif geom2 == self.floor_id:
                touching_floor.add(geom1)
        return np.array([geom_id in touching_floor for geom_id in self.foot_geom_ids])

    def _foot_speeds_xy(self):
        """Horizontal (world x, y) speed of each foot geom, in m/s."""
        speeds = np.zeros(len(FOOT_NAMES))
        vel = np.zeros(6)  # [angular (3), linear (3)], world frame
        for i, geom_id in enumerate(self.foot_geom_ids):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom_id, vel, 0)
            speeds[i] = np.linalg.norm(vel[3:5])
        return speeds

    def _update_feet(self, contacts):
        """Update the per-foot contact state and timers; return the air-time and stance-time terms.

        Called once per policy step with the new contacts (4 booleans). The idea of
        rewarding air time at touchdown follows legged_gym (Rudin et al., 2021); no
        code was copied. For each foot that lands this step (in the air last step,
        on the ground now) the term adds min(air time, cap) - target, so short hops
        score below 0 and very long swings pay no more than the cap. The term is 0
        when the forward command is at or below air_time_min_command.

        Stance time: each foot's time continuously on the ground. Per foot the
        stance term is min(max(0, stance time - stance_limit), stance_cap), summed
        over the feet, so a foot that stays down too long costs more and more, up
        to the cap. It uses the same command gate as the air-time term.
        """
        contacts = np.asarray(contacts, dtype=bool)
        landed = contacts & ~self.foot_contact
        air_time_term = np.sum((np.minimum(self.foot_air_time, self.air_time_cap) - self.air_time_target) * landed)
        self.foot_air_time[landed] = 0.0
        self.foot_air_time[~contacts] += self.dt  # count time in the air
        self.foot_stance_steps[contacts] += 1   # count steps on the ground (whole steps, so 25 steps is exactly 0.5 s)
        self.foot_stance_steps[~contacts] = 0   # restart when the foot lifts
        stance_time = self.foot_stance_steps * self.dt
        stance_term = np.sum(np.minimum(np.maximum(0.0, stance_time - self.stance_limit), self.stance_cap))
        if self.command[0] <= self.air_time_min_command:
            air_time_term, stance_term = 0.0, 0.0
        self.foot_contact = contacts
        return float(air_time_term), float(stance_term)

    def _is_fallen(self):
        up_z = self._body_rotation()[2, 2]  # 1 when upright, 0 when on its side
        return bool(up_z < self.min_up_z or self.data.qpos[2] < self.min_base_height)

    def _sample_command(self):
        r = self.command_ranges
        return np.array([
            self.np_random.uniform(*r["lin_vel_x"]),
            self.np_random.uniform(*r["lin_vel_y"]),
            self.np_random.uniform(*r["ang_vel_yaw"]),
        ])

    # ------------------------------------------------------------- Gymnasium

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Start from the standing pose with small random joint offsets, so
        # every episode starts a little differently.
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[7:] += self.np_random.uniform(
            -self.reset_noise, self.reset_noise, size=self.model.nu
        )
        self.data.ctrl[:] = self.default_joint_pos
        mujoco.mj_forward(self.model, self.data)

        # A fixed command can be passed with reset(options={"command": [vx, vy, yaw]}).
        if options and "command" in options:
            self.command = np.asarray(options["command"], dtype=np.float64)
        else:
            self.command = self._sample_command()
        self.last_action = np.zeros(self.model.nu)
        self.step_count = 0
        self.foot_contact = self._read_foot_contacts()
        self.foot_air_time[:] = 0.0
        self.foot_stance_steps[:] = 0
        self.target_heading = self.base_heading()  # after the reset noise and mj_forward
        if self.heading_target_range != (0.0, 0.0):  # no random draw when off, so older runs reproduce exactly
            self.target_heading = wrap_angle(self.target_heading + self.np_random.uniform(*self.heading_target_range))
        self._update_heading_command()
        self.leap_start_step, self.leap_flight_steps, self.airborne = None, 0, False
        if self.leap_command and self.leap_probability > 0:  # no random draw when off, so older runs reproduce exactly
            if self.np_random.uniform() < self.leap_probability:
                self.leap_start_step = self._pick_leap_start(round(self.np_random.uniform(*self.leap_time_range) / self.dt))
        return self._get_obs(), self._get_info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = self.default_joint_pos + self.action_scale * action
        self.data.ctrl[:] = np.clip(target, self.ctrl_low, self.ctrl_high)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self._update_heading_command()  # before the reward and the observation, which both use the command
        if self.leap_command:
            self.airborne = not self._touching_floor()
            if self.leap_phase() == "window" and self.airborne:
                self.leap_flight_steps += 1
        air_time_term, stance_term = self._update_feet(self._read_foot_contacts())
        reward, reward_terms = self._compute_reward(action, self.last_action, air_time_term, stance_term)
        self.last_action = action
        obs = self._get_obs()
        terminated = self._is_fallen()
        truncated = self.step_count >= self.max_episode_steps

        if self.render_mode == "human":
            self.render()
        info = {**self._get_info(), "reward_terms": reward_terms,
                "foot_contacts": self.foot_contact.copy(),  # FOOT_NAMES order; not part of the observation
                "leap_phase": self.leap_phase(), "airborne": self.airborne}
        return obs, float(reward), terminated, truncated, info

    def _get_info(self):
        lin_vel, _ = self.base_velocity()
        return {"forward_vel": float(lin_vel[0]), "base_height": float(self.data.qpos[2])}

    def _compute_reward(self, action, prev_action, air_time_term=0.0, stance_term=0.0):
        """Return the step reward and its weighted terms (for logging).

        air_time_term and stance_term come from _update_feet, which must run first this step.
        """
        lin_vel, ang_vel = self.base_velocity()
        gravity = self._body_rotation().T @ np.array([0.0, 0.0, -1.0])

        # Velocity tracking: 1 for a perfect match, falling smoothly towards 0 as
        # the error grows. tracking_sigma sets how fast it falls.
        lin_vel_error = np.sum((self.command[:2] - lin_vel[:2]) ** 2)
        ang_vel_error = (self.command[2] - ang_vel[2]) ** 2
        gated = self.command[0] > self.air_time_min_command  # same command gate as the stepping terms
        trot_on = gated and self.reward_scales["trot_timing"] != 0       # skipped (0) when unused, for speed
        clearance_on = gated and self.reward_scales["foot_clearance"] != 0
        heading_on = self.reward_scales["heading_hold"] != 0  # skipped (0) when unused
        leap_phase = self.leap_phase() if self.leap_command else None
        in_window = leap_phase == "window"
        landing_step = (leap_phase is not None and self.step_count - self.leap_start_step
                        == round(self.leap_duration / self.dt) + round(self.leap_recovery / self.dt))

        terms = {
            "tracking_lin_vel": np.exp(-lin_vel_error / self.tracking_sigma),
            "tracking_ang_vel": np.exp(-ang_vel_error / self.tracking_sigma),
            "lin_vel_z": lin_vel[2] ** 2,
            "ang_vel_xy": np.sum(ang_vel[:2] ** 2),
            "orientation": np.sum(gravity[:2] ** 2),   # 0 when level
            "torques": np.sum(self.data.actuator_force ** 2),
            "action_rate": np.sum((action - prev_action) ** 2),
            # Stepping (gait) terms. foot_contact was updated by _update_feet this step.
            "feet_air_time": air_time_term,
            "diagonal_mismatch": sum(self.foot_contact[a] != self.foot_contact[b] for a, b in DIAGONAL_PAIRS),
            "feet_support": max(0, 2 - int(self.foot_contact.sum())),
            "feet_slip": np.sum(self._foot_speeds_xy() ** 2 * self.foot_contact),
            "default_pose": np.sum((self.data.qpos[7:] - self.default_joint_pos) ** 2),
            # Trunk height above the flat floor (qpos[2], the trunk's world z) away from the target.
            "base_height": abs(self.data.qpos[2] - self.base_height_target),
            "feet_stance_time": stance_term,
            # Trot terms: the gait phase is computed whether or not it is in the observation.
            "trot_timing": self._trot_timing_term(self.foot_contact, self.gait_phase()) if trot_on else 0.0,
            "foot_clearance": self._foot_clearance_term(self.foot_contact, self.foot_heights()) if clearance_on else 0.0,
            # Heading hold: 1 when the world heading equals the heading from reset, falling smoothly
            # towards 0 as the wrapped error grows. heading_sigma sets how fast it falls.
            "heading_hold": np.exp(-self.heading_error() ** 2 / self.heading_sigma) if heading_on else 0.0,
            # Leap terms: only in a leap window (flight, height) or once at the end of the recovery time (landing).
            "leap_flight": float(in_window and self.airborne),
            "leap_height": max(0.0, self.data.qpos[2] - self.leap_height_ref) if in_window else 0.0,
            "leap_landing": float(landing_step and self.leap_flight_steps * self.dt >= self.leap_min_flight - 1e-9
                                  and not self._is_fallen()),
        }
        if leap_phase in ("window", "recovery"):
            for name in LEAP_GATED_TERMS:
                terms[name] = 0.0
        weighted = {name: float(self.reward_scales[name] * value) for name, value in terms.items()}
        reward = sum(weighted.values())
        if self.only_positive_rewards:
            reward = max(reward, 0.0)
        return reward, weighted

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model, height=self.render_height, width=self.render_width
                )
            self._renderer.update_scene(self.data, camera="tracking")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer  # imported here: needs a screen
                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
