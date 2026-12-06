# package marker


def env_class(env_cfg):
    """Environment class named by `env.name` in the config (default QuadrupedEnv)."""
    name = env_cfg.get("name", "QuadrupedEnv")
    if name == "QuadrupedEnv":
        from envs.quadruped_env import QuadrupedEnv
        return QuadrupedEnv
    if name == "JumpEnv":
        from envs.jump_env import JumpEnv
        return JumpEnv
    if name == "BackflipEnv":
        from envs.jump_env import BackflipEnv
        return BackflipEnv
    if name == "FlipEnv":
        from envs.jump_env import FlipEnv
        return FlipEnv
    raise ValueError(f"unknown env name {name!r}; available: QuadrupedEnv, JumpEnv, BackflipEnv, FlipEnv")
