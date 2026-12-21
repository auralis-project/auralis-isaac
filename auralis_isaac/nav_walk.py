"""Train a low-level G1 velocity tracker on flat ground in Isaac Lab."""

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--usd", type=Path, default=Path("runs/g1/robot.usd"))
    p.add_argument("--updates", type=int, default=800)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output directory")
    import warp as wp

    wp.config.enable_backward = False
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    name = "Isaac-Velocity-Flat-G1"
    cfg, agent = resolve_task_config(name, "rsl_rl_cfg_entry_point", overrides=[])
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = agent.seed = args.seed
    cfg.scene.robot.spawn.usd_path = str(args.usd.resolve(strict=True))
    with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
        env = RslRlVecEnvWrapper(gym.make(name, cfg=cfg))
        try:
            runner = OnPolicyRunner(env, agent.to_dict(), str(args.out), device=cfg.sim.device)
            runner.learn(args.updates, init_at_random_ep_len=True)
            runner.export_policy_to_jit(str(args.out))
        finally:
            env.close()


if __name__ == "__main__":
    main()
