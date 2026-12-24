"""Fine-tune of the HAU G1 leg policy for the harvest (stand still / small steps under arm, waist, pull and load).

Registers G1-LegFT-v0 (training, 4096 envs) and G1-LegFT-Play-v0 (16 envs, no noise / pushes, full disturbances).
"""
import gymnasium as gym

gym.register(
    id="G1-LegFT-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:G1LegFTEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1LegFTPPORunnerCfg"})
gym.register(
    id="G1-LegFT-Play-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:G1LegFTEnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1LegFTPPORunnerCfg"})
