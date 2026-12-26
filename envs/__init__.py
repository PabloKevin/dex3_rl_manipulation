# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""Register Isaac Lab tasks with gymnasium.

v1 = commercial fruiting-wall tree, side-on reach (palm normal along the
stem, finger direction free). The v0 IDs (AppleGrasp-v0 = reach, AppleGraspGrasp-v0,
AppleGraspHarvest-v0: hanging apple, palm-up reach) were retired with that
change; their last version is commit f023a00. Log folders still follow the
runner's experiment_name (apple_grasp_reach / _grasp / _harvest).
"""

import gymnasium as gym
from .apple_grasp_env_cfg import (
    AppleGraspEnvCfg,
    AppleGraspEnvCfg_PLAY,
    AppleGraspCameraEnvCfg,
)
from .apple_grasp_grasp_env_cfg import (
    AppleGraspGraspEnvCfg,
    AppleGraspGraspEnvCfg_PLAY,
)
from .apple_grasp_harvest_env_cfg import (
    AppleGraspHarvestEnvCfg,
    AppleGraspHarvestEnvCfg_PLAY,
)
from .apple_reach_tree_env_cfg import (
    AppleReachTreeEnvCfg,
    AppleReachTreeEnvCfg_PLAY,
)
from .apple_reach_tree_waist_env_cfg import (
    AppleReachTreeWaistEnvCfg,
    AppleReachTreeWaistEnvCfg_PLAY,
    AppleReachTreeWaistFaceEnvCfg,
    AppleReachTreeWaistFaceEnvCfg_PLAY,
)
from .apple_reach_spindle_env_cfg import (
    AppleReachSpindleEnvCfg,
    AppleReachSpindleEnvCfg_PLAY,
    AppleReachSpindleV2EnvCfg,
    AppleReachSpindleV2EnvCfg_PLAY,
    AppleReachSpindleV3EnvCfg,
    AppleReachSpindleV3EnvCfg_PLAY,
)
from .apple_grasp_tree_train_env_cfg import (
    AppleGraspTreeTrainEnvCfg,
    AppleGraspTreeTrainEnvCfg_PLAY,
)
from .apple_grasp_spindle_env_cfg import (
    AppleGraspSpindleEnvCfg,
    AppleGraspSpindleEnvCfg_PLAY,
    AppleGraspSpindleV2EnvCfg,
    AppleGraspSpindleV2EnvCfg_PLAY,
    AppleGraspSpindleV3EnvCfg,
    AppleGraspSpindleV3EnvCfg_PLAY,
)
from .apple_arm_goal_env_cfg import (
    AppleArmGoalEnvCfg,
    AppleArmGoalEnvCfg_PLAY,
)
from .apple_arm_goal_waist_env_cfg import (
    AppleArmGoalWaistEnvCfg,
    AppleArmGoalWaistEnvCfg_PLAY,
)
from .apple_reach_twostage_env_cfg import (
    AppleReachPregraspEnvCfg,
    AppleReachPregraspEnvCfg_PLAY,
    AppleReachFinalEnvCfg,
    AppleReachFinalEnvCfg_PLAY,
    AppleReachPregraspV2EnvCfg,
    AppleReachPregraspV2EnvCfg_PLAY,
    AppleReachFinalChainedEnvCfg,
    AppleReachFinalChainedEnvCfg_PLAY,
    AppleReachPregraspV3EnvCfg,
    AppleReachPregraspV3EnvCfg_PLAY,
    AppleReachFinalChainedV2EnvCfg,
    AppleReachFinalChainedV2EnvCfg_PLAY,
)
from .agents.rsl_rl_ppo_cfg import (
    AppleGraspPPORunnerCfg,
    AppleGraspGraspPPORunnerCfg,
    AppleGraspHarvestPPORunnerCfg,
    AppleReachTreePPORunnerCfg,
    AppleReachTreeWaistPPORunnerCfg,
    AppleReachTreeWaistFacePPORunnerCfg,
    AppleReachSpindlePPORunnerCfg,
    AppleReachSpindleV2PPORunnerCfg,
    AppleReachSpindleV3PPORunnerCfg,
    AppleGraspTreePPORunnerCfg,
    AppleGraspSpindlePPORunnerCfg,
    AppleGraspSpindleV2PPORunnerCfg,
    AppleGraspSpindleV3PPORunnerCfg,
    AppleArmGoalPPORunnerCfg,
    AppleArmGoalWaistPPORunnerCfg,
    AppleReachPregraspPPORunnerCfg,
    AppleReachPregraspV2PPORunnerCfg,
    AppleReachPregraspV3PPORunnerCfg,
    AppleReachFinalChainedV2PPORunnerCfg,
    AppleReachFinalChainedPPORunnerCfg,
    AppleReachFinalPPORunnerCfg,
)

gym.register(
    id="AppleReach-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReach-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReach-Camera-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": AppleGraspCameraEnvCfg},
    disable_env_checker=True,
)

gym.register(
    id="AppleGrasp-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspGraspEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspGraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGrasp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspGraspEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspGraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleHarvest-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspHarvestEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspHarvestPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleHarvest-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspHarvestEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspHarvestPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Reach on the multi-apple tree (neighbours on stems, clearance-ring input).
gym.register(
    id="AppleReachTree-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachTreePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachTree-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachTreePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Tree reach that also turns the torso (waist yaw): further, more central fruit.
gym.register(
    id="AppleReachTreeWaist-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeWaistEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachTreeWaistPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachTreeWaist-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeWaistEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachTreeWaistPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Same, preferring the torso (head camera) facing the apple where the reach still works.
gym.register(
    id="AppleReachTreeWaistFace-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeWaistFaceEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachTreeWaistFacePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachTreeWaistFace-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachTreeWaistFaceEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachTreeWaistFacePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Facing waist reach on the tall-spindle tree (thin leaning trunk, short branches).
gym.register(
    id="AppleReachSpindle-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachSpindlePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachSpindle-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachSpindlePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Spindle reach v2: keeps off the neighbours (clearance, fingers sideways in clusters, height first).
gym.register(
    id="AppleReachSpindle-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleV2EnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachSpindleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachSpindle-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleV2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachSpindleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

# Spindle reach v3: v2 + motor load (energy) penalty.
gym.register(
    id="AppleReachSpindle-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleV3EnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachSpindleV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachSpindle-Play-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSpindleV3EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachSpindleV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp on the multi-apple tree (neighbours, fruit on its stem, hold-under-load).
gym.register(
    id="AppleGraspTree-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspTreeTrainEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspTreePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspTree-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspTreeTrainEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspTreePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp after the waist reach (v3), on the spindle tree.
gym.register(
    id="AppleGraspSpindle-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspSpindlePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspSpindle-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspSpindlePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp v2: stem-like twist load (breaks at the stem's torque), harvest grip command.
gym.register(
    id="AppleGraspSpindle-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleV2EnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspSpindleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspSpindle-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleV2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspSpindleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

# Goal-reaching arm policy for the harvest path (safe zone -> basket -> home).
gym.register(
    id="AppleArmGoal-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleArmGoalEnvCfg,
        "rsl_rl_cfg_entry_point": AppleArmGoalPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleArmGoal-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleArmGoalEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleArmGoalPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Harvest-path goal policy with the waist yaw (after the waist reach).
gym.register(
    id="AppleArmGoalWaist-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleArmGoalWaistEnvCfg,
        "rsl_rl_cfg_entry_point": AppleArmGoalWaistPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleArmGoalWaist-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleArmGoalWaistEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleArmGoalWaistPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp v3: + the bench's pull after an unbroken twist.
gym.register(
    id="AppleGraspSpindle-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleV3EnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspSpindleV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspSpindle-Play-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSpindleV3EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspSpindleV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

# Two-stage reach (apple_reach_twostage_env_cfg.py): part 1 to the pregrasp point, fingers open;
# part 2 from there to the palm touch, cupped hand. Magnet-like stems on every fruit.

gym.register(
    id="AppleReachPregrasp-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachPregraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachPregrasp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachPregraspPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinal-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachFinalPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinal-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachFinalPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Two-stage reach v2: smoother / settling part 1, and part 2 trained behind the frozen part 1

gym.register(
    id="AppleReachPregrasp-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspV2EnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachPregraspV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachPregrasp-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspV2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachPregraspV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinalChained-v1",
    entry_point="envs.chained_reach_env:ChainedReachEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalChainedEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachFinalChainedPPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinalChained-Play-v1",
    entry_point="envs.chained_reach_env:ChainedReachEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalChainedEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachFinalChainedPPORunnerCfg,
    },
    disable_env_checker=True,
)

# Two-stage reach v3 / chained v2: rise near the body first; tiered touch (palm > palm + base phalanx > base phalanx)

gym.register(
    id="AppleReachPregrasp-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspV3EnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachPregraspV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachPregrasp-Play-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachPregraspV3EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachPregraspV3PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinalChained-v2",
    entry_point="envs.chained_reach_env:ChainedReachEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalChainedV2EnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachFinalChainedV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachFinalChained-Play-v2",
    entry_point="envs.chained_reach_env:ChainedReachEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachFinalChainedV2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachFinalChainedV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

# One reach policy, no touch input (apple_reach_single_env_cfg.py): palm along waist axis -> apple,
# fingers vertical by fruit height, hand open -> partial cup once level with the fruit

from .apple_reach_single_env_cfg import AppleReachSingleEnvCfg, AppleReachSingleEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleReachSinglePPORunnerCfg

gym.register(
    id="AppleReachSingle-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSingleEnvCfg,
        "rsl_rl_cfg_entry_point": AppleReachSinglePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleReachSingle-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleReachSingleEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleReachSinglePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp after the single no-touch reach (apple_grasp_single_env_cfg.py)

from .apple_grasp_single_env_cfg import AppleGraspSingleEnvCfg, AppleGraspSingleEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspSinglePPORunnerCfg

gym.register(
    id="AppleGraspSingle-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSingleEnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspSinglePPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspSingle-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSingleEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspSinglePPORunnerCfg,
    },
    disable_env_checker=True,
)

# Grasp that finishes the approach by feel (apple_grasp_single_v2_env_cfg.py)

from .apple_grasp_single_v2_env_cfg import AppleGraspSingleV2EnvCfg, AppleGraspSingleV2EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspSingleV2PPORunnerCfg

gym.register(
    id="AppleGraspSingle-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSingleV2EnvCfg,
        "rsl_rl_cfg_entry_point": AppleGraspSingleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="AppleGraspSingle-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": AppleGraspSingleV2EnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": AppleGraspSingleV2PPORunnerCfg,
    },
    disable_env_checker=True,
)

# Reach that ends with the apple in the hand (apple_reach_single_v2_env_cfg.py),
# and the grasp that only closes behind it (apple_grasp_single_v3_env_cfg.py)

from .apple_reach_single_v2_env_cfg import AppleReachSingleV2EnvCfg, AppleReachSingleV2EnvCfg_PLAY
from .apple_grasp_single_v3_env_cfg import AppleGraspSingleV3EnvCfg, AppleGraspSingleV3EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleReachSingleV2PPORunnerCfg, AppleGraspSingleV3PPORunnerCfg

for _id, _env, _runner in (
    ("AppleReachSingle-v2", AppleReachSingleV2EnvCfg, AppleReachSingleV2PPORunnerCfg),
    ("AppleReachSingle-Play-v2", AppleReachSingleV2EnvCfg_PLAY, AppleReachSingleV2PPORunnerCfg),
    ("AppleGraspSingle-v3", AppleGraspSingleV3EnvCfg, AppleGraspSingleV3PPORunnerCfg),
    ("AppleGraspSingle-Play-v3", AppleGraspSingleV3EnvCfg_PLAY, AppleGraspSingleV3PPORunnerCfg),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": _runner},
        disable_env_checker=True,
    )

# v2 + palm touch input and the spindle reaches' touch rewards (apple_reach_single_tactile_env_cfg.py)

from .apple_reach_single_tactile_env_cfg import AppleReachSingleTactileEnvCfg, AppleReachSingleTactileEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleReachSingleTactilePPORunnerCfg

for _id, _env in (("AppleReachSingleTactile-v1", AppleReachSingleTactileEnvCfg),
                  ("AppleReachSingleTactile-Play-v1", AppleReachSingleTactileEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleReachSingleTactilePPORunnerCfg},
        disable_env_checker=True,
    )

# reach only apples the head camera sees, waist held at a fixed yaw, staging-point approach
# (apple_reach_visible_env_cfg.py)

from .apple_reach_visible_env_cfg import AppleReachVisibleEnvCfg, AppleReachVisibleEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleReachVisiblePPORunnerCfg

for _id, _env in (("AppleReachVisible-v1", AppleReachVisibleEnvCfg),
                  ("AppleReachVisible-Play-v1", AppleReachVisibleEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleReachVisiblePPORunnerCfg},
        disable_env_checker=True,
    )

# v1 + camera tracking during the reach, wide starts, command delay, the robot's shoulder-roll
# limit (apple_reach_visible_v2_env_cfg.py); same layout and log folder as v1 (warm start)

from .apple_reach_visible_v2_env_cfg import AppleReachVisibleV2EnvCfg, AppleReachVisibleV2EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleReachVisibleV2PPORunnerCfg

for _id, _env in (("AppleReachVisible-v2", AppleReachVisibleV2EnvCfg),
                  ("AppleReachVisible-Play-v2", AppleReachVisibleV2EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleReachVisibleV2PPORunnerCfg},
        disable_env_checker=True,
    )

# "v1.5": the visible reach, sharper at the goal (apple_reach_visible_precise_env_cfg.py)

from .apple_reach_visible_precise_env_cfg import (
    AppleReachVisiblePreciseEnvCfg, AppleReachVisiblePreciseEnvCfg_PLAY, AppleReachVisiblePrecisePPORunnerCfg,
)

for _id, _env in (("AppleReachVisiblePrecise-v1", AppleReachVisiblePreciseEnvCfg),
                  ("AppleReachVisiblePrecise-Play-v1", AppleReachVisiblePreciseEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleReachVisiblePrecisePPORunnerCfg},
        disable_env_checker=True,
    )

# tactile grasp behind the visible-apple reach (apple_grasp_visible_env_cfg.py)

from .apple_grasp_visible_env_cfg import AppleGraspVisibleEnvCfg, AppleGraspVisibleEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspVisiblePPORunnerCfg

for _id, _env in (("AppleGraspVisible-v1", AppleGraspVisibleEnvCfg),
                  ("AppleGraspVisible-Play-v1", AppleGraspVisibleEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleGraspVisiblePPORunnerCfg},
        disable_env_checker=True,
    )

from .apple_grasp_visible_env_cfg import AppleGraspVisibleV2EnvCfg, AppleGraspVisibleV2EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspVisibleV2PPORunnerCfg

for _id, _env in (("AppleGraspVisible-v2", AppleGraspVisibleV2EnvCfg),
                  ("AppleGraspVisible-Play-v2", AppleGraspVisibleV2EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleGraspVisibleV2PPORunnerCfg},
        disable_env_checker=True,
    )

# point-to-point arm policy: goal pocket + palm normal (+ optional fingers), no tree, no home
# (apple_arm_pose_env_cfg.py; pose library: scripts/build_arm_pose_library.py)

from .apple_arm_pose_env_cfg import AppleArmPoseEnvCfg, AppleArmPoseEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPosePPORunnerCfg

for _id, _env in (("AppleArmPose-v1", AppleArmPoseEnvCfg),
                  ("AppleArmPose-Play-v1", AppleArmPoseEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPosePPORunnerCfg},
        disable_env_checker=True,
    )

# v2: + holding the goal (hold phase, stillness, push while holding)

from .apple_arm_pose_env_cfg import AppleArmPoseV2EnvCfg, AppleArmPoseV2EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV2PPORunnerCfg

for _id, _env in (("AppleArmPose-v2", AppleArmPoseV2EnvCfg),
                  ("AppleArmPose-Play-v2", AppleArmPoseV2EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV2PPORunnerCfg},
        disable_env_checker=True,
    )

# v3: everywhere reachable, any waist yaw (+ waist input)

from .apple_arm_pose_env_cfg import AppleArmPoseV3EnvCfg, AppleArmPoseV3EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV3PPORunnerCfg

for _id, _env in (("AppleArmPose-v3", AppleArmPoseV3EnvCfg),
                  ("AppleArmPose-Play-v3", AppleArmPoseV3EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV3PPORunnerCfg},
        disable_env_checker=True,
    )

# tactile grasp behind the AppleArmPose waypoint reach, from scratch (apple_grasp_arm_pose_env_cfg.py)

from .apple_grasp_arm_pose_env_cfg import AppleGraspArmPoseEnvCfg, AppleGraspArmPoseEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspArmPosePPORunnerCfg

for _id, _env in (("AppleGraspArmPose-v1", AppleGraspArmPoseEnvCfg),
                  ("AppleGraspArmPose-Play-v1", AppleGraspArmPoseEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleGraspArmPosePPORunnerCfg},
        disable_env_checker=True,
    )

# v4: v2 within the robot's shoulder-roll limit (+0.0524 rad), fine-tuned from the robot's v1 policy

from .apple_arm_pose_env_cfg import AppleArmPoseV4EnvCfg, AppleArmPoseV4EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV4PPORunnerCfg

for _id, _env in (("AppleArmPose-v4", AppleArmPoseV4EnvCfg),
                  ("AppleArmPose-Play-v4", AppleArmPoseV4EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV4PPORunnerCfg},
        disable_env_checker=True,
    )

# v5: fruit-aware goals + hold + the robot's roll limit + waist yaw input, from scratch (apple_arm_pose_v5_env_cfg.py)

from .apple_arm_pose_v5_env_cfg import AppleArmPoseV5EnvCfg, AppleArmPoseV5EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV5PPORunnerCfg

for _id, _env in (("AppleArmPose-v5", AppleArmPoseV5EnvCfg),
                  ("AppleArmPose-Play-v5", AppleArmPoseV5EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV5PPORunnerCfg},
        disable_env_checker=True,
    )

# tactile grasp behind the fruit-aware v5 reach, camera tracking, from scratch (apple_grasp_arm_pose_v2_env_cfg.py)

from .apple_grasp_arm_pose_v2_env_cfg import AppleGraspArmPoseV2EnvCfg, AppleGraspArmPoseV2EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspArmPoseV2PPORunnerCfg

for _id, _env in (("AppleGraspArmPose-v2", AppleGraspArmPoseV2EnvCfg),
                  ("AppleGraspArmPose-Play-v2", AppleGraspArmPoseV2EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleGraspArmPoseV2PPORunnerCfg},
        disable_env_checker=True,
    )

# 2026-11-14: the grasp shaped like its harvest use (frozen at the bench's grip, pull + carry), reachable targets
# only, warm start from v2 model_300 (apple_grasp_arm_pose_v3_env_cfg.py)

from .apple_grasp_arm_pose_v3_env_cfg import AppleGraspArmPoseV3EnvCfg, AppleGraspArmPoseV3EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleGraspArmPoseV3PPORunnerCfg

for _id, _env in (("AppleGraspArmPose-v3", AppleGraspArmPoseV3EnvCfg),
                  ("AppleGraspArmPose-Play-v3", AppleGraspArmPoseV3EnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleGraspArmPoseV3PPORunnerCfg},
        disable_env_checker=True,
    )


# v6: camera-aware goals (visibility + virtual neighbours), 34 inputs (no waist, fruit or via flag), warm start
# from v5 (apple_arm_pose_v6_env_cfg.py). Play-v6-v5obs: the v6 goal stream with v5's 37 inputs (evaluation only)

from .apple_arm_pose_v6_env_cfg import (
    AppleArmPoseV6EnvCfg,
    AppleArmPoseV6EnvCfg_PLAY,
    AppleArmPoseV6V5ObsEnvCfg_PLAY,
)
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV6PPORunnerCfg

for _id, _env in (("AppleArmPose-v6", AppleArmPoseV6EnvCfg),
                  ("AppleArmPose-Play-v6", AppleArmPoseV6EnvCfg_PLAY),
                  ("AppleArmPose-Play-v6-v5obs", AppleArmPoseV6V5ObsEnvCfg_PLAY)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV6PPORunnerCfg},
        disable_env_checker=True,
    )


# v65 / v7: trunk-aware (virtual trunk next to every goal fruit; v7 also sees a detector-like trunk bearing),
# 2026-12-23 (apple_arm_pose_v7_env_cfg.py)

from .apple_arm_pose_v7_env_cfg import (
    AppleArmPoseV65EnvCfg,
    AppleArmPoseV65EnvCfg_PLAY,
    AppleArmPoseV7EnvCfg,
    AppleArmPoseV7EnvCfg_PLAY,
    AppleArmPoseV7bEnvCfg,
)
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV65PPORunnerCfg, AppleArmPoseV7PPORunnerCfg, AppleArmPoseV7bPPORunnerCfg

for _id, _env, _run in (("AppleArmPose-v65", AppleArmPoseV65EnvCfg, AppleArmPoseV65PPORunnerCfg),
                        ("AppleArmPose-Play-v65", AppleArmPoseV65EnvCfg_PLAY, AppleArmPoseV65PPORunnerCfg),
                        ("AppleArmPose-v7", AppleArmPoseV7EnvCfg, AppleArmPoseV7PPORunnerCfg),
                        ("AppleArmPose-Play-v7", AppleArmPoseV7EnvCfg_PLAY, AppleArmPoseV7PPORunnerCfg),
                        ("AppleArmPose-v7b", AppleArmPoseV7bEnvCfg, AppleArmPoseV7bPPORunnerCfg)):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": _run},
        disable_env_checker=True,
    )


# v8: the v6.5 reach on a free base held by the fine-tuned HAU leg policy (g1_legft), + pelvis IMU inputs,
# remembered goal without odometry, 2026-12-24 (apple_arm_pose_v8_env_cfg.py)
from .apple_arm_pose_v8_env_cfg import AppleArmPoseV8EnvCfg, AppleArmPoseV8EnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV8PPORunnerCfg

for _id, _env in (("AppleArmPose-v8", AppleArmPoseV8EnvCfg), ("AppleArmPose-Play-v8", AppleArmPoseV8EnvCfg_PLAY)):
    gym.register(id=_id, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                 kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV8PPORunnerCfg},
                 disable_env_checker=True)


# v8u: v8 with Unitree's whole-body walker as the legs, from scratch, 2026-12-24 (apple_arm_pose_v8u_env_cfg.py)
from .apple_arm_pose_v8u_env_cfg import AppleArmPoseV8uEnvCfg, AppleArmPoseV8uEnvCfg_PLAY
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV8uPPORunnerCfg

for _id, _env in (("AppleArmPose-v8u", AppleArmPoseV8uEnvCfg), ("AppleArmPose-Play-v8u", AppleArmPoseV8uEnvCfg_PLAY)):
    gym.register(id=_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": _env, "rsl_rl_cfg_entry_point": AppleArmPoseV8uPPORunnerCfg})
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV8uFtPPORunnerCfg
gym.register(id="AppleArmPose-v8u-ft", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": AppleArmPoseV8uEnvCfg, "rsl_rl_cfg_entry_point": AppleArmPoseV8uFtPPORunnerCfg})
from .agents.rsl_rl_ppo_cfg import AppleArmPoseV8wPPORunnerCfg
gym.register(id="AppleArmPose-v8w", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": AppleArmPoseV8uEnvCfg, "rsl_rl_cfg_entry_point": AppleArmPoseV8wPPORunnerCfg})
