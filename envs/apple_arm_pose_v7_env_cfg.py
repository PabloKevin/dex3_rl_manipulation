# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""
Trunk-aware point-to-point arm policies (user, 2026-12-23), on top of v6
(apple_arm_pose_v6_env_cfg.py: camera-aware goals, virtual neighbours):

  AppleArmPose-v65 ("v6.5"): v6 + a VIRTUAL TRUNK touching every goal fruit
      (arm_pose_trunk.assign_trunk: the bench's hanging-apple tree, thin
      staked trunk at a random side, never between the hand and the fruit,
      always clearable at the goal by some hand roll) and a penalty for
      pressing into it. Same 34 inputs as v6: the policy does NOT know where
      the trunk is. Warm start: v6's final model as is.
  AppleArmPose-v7: v65 + 3 inputs (arm_pose_trunk.obs_trunk): the trunk's
      bearing from the fruit in the torso frame (cos, sin) as a detector
      would give it (+-25 deg, 7% mirrored side, 25% unknown -> zeros, flag 0),
      drawn once per goal. Warm start: v65's model with 3 zero input columns.

The user keeps the trunk input only if v7 clearly beats v65 on the bench
(real trunk detection is uncertain: leaves, colour cast).
"""

from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
)
from isaaclab.utils import configclass

from .apple_arm_pose_env_cfg import ObservationsCfg
from .apple_arm_pose_v6_env_cfg import (
    AppleArmPoseV6EnvCfg,
    CurriculumV6Cfg,
    EventsV6Cfg,
    ObservationsV6Cfg,
    RewardsV6Cfg,
)
from .mdp import arm_pose as ap
from .mdp import arm_pose_trunk as apt
from .mdp import arm_pose_visible as apv

#: clearance the trunk penalty asks for (m) and its weight (as the neighbour push: -3)
TRUNK_MARGIN = 0.005
TRUNK_W = -3.0


@configclass
class RewardsV65Cfg(RewardsV6Cfg):
    trunk_push = RewTerm(func=apt.penalty_trunk_push, weight=TRUNK_W,
                         params={"margin": TRUNK_MARGIN, "deadband": 0.0, "ref": 0.02, "cap": 4.0})


@configclass
class EventsV65Cfg(EventsV6Cfg):
    reset_trunk = EventTerm(func=apt.reset_trunk, mode="reset")
    # after assign_neighbours (declaration order: the parents' terms first)
    assign_trunk = EventTerm(func=apt.assign_trunk, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class CurriculumV65Cfg(CurriculumV6Cfg):
    trunk = CurrTerm(func=apt.trunk_metrics)


@configclass
class AppleArmPoseV65EnvCfg(AppleArmPoseV6EnvCfg):
    rewards: RewardsV65Cfg = RewardsV65Cfg()
    events: EventsV65Cfg = EventsV65Cfg()
    curriculum: CurriculumV65Cfg = CurriculumV65Cfg()


@configclass
class ObservationsV7Cfg(ObservationsCfg):
    @configclass
    class PolicyObs(ObservationsV6Cfg.PolicyObs):
        trunk = ObsTerm(func=apt.obs_trunk)                         # appended: 34 -> 37

    policy: PolicyObs = PolicyObs()


@configclass
class AppleArmPoseV7EnvCfg(AppleArmPoseV65EnvCfg):
    observations: ObservationsV7Cfg = ObservationsV7Cfg()


def _play(cfg):
    cfg.scene.num_envs = 4
    cfg.observations.policy.enable_corruption = False
    cfg.viewer.origin_type = "env"
    cfg.viewer.env_index = 0
    cfg.viewer.eye = (1.3, -1.0, 1.45)
    cfg.viewer.lookat = (0.15, -0.15, 1.0)
    cfg.events.draw_goal = EventTerm(func=ap.draw_goal, mode="interval", interval_range_s=(0.0, 0.0))
    cfg.events.draw_neighbours = EventTerm(func=apv.draw_neighbours, mode="interval", interval_range_s=(0.0, 0.0))
    cfg.events.draw_trunk = EventTerm(func=apt.draw_trunk, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class AppleArmPoseV65EnvCfg_PLAY(AppleArmPoseV65EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class AppleArmPoseV7EnvCfg_PLAY(AppleArmPoseV7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class AppleArmPoseV7bEnvCfg(AppleArmPoseV7EnvCfg):
    """v7b (2026-12-23): v7 ignored its trunk inputs (first-layer column norms 0.017 vs 2.1) with the trunk penalty at
    -3; the same task with the penalty x4 (-12), so knowing the trunk's side is worth more."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.trunk_push.weight = 4.0 * TRUNK_W
