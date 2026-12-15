# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""
Camera-aware point-to-point arm policy (AppleArmPose-v6), warm-started from v5.

User, 2026-12-14 (simulation only, no robot access): the robot has only the
head camera; to close the loop with vision during the reach, the arm must
come as near as it can to the apple without touching the other apples and
without hiding the apple from the camera. Partial occlusion that still lets
the detector find it is not penalised (more workspace); full occlusion is.
Keep the inputs to the minimum.

v6 = v5 (apple_arm_pose_v5_env_cfg.py: v1 task + hold + fruit keep-out +
tracked goals + the robot's shoulder-roll limit) with
  - 34 inputs instead of 37: NO waist yaw (in the torso frame the goal inputs
    do not change with the yaw; the policy still trains at random fixed waist
    yaws), NO fruit flag (every stop goal carries the virtual fruit), NO via
    flag (no pass-through goals: the robot never sends them);
  - virtual NEIGHBOUR apples around every goal, none in the approach corridor
    (arm_pose_visible.assign_neighbours), and a penalty for pushing into them;
  - a HIDDEN-GOAL penalty from a ray-cast visible share of the goal fruit
    seen from the calibrated head camera (arm_pose_visible.update_visibility):
    zero while >= VIS_THR of it is visible, only for goals in the camera's
    view, off within VIS_NEAR of the goal (the cup must cover it there).
Observation (34): arm joint positions / velocities (14), goal - pocket (3),
goal - right shoulder (3), goal palm normal in the palm frame (3), goal finger
direction in the palm frame (3), finger_on (1), last action (7) -- the v5
columns 0-26 and 29-35. Action (7): as v5.

Warm start: scripts/warmstart_v6_from_v5.py drops v5's input columns 27 (via),
28 (fruit) and 36 (waist yaw), folding each one's contribution at its v6 value
(via 0, fruit 1, waist 0) into the first layer's bias -- the starting v6
policy acts exactly as v5 with those inputs fixed.
"""

from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
)
from isaaclab.utils import configclass

from .apple_arm_pose_env_cfg import POCKET, ObservationsCfg
from .apple_arm_pose_v5_env_cfg import (
    AppleArmPoseV5EnvCfg,
    CurriculumV5Cfg,
    EventsV5Cfg,
    ObservationsV5Cfg,
    RewardsV5Cfg,
)
from .apple_reach_visible_env_cfg import CAMERA_D435I
from .mdp import arm_pose_visible as apv

#: the detector still finds a fruit with at least this share of it visible (a guess: not yet measured on the
#: robot's recordings); below it the hidden-goal penalty grows linearly to 1 at full occlusion
VIS_THR = 0.5
#: the penalty is off once the pocket is this close to the goal: the cup covers the fruit there (grasp hand-off)
VIS_NEAR = 0.04
#: virtual neighbours per goal (each present with NB_PROB), radii as the fruit, surface gap to the goal fruit
NB_K, NB_PROB, NB_GAP = 4, 0.6, (0.01, 0.08)
#: share of goals drawn inside the head camera's view (the harvest's apple goals)
VIEW_PROB = 0.5
#: rays per visibility test (points on the camera-facing half of the fruit)
VIS_RAYS = 12


@configclass
class ObservationsV6Cfg(ObservationsCfg):
    @configclass
    class PolicyObs(ObservationsV5Cfg.PolicyObs):
        goal_flags = ObsTerm(func=apv.obs_finger_on)                  # 3 -> 1: finger_on only
        waist_yaw = None                                              # dropped

    policy: PolicyObs = PolicyObs()


@configclass
class RewardsV6Cfg(RewardsV5Cfg):
    # 1 per second at full occlusion of an in-view goal still > VIS_NEAR away, x 2
    hidden_goal = RewTerm(func=apv.penalty_hidden_goal, weight=-2.0, params={"thr": VIS_THR})
    # as the fruit sweep: (penetration / 2 cm)^2 per sphere and neighbour, x 3
    neighbour_push = RewTerm(func=apv.penalty_neighbour_push, weight=-3.0,
                             params={"deadband": 0.005, "ref": 0.02, "cap": 4.0})


@configclass
class EventsV6Cfg(EventsV5Cfg):
    reset_visibility = EventTerm(func=apv.reset_visibility, mode="reset", params={"k": NB_K, "m": VIS_RAYS})
    # after assign_fruit (declaration order: the parent's terms come first)
    assign_neighbours = EventTerm(func=apv.assign_neighbours, mode="interval", interval_range_s=(0.0, 0.0),
                                  params={"k": NB_K, "m": VIS_RAYS, "prob": NB_PROB, "gap_range": NB_GAP})
    update_visibility = EventTerm(func=apv.update_visibility, mode="interval", interval_range_s=(0.0, 0.0),
                                  params={"camera": CAMERA_D435I, "pocket_local": POCKET, "thr": VIS_THR,
                                          "near": VIS_NEAR})


@configclass
class CurriculumV6Cfg(CurriculumV5Cfg):
    visibility = CurrTerm(func=apv.visibility_metrics)


@configclass
class AppleArmPoseV6EnvCfg(AppleArmPoseV5EnvCfg):
    observations: ObservationsV6Cfg = ObservationsV6Cfg()
    rewards: RewardsV6Cfg = RewardsV6Cfg()
    events: EventsV6Cfg = EventsV6Cfg()
    curriculum: CurriculumV6Cfg = CurriculumV6Cfg()

    def __post_init__(self):
        super().__post_init__()
        # every goal a stop goal, every stop goal a fruit goal (no flags tell them apart); the finger direction
        # keeps the base share (50%: the basket goal needs it)
        self.events.advance_goals.params["via_prob"] = 0.0
        # VIEW_PROB of the goals are drawn where the head camera sees them (only ~5% of the library's goals are:
        # the harvest's apple goals always are) -- else the visibility penalty would almost never act
        self.events.advance_goals.params["view_prob"] = VIEW_PROB
        self.events.reset_arm_pose.params["view_camera"] = CAMERA_D435I
        self.events.assign_fruit.params.update({"all_stop": True, "fruit_prob": 1.0, "finger_free_prob": 0.0})


@configclass
class AppleArmPoseV6EnvCfg_PLAY(AppleArmPoseV6EnvCfg):
    """A few envs, the goal and the neighbours drawn (env 0), for watching a policy (play.py)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.eye = (1.3, -1.0, 1.45)
        self.viewer.lookat = (0.15, -0.15, 1.0)
        from .mdp import arm_pose as ap

        self.events.draw_goal = EventTerm(func=ap.draw_goal, mode="interval", interval_range_s=(0.0, 0.0))
        self.events.draw_neighbours = EventTerm(func=apv.draw_neighbours, mode="interval",
                                                interval_range_s=(0.0, 0.0))


@configclass
class AppleArmPoseV6V5ObsEnvCfg_PLAY(AppleArmPoseV6EnvCfg):
    """EVALUATION ONLY: the v6 goal stream, neighbours and visibility metrics with v5's 37 inputs (flags: via 0,
    fruit 1 on every stop goal; the waist yaw) -- so a v5 export is measured on the same goals as v6."""
    observations: ObservationsV5Cfg = ObservationsV5Cfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
