# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""
AppleArmPose-v8 (user, 2026-12-24): the v6.5 reach (apple_arm_pose_v7_env_cfg.AppleArmPoseV65EnvCfg: camera-aware
goals, virtual neighbours, virtual trunk) on a FREE BASE balanced by the fine-tuned HAU leg policy
(g1_legft v1_1499; envs/mdp/arm_pose_v8.py), so the arm learns to reach while the body moves under it.

  * robot: the bench's robot with the leg policy's gains (leg_policy_loco.configure_robot), free base, 4 iterations;
    the bench's ground friction ("max", 1.0); the legs stand (twist 0); the episode ends on a fall.
  * inputs 34 -> 40: goal_delta / goal_position from the REMEMBERED goal (no odometry: the true goal + the torso's
    translation since the goal was set; rotation known from the IMU), + the pelvis IMU (gravity, gyro) appended.
  * rewards / success on the TRUE goal (as v6.5), + a fall penalty.
  * warm start: v6.5's final model with 6 zero input columns (scripts/warmstart_add_inputs.py --add 6).
"""

import isaaclab.sim as sim_utils
from isaaclab.envs import mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .apple_arm_pose_env_cfg import ObservationsCfg, POCKET
from .apple_arm_pose_v6_env_cfg import ObservationsV6Cfg
from .apple_arm_pose_v7_env_cfg import AppleArmPoseV65EnvCfg, CurriculumV65Cfg, EventsV65Cfg, RewardsV65Cfg, _play
from .mdp import arm_pose_v8 as v8
from .mdp import leg_policy_loco as LEGP


@configclass
class ObservationsV8Cfg(ObservationsCfg):
    @configclass
    class PolicyObs(ObservationsV6Cfg.PolicyObs):
        goal_delta = ObsTerm(func=v8.obs_goal_delta_belief, params={"pocket_local": POCKET})
        goal_position = ObsTerm(func=v8.obs_goal_position_belief, params={"pocket_local": POCKET})
        imu = ObsTerm(func=v8.obs_imu, noise=Unoise(n_min=-0.03, n_max=0.03))       # appended: 34 -> 40

    policy: PolicyObs = PolicyObs()


@configclass
class EventsV8Cfg(EventsV65Cfg):
    reset_base = EventTerm(func=mdp.reset_root_state_uniform, mode="reset",
                           params={"pose_range": {}, "velocity_range": {}})
    reset_legs = EventTerm(func=v8.reset_legs, mode="reset")
    # after advance_goals / assign_* (declaration order: the parents' terms first)
    update_belief = EventTerm(func=v8.update_belief, mode="interval", interval_range_s=(0.0, 0.0))
    step_legs = EventTerm(func=v8.step_legs, mode="interval", interval_range_s=(0.0, 0.0))
    push = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(6.0, 12.0),
                     params={"velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}})


@configclass
class RewardsV8Cfg(RewardsV65Cfg):
    fall = RewTerm(func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": "fell"})


@configclass
class CurriculumV8Cfg(CurriculumV65Cfg):
    base = CurrTerm(func=v8.base_metrics)


@configclass
class AppleArmPoseV8EnvCfg(AppleArmPoseV65EnvCfg):
    observations: ObservationsV8Cfg = ObservationsV8Cfg()
    events: EventsV8Cfg = EventsV8Cfg()
    rewards: RewardsV8Cfg = RewardsV8Cfg()
    curriculum: CurriculumV8Cfg = CurriculumV8Cfg()

    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot.copy()
        robot.spawn = robot.spawn.copy()
        robot.spawn.articulation_props = robot.spawn.articulation_props.copy()
        robot.init_state = robot.init_state.copy()
        robot.actuators = dict(robot.actuators)
        LEGP.configure_robot(robot, v8.LEG_NPZ, solver_iters=4)
        robot.actuators.pop("waist_locked", None)
        self.scene.robot = robot
        self.terminations.fell = DoneTerm(func=v8.fell)
        # the bench's walker ground physics
        self.scene.ground.spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="max")
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.bounce_threshold_velocity = 0.01


@configclass
class AppleArmPoseV8EnvCfg_PLAY(AppleArmPoseV8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.events.push = None
