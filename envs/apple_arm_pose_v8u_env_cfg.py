# Copyright 2025 - G1 Dex3 Apple Grasp Project
"""
AppleArmPose-v8u (user, 2026-12-24): v8 (remembered goal without odometry + pelvis IMU, 40 inputs, rewards on the
true goal, pushes, fall penalty) with UNITREE's whole-body walker as the legs instead of the fine-tuned HAU policy --
the default bench system's legs -- trained FROM SCRATCH (the v8 warm start from v6.5 kept the action noise at 0.09
and plateaued at reached share 0.45 by iteration 200).

  * robot: unitree_loco.configure_robot (Unitree's leg / waist gains, 4 solver position iterations, arm armature
    0.01, root 0.80 m, idle left arm straight), the bench's ground friction;
  * legs: UnitreeLoco stepped every env step (50 Hz) at the stand command [0, 0, 0, 0.8].
"""

from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
import isaaclab.sim as sim_utils

from .apple_arm_pose_v7_env_cfg import AppleArmPoseV65EnvCfg, _play
from .apple_arm_pose_v8_env_cfg import ObservationsV8Cfg, EventsV8Cfg, RewardsV8Cfg, CurriculumV8Cfg
from .mdp import arm_pose_v8 as v8
from .mdp import unitree_loco as UL


@configclass
class EventsV8uCfg(EventsV8Cfg):
    reset_legs = EventTerm(func=v8.reset_legs_unitree, mode="reset")
    step_legs = EventTerm(func=v8.step_legs_unitree, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class AppleArmPoseV8uEnvCfg(AppleArmPoseV65EnvCfg):
    observations: ObservationsV8Cfg = ObservationsV8Cfg()
    events: EventsV8uCfg = EventsV8uCfg()
    rewards: RewardsV8Cfg = RewardsV8Cfg()
    curriculum: CurriculumV8Cfg = CurriculumV8Cfg()

    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot.copy()
        robot.spawn = robot.spawn.copy()
        robot.spawn.articulation_props = robot.spawn.articulation_props.copy()
        robot.init_state = robot.init_state.copy()
        robot.actuators = dict(robot.actuators)
        robot.actuators.pop("waist_locked", None)
        UL.configure_robot(robot)
        self.scene.robot = robot
        self.terminations.fell = DoneTerm(func=v8.fell)
        self.scene.ground.spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="max")
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.bounce_threshold_velocity = 0.01


@configclass
class AppleArmPoseV8uEnvCfg_PLAY(AppleArmPoseV8uEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.events.push = None
