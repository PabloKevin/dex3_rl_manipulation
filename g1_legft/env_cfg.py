"""G1 leg fine-tune: the HAU leg policy keeps the robot standing still (or takes a short step) while the harvest
moves the right arm, turns the waist yaw, pulls on the stem and carries the apple.

Robot = the harvest bench's (robot_cfg.make_robot_cfg). Policy = HAU's network (13 outputs, 534 inputs), warm
started exactly; the arm / waist / hand wrench come from HarvestDisturbanceCommand (traces of the real bench +
random motion), the twist from TwistCommand (mostly stand, sometimes a step). See g1_legft/README.md.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from g1_legft import hau, mdp
from g1_legft import robot_cfg as rc

NPZ = hau.DEFAULT_NPZ
LEG_JOINTS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
LEGS_CFG = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=rc.FEET_BODIES, preserve_order=True)
TORSO = SceneEntityCfg("robot", body_names="torso_link")
PELVIS = SceneEntityCfg("robot", body_names="pelvis")


@configclass
class LegFTSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply", restitution_combine_mode="multiply",
                                                        static_friction=1.0, dynamic_friction=1.0),
        debug_vis=False)
    robot: ArticulationCfg = rc.make_robot_cfg(NPZ)
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)))


@configclass
class CommandsCfg:
    twist = mdp.TwistCommandCfg()
    harvest = mdp.HarvestDisturbanceCommandCfg(npz=NPZ)


@configclass
class ActionsCfg:
    legs = mdp.HauLegActionCfg(npz=NPZ)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        hau = ObsTerm(func=mdp.HauObservation, params={"npz": NPZ, "twist_command": "twist",
                                                       "noise": (0.05, 0.02, 0.01, 0.3)})

        def __post_init__(self):
            self.enable_corruption = False      # the term adds its own per-frame noise
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        twist = ObsTerm(func=mdp.generated_commands, params={"command_name": "twist"})
        hold = ObsTerm(func=mdp.hold_error_obs)
        disturbance = ObsTerm(func=mdp.disturbance_obs)
        feet_forces = ObsTerm(func=mdp.feet_contact_forces, params={"sensor_cfg": FEET_SENSOR})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.5, 1.25),
                "dynamic_friction_range": (0.5, 1.25), "restitution_range": (0.0, 0.0), "num_buckets": 64})
    add_torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": TORSO, "mass_distribution_params": (-1.0, 2.0), "operation": "add"})
    torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com, mode="startup",
        params={"asset_cfg": TORSO, "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)}})
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="startup",
        params={"asset_cfg": LEGS_CFG, "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.85, 1.15), "operation": "scale"})
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={"pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)},
                "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0),
                                   "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05), "yaw": (-0.05, 0.05)}})
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset", params={"position_range": (-0.03, 0.03), "velocity_range": (-0.1, 0.1)})
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}})


@configclass
class RewardsCfg:
    # task
    track_lin_vel = RewTerm(func=mdp.track_lin_vel_xy_yaw_exp, weight=1.5, params={"std": 0.2})
    track_ang_vel = RewTerm(func=mdp.track_ang_vel_z_exp, weight=1.0, params={"std": 0.2})
    hold_pos = RewTerm(func=mdp.hold_position_exp, weight=1.0, params={"std": 0.05})
    hold_yaw = RewTerm(func=mdp.hold_yaw_exp, weight=1.0, params={"std": 0.08})
    hold_drift = RewTerm(func=mdp.hold_drift_l1, weight=-2.0)
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    fall = RewTerm(func=mdp.is_terminated, weight=-200.0)
    # quiet body
    torso_ang_vel = RewTerm(func=mdp.torso_ang_vel_l2, weight=-0.2, params={"asset_cfg": TORSO})
    torso_lin_vel = RewTerm(func=mdp.torso_lin_vel_l2_standing, weight=-2.0, params={"asset_cfg": TORSO})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    # feet
    feet_air_standing = RewTerm(func=mdp.standing_feet_air, weight=-0.3, params={"sensor_cfg": FEET_SENSOR})
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.3,
                         params={"asset_cfg": SceneEntityCfg("robot", body_names=rc.FEET_BODIES),
                                 "sensor_cfg": SceneEntityCfg("contact_forces", body_names=rc.FEET_BODIES)})
    # regularisation / stay near the original behaviour
    stay_close = RewTerm(func=mdp.stay_close_to_hau, weight=-0.05, params={"npz": NPZ})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": LEGS_CFG})
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": LEGS_CFG})
    effort_near_limit = RewTerm(func=mdp.effort_near_limit, weight=-1.0, params={"ratio": 0.8, "asset_cfg": LEGS_CFG})
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link", ".*_knee_link", ".*_hip_.*_link"])})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    pelvis_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.45})
    pelvis_tilt = DoneTerm(func=mdp.body_tilt_exceeds, params={"max_tilt": 0.8, "asset_cfg": PELVIS})
    torso_contact = DoneTerm(func=mdp.illegal_contact,
                             params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link"])})


@configclass
class G1LegFTEnvCfg(ManagerBasedRLEnvCfg):
    scene: LegFTSceneCfg = LegFTSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4                     # 50 Hz, as the HAU runtime and the bench
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.friction_correlation_distance = 0.00625      # the bench's walker settings
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2 ** 15
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (2.5, 2.5, 1.2)
        self.viewer.lookat = (0.0, 0.0, 0.6)


@configclass
class G1LegFTEnvCfg_PLAY(G1LegFTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.hau.params["noise"] = (0.0, 0.0, 0.0, 0.0)
        self.events.push_robot = None
        self.commands.harvest.curriculum_steps = 0
