"""Physical trunk for the spindle tree: two kinematic capsules that collide
with the robot and the apples, plus contact sensors that tell which robot
link touches the trunk and how hard.

The scene's TreeTrunk / TreeTrunkTop cylinders are visual only (no
colliders): the hand used to pass through them. These capsules follow the
same axis as the visuals (apple_tree._TreeState trunk / trunk_kink /
trunk_lean, so they follow rotate_tree too):

  lower: vertical, radius r_low, its top at the kink, L_LOW long (it runs
         into the ground -- kinematic vs static makes no contact);
  upper: from the kink along the lean, radius r_top, L_TOP long (past the
         visual top; the hand never gets that high).

Fixed lengths: a new tree only changes their POSE (write_root_pose_to_sim),
never their size -- PhysX does not reliably pick up collider scale changes
after the start.

Sensing: Isaac Lab's filtered contact reporting is one-to-many (one sensor
body per env vs many filter bodies; see the long note on contact sensors in
apple_grasp_env_cfg.py). So the SENSOR sits on each capsule (one body) and
the filter lists the robot links (+ the target apple): force_matrix_w
[N, 1, F, 3] = force between that capsule and each link.

Opt-in: scripts/play_harvest_robot.py --trunk_collide 1. Training envs are
unchanged.

SWAY (add_to_scene(sway=...), --trunk_sway 1): the whole trunk is a small
fixed-base ARTICULATION instead of the kinematic capsules (a kinematic body
is infinitely heavy: whatever presses on it, it never moves, and PhysX
reports the penetration as kN forces). Each env builds its own (its radius
factor and its kink height are drawn up front, sway["scales"] / ["kinks"]):

  low:   r_low, ground -> kink, on two revolute joints (x, y) AT THE GROUND
         with spring + damper drives (k_base, Nm/rad) -- the tree on its
         stake (tall-spindle trees are staked / tied to a trellis: stiff);
  top:   r_top, from the kink along the lean, on two more spring-damped
         joints at the kink (k_kink) -- the thin leader bending.

Gravity is off on these links (the tree keeps its sampled shape). Hanging
apples (harvest.PendulumStem) ride on it: every physics substep their pivot
follows the link it sits on, and the rod force goes back into that link at
the pivot (a pull on the fruit bends the tree). The trunk links carry the
contact sensors; the scene's visual trunk cylinders are hidden and the
capsules drawn in bark colour instead.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

L_LOW = 2.0          # m, cylinder part of the lower capsule
L_TOP = 1.6          # m, upper capsule (kink 0.5-0.9 -> reaches >= 2.1 m)
LOW_NAME, TOP_NAME = "trunk_col_low", "trunk_col_top"
SENSOR_LOW, SENSOR_TOP = "trunk_contact_low", "trunk_contact_top"
SWAY_NAME, SENSOR_STUB = "trunk_sway", "trunk_contact_stub"
GROUND_GAP = 0.01    # m, (sway) the lower capsule's bottom above the ground (no rubbing on the ground plane)
WOOD = 600.0         # kg/m3
BARK = (0.36, 0.25, 0.16)

#: robot links (and the target apple) the trunk contacts are reported for, in
#: this order (force_matrix_w's filter axis)
LINKS = (
    "right_shoulder_yaw_link", "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
    "right_wrist_yaw_link", "right_hand_palm_link",
    "right_hand_thumb_0_link", "right_hand_thumb_1_link", "right_hand_thumb_2_link",
    "right_hand_index_0_link", "right_hand_index_1_link", "right_hand_middle_0_link", "right_hand_middle_1_link",
)
FILTERS = LINKS + ("Apple",)
THUMB = tuple(i for i, n in enumerate(LINKS) if "thumb" in n)
FINGERS = tuple(i for i, n in enumerate(LINKS) if "index" in n or "middle" in n)
HAND = tuple(i for i, n in enumerate(LINKS) if "hand" in n)
ARM = tuple(i for i, n in enumerate(LINKS) if "hand" not in n)
APPLE_COL = len(LINKS)


def sway_inertia(r_low: float, r_top: float, H_LOW: float) -> tuple[float, float, float, float]:
    """(mass low, mass top, inertia of the whole tree about the hinge, of
    the top about the kink), kg / kg m2, wood rods (gravity off)."""
    m_lo = WOOD * math.pi * r_low ** 2 * H_LOW
    m_up = WOOD * math.pi * r_top ** 2 * L_TOP
    i_up = m_up * L_TOP ** 2 / 3.0
    i_all = m_lo * H_LOW ** 2 / 3.0 + i_up + m_up * (H_LOW ** 2 + H_LOW * L_TOP)
    return m_lo, m_up, i_all, i_up


def write_sway_usd(path: str, r_low: float, r_top: float, friction: float, H_LOW: float) -> None:
    """The swaying trunk articulation (see the module note). Every link's
    frame AND centre of mass sit at its hinge (inertia about the hinge), so
    a wrench added about the link origin is exact."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    m_lo, m_up, _, _ = sway_inertia(r_low, r_top, H_LOW)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/TrunkSway")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim()).CreateEnabledSelfCollisionsAttr(False)
    mat = UsdShade.Material.Define(st, "/TrunkSway/Bark")
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm = UsdPhysics.MaterialAPI(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction)
    pm.CreateDynamicFrictionAttr(friction)
    pm.CreateRestitutionAttr(0.0)

    def body(name, z, mass, ixy, iz):
        x = UsdGeom.Xform.Define(st, f"/TrunkSway/{name}")
        x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z))
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
        m = UsdPhysics.MassAPI.Apply(x.GetPrim())
        m.CreateMassAttr(mass)
        m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy, ixy, iz))
        return x.GetPath()

    def capsule(parent, r, z0, z1):
        c = UsdGeom.Capsule.Define(st, f"{parent}/col")
        c.CreateRadiusAttr(r)
        c.CreateHeightAttr(z1 - z0)
        c.CreateAxisAttr("Z")
        c.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5 * (z0 + z1)))
        c.CreateDisplayColorAttr([Gf.Vec3f(*BARK)])
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        pc = PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
        pc.CreateContactOffsetAttr(0.002)
        pc.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    def joint(name, b0, b1, axis, z0):
        j = UsdPhysics.RevoluteJoint.Define(st, f"/TrunkSway/{name}")
        if b0 is not None:
            j.CreateBody0Rel().SetTargets([b0])
        j.CreateBody1Rel().SetTargets([b1])
        j.CreateAxisAttr(axis)
        j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, z0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        j.CreateLowerLimitAttr(-60.0)
        j.CreateUpperLimitAttr(60.0)
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(1.0)
        d.CreateDampingAttr(0.1)
        d.CreateTargetPositionAttr(0.0)

    tiny = 1e-4
    anchor = body("anchor", 0.0, 0.5, 1e-3, 1e-3)
    fj = UsdPhysics.FixedJoint.Define(st, "/TrunkSway/root_joint")
    fj.CreateBody1Rel().SetTargets([anchor])
    bx = body("bx", 0.0, 0.05, tiny, tiny)
    low = body("low", 0.0, m_lo, m_lo * H_LOW ** 2 / 3.0, 0.5 * m_lo * r_low ** 2)
    capsule(low, r_low, r_low + GROUND_GAP, H_LOW)    # bottom hemisphere GROUND_GAP above the ground hinge
    kx = body("kx", H_LOW, 0.05, tiny, tiny)
    top = body("top", H_LOW, m_up, m_up * L_TOP ** 2 / 3.0, 0.5 * m_up * r_top ** 2)
    capsule(top, r_top, 0.0, L_TOP)
    joint("j_bx", anchor, bx, "X", 0.0)
    joint("j_by", bx, low, "Y", 0.0)
    joint("j_kx", low, kx, "X", H_LOW)
    joint("j_ky", kx, top, "Y", 0.0)
    st.GetRootLayer().Save()


def add_to_scene(scene_cfg, r_low: float, r_top: float, friction: float = 0.8, visible: bool = False,
                 sway: dict | None = None) -> None:
    """Before gym.make: the two capsules and their sensors; with sway
    (k_base, k_kink Nm/rad, zeta, usd_dir) the stub + the swaying
    articulation instead."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg

    if sway is not None:
        _add_sway(scene_cfg, r_low, r_top, friction, sway)
        return

    for name, r, L, z in ((LOW_NAME, r_low, L_LOW, -5.0), (TOP_NAME, r_top, L_TOP, -8.0)):
        setattr(scene_cfg, name, RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + ("TrunkColLow" if name == LOW_NAME else "TrunkColTop"),
            spawn=sim_utils.CapsuleCfg(
                radius=r, height=L, axis="Z", visible=visible,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.9)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 3.0, z)),     # parked until the first tree
        ))
    filt = ["{ENV_REGEX_NS}/Robot/" + n for n in LINKS] + ["{ENV_REGEX_NS}/Apple"]
    for sname, prim in ((SENSOR_LOW, "TrunkColLow"), (SENSOR_TOP, "TrunkColTop")):
        setattr(scene_cfg, sname, ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/" + prim, update_period=0.0, history_length=1,
            filter_prim_paths_expr=filt))


#: (sway) the run's settings, read by place(): nominal radii, per-env radius scales, stiffness / damping ranges
SWAY_CFG: dict = {}


def _add_sway(scene_cfg, r_low, r_top, friction, sway):
    """sway: k_base, k_kink (Nm/rad, nominal), zeta; optional scales (one radius factor per env: each env
    spawns its own trunk -- colliders cannot be resized once the simulation runs, and each env keeps one tree
    for the whole bench), k_range (stiffness factor, log-uniform per TREE), zeta_range (per tree), usd_dir."""
    import os
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg

    usd_dir = sway.get("usd_dir") or os.path.join(os.path.dirname(__file__), "..", "assets", "generated")
    os.makedirs(usd_dir, exist_ok=True)
    scales = [float(x) for x in (sway.get("scales") or [1.0])]
    kinks = [float(x) for x in (sway.get("kinks") or [0.7])]
    n = max(len(scales), len(kinks))
    scales = [scales[i % len(scales)] for i in range(n)]
    kinks = [kinks[i % len(kinks)] for i in range(n)]
    paths = []
    for sc, kz in zip(scales, kinks):
        path = os.path.abspath(os.path.join(
            usd_dir, f"trunk_sway_g_{10000 * r_low * sc:.0f}_{10000 * r_top * sc:.0f}_{1000 * kz:.0f}.usda"))
        if not os.path.exists(path):
            write_sway_usd(path, r_low * sc, r_top * sc, friction, kz)
        paths.append(path)
    _, _, i_all, i_up = sway_inertia(r_low, r_top, sum(kinks) / len(kinks))
    kb, kk, z = float(sway["k_base"]), float(sway["k_kink"]), float(sway.get("zeta", 0.3))
    cb, ck = 2 * z * math.sqrt(kb * i_all), 2 * z * math.sqrt(kk * i_up)
    SWAY_CFG.update(r_low=r_low, r_top=r_top, scales=scales, kinks=kinks, k_base=kb, k_kink=kk, zeta=z,
                    k_range=tuple(sway.get("k_range") or (1.0, 1.0)),
                    zeta_range=tuple(sway.get("zeta_range") or (z, z)))
    print(f"[trunk sway] nominal: base k {kb:.0f} Nm/rad ({math.sqrt(kb / i_all) / 6.283:.1f} Hz), kink k {kk:.0f} "
          f"({math.sqrt(kk / i_up) / 6.283:.1f} Hz); per tree x{SWAY_CFG['k_range']} stiffness, zeta "
          f"{SWAY_CFG['zeta_range']}; radius scales {[round(x, 2) for x in scales]}, kinks {[round(x, 2) for x in kinks]}")
    usd_cfg = dict(activate_contact_sensors=True,
                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
                   articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                       enabled_self_collisions=False, solver_position_iteration_count=8,
                       solver_velocity_iteration_count=1))
    spawn = (sim_utils.UsdFileCfg(usd_path=paths[0], **usd_cfg) if len(paths) == 1 else
             sim_utils.MultiUsdFileCfg(usd_path=paths, random_choice=False, **usd_cfg))    # env i <- paths[i]
    scene_cfg.trunk_sway = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/TrunkSway",
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(3.0, 3.0, -3.0), joint_pos={".*": 0.0}),
        actuators={
            "base": ImplicitActuatorCfg(joint_names_expr=["j_b.*"], stiffness=kb, damping=cb, effort_limit_sim=1e4),
            "kink": ImplicitActuatorCfg(joint_names_expr=["j_k.*"], stiffness=kk, damping=ck, effort_limit_sim=1e4),
        },
    )

    filt = ["{ENV_REGEX_NS}/Robot/" + n for n in LINKS] + ["{ENV_REGEX_NS}/Apple"]
    for sname, prim in ((SENSOR_LOW, "TrunkSway/low"), (SENSOR_TOP, "TrunkSway/top")):
        setattr(scene_cfg, sname, ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/" + prim, update_period=0.0, history_length=1,
            filter_prim_paths_expr=filt))


def _kink_angles(u: torch.Tensor) -> torch.Tensor:
    """[M, 2] (j_kx, j_ky) that turn the top link's +z onto u (unit, [M, 3]):
    Rx(a) Ry(b) z = (sin b, -sin a cos b, cos a cos b)."""
    b = torch.asin(u[:, 0].clamp(-1.0, 1.0))
    a = torch.atan2(-u[:, 1], u[:, 2])
    return torch.stack([a, b], dim=-1)


def _quat_xy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) of Rx(a) Ry(b)."""
    qa = torch.stack([torch.cos(a / 2), torch.sin(a / 2), torch.zeros_like(a), torch.zeros_like(a)], -1)
    qb = torch.stack([torch.cos(b / 2), torch.zeros_like(b), torch.sin(b / 2), torch.zeros_like(b)], -1)
    from isaaclab.utils.math import quat_mul
    return quat_mul(qa, qb)


def _hide_visual_trunk(env, ids) -> None:
    import omni.usd
    from pxr import UsdGeom
    stage = omni.usd.get_context().get_stage()
    for i in ids:
        for name in ("TreeTrunk", "TreeTrunkTop"):
            p = stage.GetPrimAtPath(f"/World/envs/env_{int(i)}/{name}")
            if p.IsValid():
                UsdGeom.Imageable(p).MakeInvisible()


class _Sway:
    """Per-env rest poses of the trunk links (world) + body indices."""

    def __init__(self, env):
        art = env.scene[SWAY_NAME]
        N, dev = env.num_envs, env.device
        self.i_low = art.body_names.index("low")
        self.i_top = art.body_names.index("top")
        self.j_k = art.find_joints(["j_kx", "j_ky"], preserve_order=True)[0]
        self.j_b = art.find_joints(["j_bx", "j_by"], preserve_order=True)[0]
        sc = SWAY_CFG.get("scales") or [1.0]
        self.scale = torch.tensor([sc[i % len(sc)] for i in range(N)], device=dev)   # this env's radius factor
        kz = SWAY_CFG.get("kinks") or [0.7]
        self.H = torch.tensor([kz[i % len(kz)] for i in range(N)], device=dev)       # this env's kink height
        self.k = torch.zeros(N, 2, device=dev)               # this tree's (base, kink) stiffness, Nm/rad
        self.zeta = torch.zeros(N, device=dev)
        self.p_low = torch.zeros(N, 3, device=dev)
        self.q_low = torch.zeros(N, 4, device=dev)
        self.q_low[:, 0] = 1.0
        self.p_top = torch.zeros(N, 3, device=dev)
        self.q_top = self.q_low.clone()
        self.kink_w = torch.full((N,), 1e3, device=dev)
        self.peak_deflect = torch.zeros(N, device=dev)       # m, largest top-link displacement at the hand's height


def _place_sway(env, ids, base, kink, lean, origin):
    from isaaclab.utils.math import quat_apply
    art = env.scene[SWAY_NAME]
    S = getattr(env, "_sway", None)
    if S is None:
        S = env._sway = _Sway(env)
        env._tree_pre_apply = lambda: pre_apply(env)
    M = len(ids)
    dev = env.device
    H = S.H[ids]                                          # this env's built kink height
    bad = (H - kink).abs() > 0.005
    if bool(bad.any()):
        print(f"[trunk sway] WARNING: tree kink != built trunk kink in envs {ids[bad].tolist()}: "
              f"{kink[bad].tolist()} vs {H[bad].tolist()}")
    hinge = torch.cat([base, torch.zeros_like(kink).unsqueeze(-1)], dim=-1) + origin
    one = torch.ones(M, 1, device=dev)
    u = torch.cat([lean, one], dim=-1)
    u = u / u.norm(dim=-1, keepdim=True)
    ang = _kink_angles(u)
    q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(M, 4)
    art.write_root_pose_to_sim(torch.cat([hinge, q_id], dim=-1), env_ids=ids)
    art.write_root_velocity_to_sim(torch.zeros(M, 6, device=dev), env_ids=ids)
    jp = torch.zeros(M, art.num_joints, device=dev)
    jp[:, S.j_k] = ang
    art.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=ids)
    full = art.data.joint_pos_target.clone()
    full[ids] = jp
    art.set_joint_position_target(full)
    S.p_low[ids] = hinge
    S.q_low[ids] = q_id
    S.p_top[ids] = hinge + H.unsqueeze(-1) * torch.tensor([0.0, 0.0, 1.0], device=dev)
    S.q_top[ids] = _quat_xy(ang[:, 0], ang[:, 1])
    S.kink_w[ids] = hinge[:, 2] + H
    S.peak_deflect[ids] = 0.0
    # this tree's stiffness (log-uniform factor) and damping ratio; damping from this env's trunk inertia
    C = SWAY_CFG
    lo, hi = C["k_range"]
    fk = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(M, 2, device=dev))
    zl, zh = C["zeta_range"]
    zt = zl + (zh - zl) * torch.rand(M, device=dev)
    sc = S.scale[ids]
    kb = C["k_base"] * fk[:, 0]
    kk = C["k_kink"] * fk[:, 1]
    ia = torch.tensor([sway_inertia(C["r_low"] * float(x), C["r_top"] * float(x), float(h))[2] for x, h in zip(sc, H)], device=dev)
    iu = torch.tensor([sway_inertia(C["r_low"] * float(x), C["r_top"] * float(x), float(h))[3] for x, h in zip(sc, H)], device=dev)
    S.k[ids] = torch.stack([kb, kk], -1)
    S.zeta[ids] = zt
    stiff = torch.zeros(M, art.num_joints, device=dev)
    damp = torch.zeros_like(stiff)
    stiff[:, S.j_b] = kb.unsqueeze(-1)
    stiff[:, S.j_k] = kk.unsqueeze(-1)
    damp[:, S.j_b] = (2 * zt * torch.sqrt(kb * ia)).unsqueeze(-1)
    damp[:, S.j_k] = (2 * zt * torch.sqrt(kk * iu)).unsqueeze(-1)
    art.write_joint_stiffness_to_sim(stiff, env_ids=ids)
    art.write_joint_damping_to_sim(damp, env_ids=ids)
    _hide_visual_trunk(env, ids.tolist())


def pre_apply(env) -> None:
    """Every physics substep, before the stems' wrenches: the hanging apples'
    pivots follow their trunk link; the rod forces of the last substep go back
    into the trunk at the pivots."""
    from isaaclab.utils.math import quat_apply, quat_conjugate
    S = env._sway
    T = getattr(env, "_tree", None)
    if T is None:
        return
    art = env.scene[SWAY_NAME]
    pw, qw = art.data.body_link_pos_w, art.data.body_link_quat_w
    pl, ql, pt, qt = pw[:, S.i_low], qw[:, S.i_low], pw[:, S.i_top], qw[:, S.i_top]
    N = env.num_envs
    F = torch.zeros(N, 2, 3, device=env.device)
    Tq = torch.zeros_like(F)
    for stem in [T.target_stem] + list(T.stems[1:]):
        if stem is None or not hasattr(stem, "pivot0"):
            continue
        on = stem.active & ~stem.broken & stem.pend
        if not bool(on.any()):
            continue
        top = (stem.pivot0[:, 2] > S.kink_w).unsqueeze(-1)
        p_r = torch.where(top, S.p_top, S.p_low)
        q_r = torch.where(top, S.q_top, S.q_low)
        p_n = torch.where(top, pt, pl)
        q_n = torch.where(top, qt, ql)
        loc = quat_apply(quat_conjugate(q_r), stem.pivot0 - p_r)
        new = p_n + quat_apply(q_n, loc)
        stem.pivot = torch.where(on.unsqueeze(-1), new, stem.pivot)
        f = -stem.f_applied * on.unsqueeze(-1).float()              # on the trunk, at the pivot
        tq = torch.cross(new - p_n, f, dim=-1)
        F[:, 0] += torch.where(top, 0.0, f)
        F[:, 1] += torch.where(top, f, 0.0)
        Tq[:, 0] += torch.where(top, 0.0, tq)
        Tq[:, 1] += torch.where(top, tq, 0.0)
    art.instantaneous_wrench_composer.add_forces_and_torques(
        forces=F, torques=Tq, body_ids=torch.tensor([S.i_low, S.i_top], device=env.device), is_global=True)
    # how far the trunk moved (top link, 0.3 m above the kink)
    probe = torch.tensor([0.0, 0.0, 0.3], device=env.device).expand(N, 3)
    d = (pt + quat_apply(qt, probe)) - (S.p_top + quat_apply(S.q_top, probe))
    S.peak_deflect = torch.maximum(S.peak_deflect, d.norm(dim=-1))


def _quat_z_to(u: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) rotating +z onto the unit vectors u [M, 3]."""
    z = torch.zeros_like(u)
    z[:, 2] = 1.0
    axis = torch.cross(z, u, dim=-1)
    s = axis.norm(dim=-1, keepdim=True)
    ang = torch.atan2(s, u[:, 2:3])
    axis = torch.where(s > 1e-9, axis / s.clamp(min=1e-9), torch.tensor([1.0, 0.0, 0.0], device=u.device))
    return torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], dim=-1)


def place(env: "ManagerBasedRLEnv", env_ids: torch.Tensor | None = None) -> None:
    """mode="reset" event, AFTER the tree event: both capsules onto this
    env's trunk axis (apple_tree._TreeState)."""
    T = getattr(env, "_tree", None)
    if T is None:
        return
    dev = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=dev)
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    origin = env.scene.env_origins[ids]
    base = T.trunk[ids]                                   # [M, 2] env-local
    kink = T.trunk_kink[ids].clamp(max=50.0)              # trees without a kink: 1e3 -> one tall segment
    lean = T.trunk_lean[ids]
    if SWAY_NAME in env.scene.keys():
        _place_sway(env, ids, base, kink, lean, origin)
        return
    M = len(ids)
    one = torch.ones(M, 1, device=dev)
    # lower: vertical, top at the kink
    p_lo = torch.cat([base, (kink - L_LOW / 2).unsqueeze(-1)], dim=-1) + origin
    q_lo = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(M, 4)
    # upper: from the kink along the lean
    u = torch.cat([lean, one], dim=-1)
    u = u / u.norm(dim=-1, keepdim=True)
    k_pt = torch.cat([base, kink.unsqueeze(-1)], dim=-1)
    p_up = k_pt + u * (L_TOP / 2) + origin
    q_up = _quat_z_to(u)
    env.scene[LOW_NAME].write_root_pose_to_sim(torch.cat([p_lo, q_lo], dim=-1), env_ids=ids)
    env.scene[TOP_NAME].write_root_pose_to_sim(torch.cat([p_up, q_up], dim=-1), env_ids=ids)
    zeros = torch.zeros(M, 6, device=dev)
    env.scene[LOW_NAME].write_root_velocity_to_sim(zeros, env_ids=ids)
    env.scene[TOP_NAME].write_root_velocity_to_sim(zeros, env_ids=ids)


def link_forces(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """[N, len(FILTERS)] |force| between the trunk (both capsules) and each
    robot link (last column: the target apple), N."""
    f = 0.0
    for s in (SENSOR_LOW, SENSOR_TOP):
        if s not in env.scene.keys():
            continue
        fm = env.scene[s].data.force_matrix_w            # [N, 1, F, 3]
        f = f + fm[:, 0].norm(dim=-1)
    return f


def link_pad_forces(env: "ManagerBasedRLEnv", robot) -> torch.Tensor:
    """[N, 9] what the trunk adds to each taxel (tactile_layout.TAXELS order): |force| x the pad-face weight of the
    direction from the link to the trunk (a real pad cannot tell the bark from the fruit)."""
    import scripts.tactile_layout as tl
    from isaaclab.utils.math import quat_apply
    from .contact_geometry import PAD_NORMAL_LOCAL, TACTILE_CUT_DEG_DEFAULT, TACTILE_FULL_DEG_DEFAULT, pad_face_weight
    links = [t.link_name for t in tl.TAXELS]
    cols = [LINKS.index(n) for n in links]
    ids = [robot.data.body_names.index(n) for n in links]
    nl = torch.tensor([PAD_NORMAL_LOCAL[n] for n in links], device=env.device, dtype=torch.float32)
    nl = nl / nl.norm(dim=-1, keepdim=True)
    q = robot.data.body_quat_w[:, ids]
    nw = quat_apply(q.reshape(-1, 4), nl.expand(q.shape[0], -1, 3).reshape(-1, 3)).view(q.shape[0], -1, 3)
    out = 0.0
    for s in (SENSOR_LOW, SENSOR_TOP):
        if s not in env.scene.keys():
            continue
        f = env.scene[s].data.force_matrix_w[:, 0, cols]     # on the trunk by the link: points link -> trunk
        m = f.norm(dim=-1)
        cos = (f * nw).sum(-1) / m.clamp(min=1e-6)
        out = out + m * pad_face_weight(cos, getattr(env, "_tactile_full_deg", TACTILE_FULL_DEG_DEFAULT),
                                        getattr(env, "_tactile_cut_deg", TACTILE_CUT_DEG_DEFAULT))
    return out


def trunk_distance(env: "ManagerBasedRLEnv", points_w: torch.Tensor) -> torch.Tensor:
    """[N, P] distance from world points [N, P, 3] to the trunk SURFACE
    (both capsules; negative = inside). For debugging / reports."""
    out = None
    for name, L in ((LOW_NAME, L_LOW), (TOP_NAME, L_TOP)):
        obj = env.scene[name]
        r = float(obj.cfg.spawn.radius)
        p, q = obj.data.root_pos_w, obj.data.root_quat_w
        from isaaclab.utils.math import quat_apply
        ax = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=p.device).expand_as(p))
        rel = points_w - p.unsqueeze(1)
        t = (rel * ax.unsqueeze(1)).sum(-1).clamp(-L / 2, L / 2)
        d = (rel - t.unsqueeze(-1) * ax.unsqueeze(1)).norm(dim=-1) - r
        out = d if out is None else torch.minimum(out, d)
    return out


def angle_deg(a: float) -> float:
    return math.degrees(a)


def axis_point(env, i: int, z: float) -> torch.Tensor:
    """World point [3] on env i's trunk axis at height z: from the swaying links' CURRENT poses (sway), else
    the tree's rest geometry (apple_tree._TreeState trunk / kink / lean)."""
    from isaaclab.utils.math import quat_apply
    S = getattr(env, "_sway", None)
    if S is not None:
        art = env.scene[SWAY_NAME]
        top = z > float(S.kink_w[i])
        k = S.i_top if top else S.i_low
        p = art.data.body_link_pos_w[i, k]
        a = quat_apply(art.data.body_link_quat_w[i, k].view(1, 4), torch.tensor([[0.0, 0.0, 1.0]], device=p.device))[0]
        t = (z - float(p[2])) / max(float(a[2]), 1e-3)
        return p + t * a
    T = env._tree
    o = env.scene.env_origins[i]
    base = T.trunk[i]
    kink = float(T.trunk_kink[i])
    out = torch.zeros(3, device=o.device)
    out[:2] = base + (T.trunk_lean[i] * max(z - kink, 0.0))
    out[2] = z
    return out + o * torch.tensor([1.0, 1.0, 0.0], device=o.device)


def trunk_out(env, i: int, a: torch.Tensor) -> torch.Tensor:
    """Unit horizontal vector [3] from env i's trunk axis to the world point a (the apple)."""
    d = a - axis_point(env, i, float(a[2]))
    d = d.clone()
    d[2] = 0.0
    return d / d.norm().clamp(min=1e-6)
