"""CPU check: the Unitree walker keeps the G1 standing in MuJoCo for 20 s (arms held), then walks 0.3 m/s for 5 s."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco, numpy as np
import scene, loco_np
spec, m = scene.build()
d = mujoco.MjData(m)
scene.reset_stand(m, d)
names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
L = loco_np.UnitreeLocoNP(names, 1)
act_of = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
tgt = d.qpos[7:].copy()[None]
leg_act = [act_of[n] for n in loco_np.LEGS]
print("nq", m.nq, "nu", m.nu, "ngeom", m.ngeom)
t0 = time.time()
for k in range(int(25 / 0.02)):
    if k == int(20 / 0.02):
        L.cmd[0, 0] = 0.3
    q = d.qpos[7:][None]; dq = d.qvel[6:][None]
    lt = L.step(d.qpos[3:7][None], d.qvel[3:6][None], q, dq, tgt)
    d.ctrl[leg_act] = lt[0]
    for _ in range(4):
        mujoco.mj_step(m, d)
    if k % 250 == 0:
        print(f"t {k*0.02:5.1f} z {d.qpos[2]:.3f} xy {d.qpos[0]:+.3f} {d.qpos[1]:+.3f}")
print(f"end z {d.qpos[2]:.3f} x {d.qpos[0]:+.3f}; wall {time.time()-t0:.1f}s")
