"""Ejecutar con el python de env_isaaclab: guarda figuras/curvas_v5_v6_v65.json desde los registros de TensorBoard."""
import json, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../../../logs/rsl_rl/"; o = {}
for n, r in (("v5", "apple_arm_pose_v5/2026-11-13_05-14-18"), ("v6", "apple_arm_pose_v6/2026-12-14_07-57-31_v6"), ("v6.5", "apple_arm_pose_v65/2026-12-23_06-41-32_v65")):
    e = EA(R + r, size_guidance={"scalars": 0}); e.Reload(); o[n] = {}
    for k, t in (("reached_share", "Curriculum/metrics/reached_share"), ("swept_share", "Curriculum/fruit/swept_share")): o[n][k] = [round(s.value, 4) for s in e.Scalars(t)]
    print(n, {k: (len(v), v[-1]) for k, v in o[n].items()})
json.dump(o, open(H + "/figuras/curvas_v5_v6_v65.json", "w"))
