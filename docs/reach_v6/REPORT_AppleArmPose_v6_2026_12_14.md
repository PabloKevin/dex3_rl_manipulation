# AppleArmPose-v6: camera-aware reach, simulation only (2026-12-14)

Status: **SIM ONLY.** Nothing here ran on the robot, and the robot stack (`sim2real/`, onboard runner, toys) is unchanged.
Not committed.

## 1. What v6 is

A reach policy (7 arm joint targets) fine-tuned from AppleArmPose-v5. It is meant to approach the apple without hiding
it from the head camera (D435i) and without pushing other apples.

| | v5 | v6 |
|---|---|---|
| Inputs | 37 | **34** |
| Removed | — | waist yaw, fruit flag, via flag |
| Kept | arm q − default (7), arm dq (7), goal − pocket (3), goal − shoulder (3) (torso frame), palm normal (3), finger direction (3), finger_on (1), previous action (7) | same |
| Goals | fruit / via / plain | **every goal is a stop goal with the fruit keep-out** |

Why the inputs could go:
- **Waist yaw:** every goal and pocket input is already in the torso frame, so the yaw added no information the policy needed.
- **Fruit flag:** the flag was 1 on every stop goal.
- **Via flag:** pass-through goals were dropped.

New reward terms (training only, nothing new on the observation side):
- **Hidden goal** (weight −2): the visible share of the apple comes from 12 rays from the camera to the apple's
  hemisphere, tested against the robot's collision spheres and the neighbour apples.
  - The penalty is (0.5 − visible) / 0.5, clamped to 0..1, so it is zero when half or more of the apple is visible.
    Partial occlusion costs nothing.
  - It only applies when the goal is in the camera's view, and is switched off within 4 cm of the goal, where the
    fingers must cover the fruit.
- **Neighbour push** (weight −3): 0–4 virtual neighbour apples (radius 3.2–4.8 cm, 1–8 cm gaps) per goal.
  - The penalty counts how deep the hand or arm spheres go into a neighbour, beyond a 5 mm dead band.
  - Neighbours are never placed in the approach corridor, on the arm, or where the hand must sit at the goal, so every
    neighbour can be avoided.
- Half of the training goals are drawn from library poses whose pocket is in the camera's view (`view_prob` 0.5),
  because otherwise only 4.7% of goals were in view and the visibility term almost never applied.

Tactile inputs were left out of the reach on purpose (design decision); touch belongs to the grasp policy.

Code:
- `envs/apple_arm_pose_v6_env_cfg.py`, `envs/mdp/arm_pose_visible.py` (visibility, neighbours, penalties, metrics),
  `tests/visible_fraction_check.py` (8 geometric cases, all pass).
- Changes in `arm_pose.py` (`goal_view` set, `view_prob`) and `arm_pose_fruit.py` (`all_stop`).
- Registered as `AppleArmPose-v6`, `AppleArmPose-Play-v6` and `AppleArmPose-Play-v6-v5obs`.

## 2. Training

- Warm start from v5 model_1399 (`scripts/warmstart_v6_from_v5.py`). The dropped input columns were folded into the
  first-layer bias at the values v6 always has (via 0, fruit 1, waist 0), so the warm-start network computes exactly what
  v5 computed on those goals (verified).
- Run `logs/rsl_rl/apple_arm_pose_v6/2026-12-14_07-57-31_v6`: 1400 iterations, 4096 envs, about 80 min on the laptop
  (RTX 4060). Export in `.../exported/policy.pt` and `.onnx`.
- An earlier run was stopped at iteration 300 because the neighbour-hit share stayed at 0.50: many neighbours sat where
  the fingers must be at the goal, so no motion could avoid them. Neighbours were then kept out of the hand's final
  position, and the run was kept as `..._v6_aborted_it300_unavoidable_neighbours`.

Training statistics (stochastic policy, v6 goal stream), iteration 1399:

| metric | value |
|---|---|
| goals reached | 0.75 (v5 training: 0.74–0.78) |
| fruit swept > 2 cm | 0.39 (v5: ~0.4) |
| apple ≥ 50% visible, approach in view | 0.90 |
| goals with a neighbour hit | 0.19 (0.28 at iteration 50) |
| collision episodes | 0.045 |
| hold in tolerance | 0.93 |
| hold speed | 3.6 cm/s (v5: ~5 cm/s) |

## 3. Reach-only evaluation, same goal stream for both policies

Evaluation: `scripts/eval_arm_pose_policy.py --task AppleArmPose-Play-v6`, 512 envs, 90 s, seed 7, deterministic
actions. v5 gets its own 37 inputs on the same goals (via 0, fruit 1, waist yaw).

| | v6 | v5 |
|---|---|---|
| reached | **46.8%** | 42.2% |
| timeout error | 1.5 cm | 1.6 cm |
| hold in tolerance | 63% | 62% |
| collision ends | **1.9%** | 2.7% |
| fruit swept | **0.253** | 0.295 |
| apple ≥ 50% visible (goals in view) | **0.942** | 0.918 |
| neighbour hits | **0.154** | 0.409 |

v6 is better than v5 on every measure here. The largest gain is neighbour avoidance: **2.7× fewer** neighbour hits. The
absolute reach shares are lower than in training for both policies because of how this evaluation counts (it averages
over 90 s).

## 4. Aim map

`scripts/build_aim_map.py --policy <v6 export> --out envs/assets/aim_map_v6.pt` (12 min, 81,920 rollouts on the same goals
as v5's map):

| | v6 | v5 |
|---|---|---|
| success | 0.321 | 0.324 |
| fruit swept | 0.127 | 0.149 |
| body overlap | 0.107 | 0.121 |
| success, apples 30–40 cm below the shoulder | 0.140 | 0.092 |
| fit: held-out AUC | 0.986 | 0.989 |
| fit: Brier | 0.044 | 0.039 |

The numpy port check (`sim2real/aim_map.py --check`) gives the same choice as torch on 300 of 300 random apples.

## 5. Harvest bench (80 trees)

Bench: `play_harvest_robot.py`, seeds 11–15 × 16 trees, scripted grasp, `--stage none --detach_path monotone
--track 1`, each policy with its own aim map. Both runs are deterministic: re-running gives identical outcomes.

| | v5 + aim_map_v5 | v6 + aim_map_v6 | v6 + aim_map_v6, tilts −30/−15 only |
|---|---|---|---|
| deposited | 49/80 (61%) | **49/80 (61%)** | 46/80 (58%) |
| reach misses (hand > 5 cm from the goal) | 6 | 6 | 8 |
| grasp / detach / carry failures | 25 | 25 | 26 |
| approach time, median / p90 | 2.5 / 5.1 s | 2.5 / 5.1 s | — |
| apple displacement before the grasp, median / p90 | 1.5 / 4.5 cm | 1.7 / 7.0 cm | — |
| camera frames during the approach: detected | 54% | 37% | 42% |
| camera frames during the approach: apple covered by arm/hand | 32% | 54% | 46% |
| apples covered ≥ half of their approach | 25 | 47 | 38 |

Findings:

1. **No harvest gain.** The totals are identical, but 30 of the 80 apples flip outcome between the two runs. 25 of the 31
   failures are in the scripted grasp, detach and carry, which v6 does not change. The bench trees also keep neighbours
   at least 6 cm away, so v6's neighbour avoidance is hardly tested there.
2. **The bench sees more occlusion with v6, not less.**
   - When both aim maps choose the same approach (21 apples), occlusion is about the same (0.31 vs 0.34). When they
     choose differently (59 apples) it is 0.26 vs 0.53.
   - So the cause is **which approach direction the v6 aim map picks**: mostly palm tilt 0°, while v5's map picked −15°
     or −30°. The aim map maximises reach success only; it knows nothing about the camera.
   - Limiting the tilts to −30°/−15° does not fix it (0.46). Low apples (62 of 80, more than 20 cm below the shoulder)
     are covered in about half the frames whatever the approach; high apples almost never.
   - With the head camera above, an arm reaching down and forward to a low apple sits on the camera ray for most of the
     approach.
3. The occlusion count is the bench tracker's own model: the camera's centre ray to the apple is blocked by arm links or
   fingertips. It is coarser than the 12-ray visible share used in training, and it counts the last 4 cm of the
   approach, where the training penalty is off on purpose. The two measures are not the same, but both say the head
   camera loses low apples behind the arm.

## 6. Conclusions for the thesis

- v6 meets the reach-level goals. With 3 fewer inputs it reaches as well as v5, avoids neighbour apples 2.7× better,
  sweeps the target less, holds more quietly, and keeps the apple slightly more visible on in-view approaches.
- In the full harvest bench it is a draw with v5 (61%). Harvest success is now limited by the grasp/detach/carry stage,
  not by the reach.
- **Occlusion limit:** for apples below the shoulder, a head-mounted camera cannot see the apple during much of the
  approach, whatever the reach policy. This is a measured result, and it supports the wrist / external camera that was
  left as future work.

## 7. Possible next steps (not done)

- An occlusion-aware aim map: record the camera occlusion during `build_aim_map` rollouts, fit a second head, and score =
  Q − λ·occlusion. Expected effect: modest, since the tilt test shows little room for low apples.
- Work on the grasp/detach/carry stage, where 25 of 31 failures are.
- A bench with tighter clusters (`--apple_gap` below 0.06) to test neighbour avoidance in the harvest.

## Files

| what | where |
|---|---|
| training run | `logs/rsl_rl/apple_arm_pose_v6/2026-12-14_07-57-31_v6` (export in `exported/`) |
| warm start | `logs/rsl_rl/apple_arm_pose_v6/warmstart_v5/model_0.pt` |
| aim map | `envs/assets/aim_map_v6.pt`, `aim_map_v6.npz`, `aim_map_v6_rollouts.npz` |
| bench CSVs/logs | `logs/harvest_v6/H2_v6_aim*`, `D2_v5_aim*` (v5 re-run, same outcomes as `logs/harvest_v5/D_v5_aim*`), `I_v6_aim_tiltdown*`, `H_v6_aim*` (first v6 run, no camera columns) |

Bench script changes (`scripts/play_harvest_robot.py`, defaults unchanged):
- `--arm_layout v6`;
- `--aim_tilts`;
- CSV columns `appr_frames/det/occl/out` (camera-tracker frames during the approach).
