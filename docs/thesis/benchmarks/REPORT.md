# Overnight 2026-12-23: reach v6.5 / v7 on the staked hanging-apple tree, against the original IK control

> **Current benchmark (2026-12-27): section 19, 180/240 = 75.0% in Isaac.** Section 1 below is the 2026-12-23 result. Index of current and superseded numbers: `docs/thesis/BENCHMARKS.md`.

Tree for every bench: the staked tree, apples hanging on the trunk by the peduncle. Trunk radius ×0.8–1.2 per env,
stiffness ×0.5–2 and damping 0.2–0.5 per tree, 2–3 apples, self-collision on, one try per tree, 60 s
(75 s with walking). The trees are identical across controls (same seed + env = same tree), so the tables below
also give **paired** comparisons.

## 1. Headline

**Final, 160 trees (seeds 11–20), fixed base:**

| control | trees | deposited | 95% CI |
|---|---:|---:|---|
| **Hybrid: reach v6.5 + aim map v6.5** (scripted grasp) | 160 | **116 (72.5%)** | 65–79% |
| **Original control (g1_fruits_picker IK)**, same grasp | 160 | **77 (48.1%)** | 41–56% |

Paired on the same 160 trees: the hybrid harvested 58 trees the IK did not, and the IK 19 trees the hybrid did not.
McNemar **p < 0.001**.

**Development benches, 80 trees (seeds 11–15):**

| control (fixed base unless noted) | trees | deposited | 95% CI |
|---|---:|---:|---|
| Hybrid v6.5 | 80 | 57 (71%) | 60–80% |
| Hybrid v6.5 **with walking** (Unitree walker) | 80 | 57 (71%) | 60–80% |
| Hybrid v6.5, no palm push-in (grasp variant) | 80 | 57 (71%) | 60–80% |
| Hybrid with the OLD reach v6 + aim map v6 | 80 | 47 (59%) | 48–69% |
| IK, palm contact calibrated to our pocket | 80 | 38 (48%) | 37–58% |
| IK, picker's default palm contact | 80 | 38 (48%) | 37–58% |

Hybrid v6.5 against v6 on the same trees: 19 vs 9, p = 0.087. The two IK palm settings fail in different ways but
end at the same rate. Defaults: only 3 skips but more grasp losses. Calibrated: 16 skips.

**The 82% goal was NOT reached on this tree.** The old 82.2% was the old tree: apples on short branches, no
trunk contact, walking plus limp start. On this new tree the same old reach v6 gets 59%. Most of what the hybrid
still loses is in the scripted grasp / twist / detach / carry, which both controls share (section 4).
I stopped there rather than keep retraining. Two reach retrains (v7, v7b) did not change trunk behaviour, and two
grasp rounds (grip_kp, push-in) did not change the success rate.

## 2. What was trained

* **v6.5** (`logs/rsl_rl/apple_arm_pose_v65/2026-12-23_06-41-32_v65`, warm start from v6 model_1399, 800 it).
  Same 34 inputs as v6, plus a virtual trunk capsule next to every goal fruit: radius ×0.8–1.2 of the 3 / 1.5 cm
  trunk, lean up to 15°, never on the palm side, always clear of the arm at goal assignment. Trunk push penalty
  −3, like the neighbour keep-out.
* **v7**: v6.5 plus 3 trunk inputs (bearing cos/sin in the torso frame, plus a known flag). The inputs model a
  realistic detector: ±25° noise, 7% mirrored, 25% unknown, measured once per goal. Fine-tuned from v6.5 with
  zero input columns.
* **v7b**: v7 with the trunk penalty ×4.
* **Result for the trunk input: not used.** First-layer column norms of the trunk inputs are 0.017 (v7) and
  0.02 (v7b), against 2.1 for the other inputs. The trunk-hit share stayed at 0.52–0.59 in every run (v6.5, v7,
  v7b, and v6 before training). In training, knowing the side of the trunk did not let the policy avoid it. The
  contacts sit at the goal pose, where the hand wraps an apple that touches the trunk. Following your rule, the
  trunk input is dropped: **v6.5 is the reach.** v7 / v7b were not benched, because their policies are v6.5 in
  all but name.
* **Aim map v6.5** (`envs/assets/aim_map_v65.pt`): 122k rollouts, AUC 0.99. Success here also needs the trunk
  penetration under 1 cm. The map has an optional trunk-bearing input (beta); the bench passes the noisy bearing,
  or averages over bearings when the bearing is unknown.

## 3. The IK baseline (the original control)

The picker's own **tree** path, as the SM runs it: `grasp_policy.top_grasps(TreeReachPolicy)`. That is a
horizontal palm-first reach with free roll, the "level" approach variants (el/az), waist yaw up to ±45° and
neighbour clearance. Then `grasp_planner.descent_q_waypoints`: standoff 9 cm → fruit, with the roll free until
contact. The body check runs on the joint path. Up to 3 candidates, like the SM's verify attempts. All of this is
served by `scripts/robot_moves_server.py` op `grasp_plan` (robot python, unmodified picker code). The plan is
played as joint paths, and the return retraces the descent (the picker's LIFT).

Kept the same for both controls: perception (`--perceived_apple`), the scripted grasp / twist / detach, and the
deposit leg (arm-pose policy). Only the reach differs.

Two adaptations so the baseline is not handicapped by the sim:
1. **Palm contact calibrated to our grasp pocket** (`APPLE_PICKER_PALM_CONTACT_X_M=0.073`,
   `APPLE_PICKER_PALM_SURFACE_M=0.017`). With the picker defaults, the fruit lands 2.2 cm off the pocket that
   the scripted grasp expects.
2. **Gravity sag.** The sim PD arm stops 0.03–0.09 rad short of an IK plan. The RL policy corrects this
   closed-loop; the robot's arm daemon corrects it with gravity compensation. The IK mode therefore moves its
   target until the joints are within 0.02 rad of the plan (at most 1 s). Before this fix the IK reach missed by
   4–7 cm on elevated approaches.

Where the IK loses (80 trees):
* 16 skipped: no reachable tree pose / no IK along the descent. The shoulder roll limit is 3°.
* 15 closed on nothing.
* The apple is pushed more than 2 cm on the approach in 25 of 64 attempts, against 5 of 80 for v6.5.
* Trunk contact over 5 N during the reach in 10 of 64 attempts, against 2 of 80 for v6.5.
* Reach time median 7.9 s vs 5.9 s.
* Reach accuracy itself is the same (median 1.4 vs 1.5 cm).

## 4. Where the hybrid loses (v6.5, 80 trees): mostly the shared scripted grasp

slip in twist/detach 8 · empty close 7 · dropped in transport 4 · unreachable (Q≈0, reach timeout) 4.

The reach touches the trunk with more than 5 N in only 2 of 80 trees. The trunk contacts happen when the fingers
close (35/80) and in the detach (25/80).

**Grasp tuning:**
* `--grip_kp 3`: 23/32, the same as without it.
* **No palm push-in (`--push_in 0`)**: 57/80, the same rate, but trunk contact over 5 N falls from 54% to 28%
  of trees (in the grasp, 44/96 → 13/80), the fingers gripping the trunk from 10% to 2%, and the time is 6 s
  shorter. On a hanging apple the push-in loosens a good grasp and presses the hand toward the trunk. One logged
  case lost a 13 N grasp this way.
* **Recommendation:** `--push_in 0` on the hanging tree. Equal success, a quarter of the trunk contact, and trunk
  contact was the robot's failure mode. Not made the default (opt-in, your call).

## 5. Walking (hybrid)

`--loco envs/assets/unitree_wholebody_loco.pt --walk 1`. With the v6.5 map the walk thresholds had to be
recalibrated (`--walk_q 0.1 --walk_q_goal 0.5`). The trunk-strict success compresses Q, so the old 0.8 made
every tree step. Result 57/80, the same as fixed base. Walked 3 trees (1 deposited). 4 losses were "done": the
base drifted and the release missed the basket, the known walker issue. Discordant pairs against fixed base were
14/14. At this sample size the benches are chaotic per tree (as on 12-18), so only the totals mean anything.

## 6. Final 160 trees (seeds 11–20)

See the table in section 1. Hybrid failures (44): slip in twist/detach 16, empty close 12, dropped in transport 11,
unreachable 4, other 1. IK failures (83): empty close 33, skipped (no plan) 28, slip 11, dropped 11.
Trunk contact over 5 N in 53% (hybrid) vs 62% (IK) of trees. The fingers gripped the trunk in 9% vs 18%.

Fixed during the run: v6.5 seed 20 crashed on an older bug. A zero-length regrasp step sent an empty trajectory to
the robot body check (IndexError in robot_moves_server). The client now sends 2 points, and the seed was rerun.

## 7. The full original system: picker reach + picker grasp (added 2026-12-23 evening)

`--control ik --grasp_style picker`. The picker's own grasp, ported from `apple_picker_config.json` and `apple_picker_sm.py`:
* The approach uses `hand_open_target_right`.
* CLOSE ramps to `hand_close_target_right` at 0.45 rad/s and holds 1.0 s; the fingers keep closing after the hold.
* LIFT retraces the descent waypoints, then goes to READY. There is no twist or detach.

Same 160 trees (seeds 11–20, 16 envs), same palm calibration:

| system | deposited | 95% CI |
|---|---:|---|
| hybrid (v6.5 reach + our grasp) | 116/160 = 72.5% | 65–79% |
| picker IK reach + our grasp | 77/160 = 48.1% | 41–56% |
| **picker IK reach + picker grasp** (the original system) | **10/160 = 6.2%** | 3–11% |

Paired against the hybrid: 7 trees both, 109 only the hybrid, 3 only the picker (McNemar p < 0.001).

Losses:
* 69: nothing in the hand after the pull.
* 48: empty close.
* 28: no IK plan.
* 5: dropped in transport.

Diagnostic trace (seed 11, `--diag`):
* The stem only breaks on the faster move back to READY. A straight pull without a twist needs the full break force, and the apple leaves the hand at that moment, even from a 20–30 N grip (env 13).
* With a 1 s close, often only one finger is on the apple when the lift starts, and the apple slides out while the stem holds (env 12).
* The real robot shows the same closing behaviour (the CLOSE timing note in `apple_picker_sm.py`).

Videos (`logs/v7_work/video/`, 1080p, camera on one env of the 16-env bench run):
* `hybrid_t11e9.mp4` and `ik_t11e9.mp4`: the same tree. The hybrid harvests it. The IK approach pushes the apple 3.6 cm, and the apple slips out during the detach.
* `hybrid_t11e3.mp4`: a hybrid harvest (a slip in the bench; the sim is not fully deterministic).
* `hybrid_walk_slip_t12e13.mp4`: walks 18 cm, re-aims, grasps, then the apple slips during the twist.

## 8. v6.5 bench with the HAU leg policy (g1-leg-policy-, v142_378550) (added 2026-12-23 night)

Integration (opt-in, `--loco <the .npz>`):
* `envs/mdp/leg_policy_loco.py`: a torch port of `OrchardPolicy`. It matches the numpy reference within 1e-5 on random states.
* It uses the policy's leg and waist gains, its q0 standing pose (spawn at 0.80 m), rotor armature, and 4 solver position iterations.
* The waist yaw output is overridden by the harvest chain, as the runtime does with `set_waist`.
* The policy sees the real arm and waist joints, as on the robot.
* Probe: `scripts/legpol_probe.py`.

Bench options used:
* `--loco_hold 2.0`: station keeping between walks, a twist command back to the spot and heading. **It needs base odometry on the robot.**
* `--walk_carry 0`: the arm stays at HOME during a step. With the arm moving to READY mid-step, the robot walked backwards.
* `--walk_v 0.6 0.5 --walk_vmin 0.3`: speeds within the policy's range.
* `--walk_yaw_gain 2`: heading hold during steps; the policy turns while side-stepping.
* `--loco_mask aw` (hide the arm and waist joints from the policy) exists as a diagnostic but is **not used**: after the spawn fix it gave 9/16 vs 7/16 on seed 11, which is noise.
* The policy's own walking is weak in its MuJoCo test as well (`sim2sim ground_pin`):
  * forward 0.5 m/s achieves 0.29;
  * sideways 0.5 achieves vy 0.39 with vx −0.30 and wz 0.29.

**Spawn bug (fixed):** spawning at 0.78 m put the feet into the ground at q0, which kicked the robot up at 2 m/s. The first run was 80/160 with 19 falls, 17 of them in the first 2.3 s. It is kept as `bench/v65_legpol_spawnbug.csv` and is not valid.

Results (160 trees, seeds 11–20, staked hanging tree):

| run | deposited | 95% CI | falls | median base drift |
|---|---:|---|---:|---:|
| fixed base | 116/160 = 72.5% | 65–79% | – | – |
| Unitree walker (80 trees) | 57/80 = 71.2% | 60–80% | 0 | 4.6 cm |
| **HAU leg policy** | **79/160 = 49.4%** | 42–57% | **0** | 4.6 cm |

* Paired against fixed base: 67 trees both, 49 only fixed base, 12 only the leg policy (p < 0.001).
* The leg policy keeps the robot up (no falls; 13/160 trees drift more than 20 cm).
* Most of the loss is in the grasp:
  * 42 empty closes (fixed base 12);
  * 21 slips in the detach.
* Likely cause, not yet verified: the base moves during the close (station-keeping corrections, body sway), so the hand is off the apple when the fingers close.
* Only 4 trees needed a walk at `--walk_q 0.1`, and none of them was deposited.

Video: `logs/v7_work/video/orchard_walk_3episodes.mp4` (139 s, 1080p): orchard backdrop, staked hanging tree, leg policy.
* For the demo, `--demo_reach 0.53 0.60` places the target apple 53–60 cm from the shoulder, just out of reach, so the normal walk rule fires. With bench placement no episode walked (`logs/v7_work/video/orchard_nowalk/`, 5/7 harvested standing).
* Episode 1 (seed 211): a 35 cm side step overshoots to 50 cm, a second step follows, then a miss.
* Episode 2 (seed 212): a 36 cm step lands 0.5 cm off; harvest; walks back with the apple; deposited.
* Episode 3 (seed 213): a 35 cm step lands 1.7 cm off; harvest; walks back; deposited.
* Per-episode clips and logs: `logs/v7_work/video/orchard_walk/`.

## Suggested next steps (not done)

1. `--push_in 0` on the hanging tree (same success, a quarter of the trunk contact).
2. The remaining losses are grasp-side and shared. Most promising: the "slip after the stem breaks in the twist"
   case, where the apple is flung during the pull. It looks like a squeeze-out between the fingers and the trunk.
3. A retry after a miss (the robot does retry). The bench is one try per tree, to stay comparable with the 82%.

## Files

* Bench CSVs / logs: `logs/v7_work/bench/` (`v65` and `ik_cal` = 160 trees; `v6ref`, `v65_loco`, `t1_nopush`, `ik_asis` = 80; `t1_kp3` = 32;
  `ik_cal_try*` are discarded runs from before the IK fixes). Compare: `python3 logs/v7_work/compare.py A.csv B.csv`.
* Bench runner `logs/v7_work/bench.sh NAME "SEEDS" NENV [args]`, watchdog `logs/v7_work/guard.sh`.
* Code (not committed): `envs/mdp/arm_pose_trunk.py`, `envs/apple_arm_pose_v7_env_cfg.py` (v6.5 / v7 / v7b),
  `scripts/build_aim_map_trunk.py`, `scripts/warmstart_add_inputs.py`, `envs/mdp/aim.py` (beta),
  `scripts/play_harvest_robot.py` (`--arm_layout v65|v7`, trunk bearing measurement, `--control ik`,
  `--ik_*`), `scripts/robot_moves_server.py` (ops `grasp_plan`, `fk`), `envs/mdp/grasp_autoplay.py` (v7 layout).

## 9. MuJoCo replay check of the HAU leg policy (2026-12-24)

Method: 8 Isaac traces (seed 11, HAU in the loop, no station keeping), replayed in HAU's own MuJoCo runtime
(`g1-leg-policy-`, their policy + Runtime + MujocoBackend). The replay sends the same right-arm q_cmd and waist yaw
(logs/v7_work/mjreplay/replay.py); legs stand. Variants: plain, +0.2 kg apple, +0.2 kg + 20 N pull during twist/detach,
waist held at 0. 32 runs, 0 falls.

- Tilt is similar in both sims. Median max tilt change: reach 2.4 vs 3.0 deg, close 2.4 vs 2.1, carry 1.7 vs 2.0,
  deposit 3.2 vs 4.4 (Isaac vs MuJoCo).
- Jitter during the close is about 3x higher in Isaac (tilt rate p90 0.6 vs 0.2 deg/s). Both are small.
- **Pelvis yaw drift when the waist yaw is held off 0 (MuJoCo only).** The pelvis turns opposite to the waist and keeps
  turning. Waist -15..-45 deg gives +50..+158 deg of pelvis yaw; adding the 20 N pull gives up to +514 deg.
  With the waist at 0 the drift is only -4..-8 deg. The palm then moves 30 cm in the world during a grasp.
  Isaac, same seed (new CSV column loco_yaw_max_deg): HAU median 4.3 / p90 10.7 deg; Unitree 2.8 / 17.8.
  HAU's own note (policy.py set_waist): the policy uses the waist yaw itself (it twists it to -0.9 rad with the
  arms held). Holding it is outside the training distribution, and the two sims disagree on what happens then.
- With the 20 N pull, MuJoCo tilt rate in pull jumps from 1.0 to 8.3 deg/s (rocking).

Implications for the fine-tune:
- The waist-yaw target must be part of training (a command the policy tracks), not an override.
- Train with harvest arm motions, payload and pull forces.
- Randomise foot friction, including torsional friction.
- Use replay.py as the sim2sim gate before the robot.

## 10. Fine-tuned HAU leg policy (g1_legft, 2026-12-24)

Package `g1_legft/` (Isaac Lab, reuses g1_squat's structure):
- HAU's network is loaded exactly into the rsl_rl actor.
- Robot: the bench robot with HAU gains. The waist yaw stays an override.
- Disturbances:
  - 64 recorded bench harvests (49 min of right-arm + waist commands), plus random arm motion and waist holds up to ±45°;
  - stem pulls of 5–40 N that ramp, sometimes hold for up to 7 s, then break;
  - the apple's load and pushes.
- Rewards: hold position and heading, quiet body, feet planted, stay near HAU.
- Training: run v1, 1500 iterations at 4096 envs, 64 min (`g1_legft/logs/rsl_rl/g1_legft/2026-12-24_05-36-50_v1/`).
- Each checkpoint is exported as a HAU npz in `npz/`.

Isaac A/B (64 robots, 60 s, harvest-trace mode), original vs v1_1499:
- heading drift p90 25° -> 8°;
- position drift p90 16 -> 10 cm.

MuJoCo gate (HAU runtime, 8 traces x 5 scenarios), original vs v1_1499:
- pelvis yaw range median 41° -> 16°;
- held 20 N pull: max 517° -> 46°;
- 0 falls.

48-tree bench (seeds 11–13), no station keeping:

| run | deposited |
|---|---:|
| fixed base v6.5 | 35/48 = 73% |
| Unitree walker | 36/48 = 75% |
| HAU original (station keeping) | 23/48 = 48% |
| HAU original (no station keeping) | 23/48 = 48% |
| **HAU fine-tune v1_1499** | **32/48 = 67%** |
| HAU fine-tune v1_1000 | 31/48 = 65% |

- v1_1499 vs HAU without station keeping: 12 vs 3 (p = 0.035).
- v1_1499 vs Unitree: 6 vs 10 (p = 0.45, not significant).
- Detach slips 10 -> 4; drift 5.2 -> 2.9 cm; 0 falls.
- Next: reach v8 trained with this leg policy in the loop.

## 11. Reach v8: trained with the fine-tuned legs in the loop (2026-12-24)

- Env AppleArmPose-v8 (envs/apple_arm_pose_v8_env_cfg.py): free base driven by legft_1499.
  - Arm obs 40: the v6.5 34, with the goal as the robot would remember it (no odometry: true goal + torso translation since the goal was set, rotation from the IMU), plus pelvis IMU (gravity + gyro).
  - Pushes 6–12 s; fall penalty.
  - Warm start from v6.5 (extra inputs zero-initialised); 800 iterations, 47 min.
- Training: reached share levels off at 0.42–0.46 (v6.5 fixed base: 0.75). Falls 0.6%, base drift 1.7 cm.
  - The 2 cm / slow / hold test in world coordinates is much harder with a swaying base and a remembered goal (belief error p90 ~3.5 cm).

48-tree bench (seeds 11–13, same trees):

| run | deposited | 95% CI |
|---|---:|---|
| v8 + legft_1499, remembered goal | 24/48 = 50% | 36–64 |
| v6.5 + legft_1499, remembered goal | 29/48 = 60% | 46–73 |
| v6.5 + legft_1499, perfect goal | 32/48 = 67% | 52–78 |
| v6.5 + Unitree walker, perfect goal (80 trees) | 57/80 = 71% | 60–80 |

- v8 does not beat v6.5 on the same legs (3 vs 8 discordant trees, p = 0.23).
- The extra failures are empty closes: 12 (v8) vs 5 (Unitree).
- Hand offset from the apple at the close, median / p90:

| run | median | p90 |
|---|---:|---:|
| v8 | 2.9 cm | 8.1 cm |
| v6.5 remembered goal | 2.1 cm | 7.2 cm |
| Unitree | 1.4 cm | 4.0 cm |

  The HAU base still moves the hand during the close.
- Next:
  - Close-gate world model: random close wait, robot-only features (IMU, encoders).
  - Unitree with the same remembered goal, as a fair reference.

## 12. Decision layer and choice of the default (2026-12-24)

What the robot could really use, nothing after the reach from vision of the hand/apple:

- **Close gate (world model):**
  - Data: 96 new trees (seeds 21–26), HAU legs + v6.5, a random extra wait of 0–1.5 s before the close.
  - Features at the close: pelvis tilt, tilt change, gyro now/max/mean (IMU), arm joint speed, waist yaw (encoders), wait so far.
  - Logistic model, 5-fold CV (logs/v7_work/close_gate.py -> envs/assets/close_gate_hau_v1.json). AUC 0.64 for an empty close, 0.55 for a deposit.
  - The wait itself has no effect (deposited 60 / 43 / 69% for waits 0–0.5 / 0.5–1 / >1 s).
- **Retry (`--retry_on_tree 1`):** after a miss with the apple still hanging (the head camera can see it again once the arm is home), one more try with a fresh detection.

Same 48 trees (seeds 11–13), remembered goal everywhere:

| system | deposited |
|---|---:|
| Unitree walker + v6.5 + retry | **37/48 = 77%** |
| Unitree walker + v6.5 | 36/48 = 75% |
| HAU legft_1499 + v6.5 + close gate + retry | 29/48 = 60% |
| HAU legft_1499 + v6.5 | 29/48 = 60% |
| HAU legft_1499 + v8 | 24/48 = 50% |

- The gate closed at once in most trees (median wait 0.14 s; 15% hit the 1.5 s limit).
- HAU retries: 12, 11 of them after an empty close, 1 deposited. The miss repeats because the camera's offset on that tree stays the same.
- Unitree retries: 3, 1 deposited.
- **Default: the Unitree walker** (the HAU hybrid is below the 70% bar). Unitree + v6.5 (+ retry) at 75–77% vs IK 48%.
- Why HAU loses: empty closes (11 vs 3). The hand is a median 2–3 cm off the apple at the close vs 1.4 cm with the Unitree walker: the fine-tuned legs still sway the torso while the arm reaches.

## 13. Full harvest bench in MuJoCo (2026-12-24)

How the default system (Unitree walker + v6.5 + retry) behaves in a second simulator.

- **Method:**
  - Isaac records each tree with `--mj_dump`: the scene (trunk, sway springs, apples, stems), the state events and the goals.
  - `mj_harvest/replay.py` rebuilds the tree in MuJoCo 4.2 (from the menagerie-style g1_29dof_with_hand XML, Isaac PD gains) and runs it **closed loop**:
    - Unitree walker (numpy port);
    - v6.5 arm policy with the same goals;
    - the same walk controller;
    - the same SYNC finger close, with MuJoCo contact forces as touch;
    - stem model ported (pendulum + break by pull and by bend).
  - Still taken from the Isaac timeline:
    - which state runs when;
    - the scripted twist/pull targets;
    - the regrasp/push-in hand moves.
  - Contact: elliptic friction cone, impratio 10 (the pyramidal default lets the apple squirt out at the stem break).
- **Speed:**
  - CPU, one thread per tree: 3–9 s per tree; 48 trees in 24 s with 16 jobs.
  - GPU (mujoco-warp, env `mjwarp_harvest`) is installed. It is not needed: the stem forces are applied in python every substep, so a GPU batch would not be faster.
- **Result (seeds 11–13):**
  - Isaac deposited 37/48 (77%).
  - MuJoCo kept 28 of those 37 (76%).
  - The robot never fell; largest pelvis offset from Isaac 2–6 cm in most trees.
  - Trees Isaac failed also fail in MuJoCo by construction (same timeline).

| lost in MuJoCo | trees |
|---|---|
| apple slips out of the hand while carrying it to the basket (bend break, then drop) | 11/3, 11/6, 13/11, 12/0, 12/1, 12/3 |
| pelvis drift during the deposit (40 cm) | 13/14 |
| apple not between the fingers at the close, stem never broke | 11/15 |
| walker diverged (pelvis 1.8 m off) | 12/14 |

- **Reading:**
  - The reach, the walk and the balance transfer: 46/48 trees without a large pelvis drift.
  - The grip is the weak link. MuJoCo's soft contacts hold the apple less firmly than Isaac's PhysX during the carry.
  - So the Isaac grasp success is optimistic by up to ~20%: a real-robot estimate of ~60–77%, still above IK 48%.
- Files:
  - logs/v7_work/mjdump/default.jsonl, default_seed*.npz (recordings);
  - default_mj.csv, default_trace_s*e*.npz (replay).
- Video: logs/v7_work/video/mujoco/default_mj_s12e13.mp4.

## 14. Reach v8u: v8 with the Unitree walker, trained from scratch (2026-12-24/25)

- Env AppleArmPose-v8u (envs/apple_arm_pose_v8u_env_cfg.py): the v8 task (remembered goal, pelvis IMU, 40 inputs, pushes, fall penalty) with the Unitree walker as the legs.
- Trained **from scratch** (the v8 warm start had kept the action noise at 0.09 and plateaued by iteration 200):
  - iterations 0–1600: noise 0.5, entropy 0.005 (v1's settings). Reached share 0.02 at it 600, 0.22 at it 1500; noise stuck at 0.43.
  - iterations 1600–3000: resumed with entropy 0.001. Noise 0.44 -> 0.06; reached share levels off at 0.27–0.32 (v8 with HAU legs 0.45; v6.5 fixed base 0.75).
  - Falls ~0; base drift ~3 cm. 2 h 50 min of training.
- 48-tree bench, default flags (Unitree walker, remembered goal, 1 retry), same trees as the default:

| reach policy | deposited |
|---|---:|
| v6.5 (default) | **37/48 = 77%** |
| v8u (from scratch) | 10/48 = 21% |

  - Paired: 27 trees only v6.5 deposits, 0 only v8u (McNemar p < 0.001).
  - 30 of 38 failures are reach timeouts: the hand stops 4–8 cm from the apple (median reach error 5.6 cm vs v6.5's ~1.5 cm at the close).
- Reading: 3000 iterations from scratch do not rebuild what v6.5's lineage learned over ~8000 iterations of stages (v1 point-to-point -> hold -> waist -> camera goals -> trunk). The fine approach is the missing skill, not the balance (0 falls).
- Default unchanged: Unitree walker + v6.5 + retry.

## 15. Reach v8w: v6.5 warm start on the Unitree walker, IMU columns from v8u (2026-12-25)

- Env as v8u (Unitree walker, remembered goal, IMU, pushes). Start: v6.5's final model; the 6 IMU columns of both first layers and their normalizer stats copied from v8u (user's idea); action noise reset to 0.3 (v8 froze at 0.09). Entropy 0.001, 1000 iterations, 62 min (logs/rsl_rl/apple_arm_pose_v8w/2026-12-25_18-39-59_v8w).
- Training: reached share 0.30 at it 100 -> 0.37–0.39 at the end; noise 0.3 -> 0.09; falls 3% -> 0.8%; base drift 3.7 cm.
- 48-tree bench (default flags, same trees):

| reach policy (Unitree walker, remembered goal, 1 retry) | deposited |
|---|---:|
| v6.5 (default) | **37/48 = 77%** |
| v8w (v6.5 warm start, free base) | 24/48 = 50% |
| v8u (from scratch) | 10/48 = 21% |

  - v8w vs v6.5: 3 vs 16 discordant trees (McNemar p = 0.004).
  - v8w failures: 8 empty closes (v6.5: 3), 7 drops on the way to the basket (v6.5: 3). Close offset median 2.5 cm vs 1.5.
- **Why free-base training does not help (all three v8 variants lose to v6.5):**
  - With the remembered goal, the goal the policy sees is fixed in the torso frame (the robot has no odometry). When the base drifts, the true goal moves in that frame, but nothing in the inputs says by how much: the IMU gives rotation only.
  - So the reward for the same input is partly random (it depends on unseen drift). The policy cannot correct the drift; it only learns noisier, more cautious motions, which cost precision at the close and steadiness in the carry.
  - What would help is information about the translation: a re-detection of the apple near the close (vision), or odometry. Both are outside "data the robot has after the reach" as agreed.
- Default unchanged: Unitree walker + v6.5 + retry (77%).

## 16. Deposit robustness and palm-up carry (2026-12-26)

Why the default lost trees at the deposit: on 3/48 trees the Unitree walker drifted 23–53 cm and turned 13–57° during the harvest (no walk commanded), so the basket ended 20–26 cm beyond the arm's reach; the drop point (pulled back to max reach) was over the rim. Most of the drift happens during the deposit move itself (waist turn + arm swing, ~9 s).

New bench options (scripts/play_harvest_robot.py, defaults off):
- `--hold_heading K`: IMU heading hold outside walks (dead band 4°).
- `--odom 1`: leg odometry (joint encoders = feet relative to the pelvis, + IMU, anchored on the stance foot). Error at the deposit ≤ 2.7 cm.
- `--dep_aim 1`: deposit waist yaw chosen (−60..+15°) so the believed basket is within reach; the old rule when already reachable.
- `--dep_walk`, `--dep_walk_min`: walk back to the tree start when still out of reach. **Not used**: walking with the arm out caused all 3 falls seen; walks < 6–8 cm do not move the walker.
- `--dep_retry N`: no release while > 6 cm from the drop point; recompute and retry.
- `--carry_up 1` + `--flip_mode joint|policy`: palm up after the pull, carried palm up to the drop point, turned palm down there (scripted wrist roll + shoulder yaw, or a palm-down arm-policy goal at the same point).
- `--ext_hold K` (+ `--ext_noise 0.015 0.01`): station keeping from an **outside position estimate** (per-tree bias 1.5 cm + 1 cm noise per step). Not on the real robot; an outside camera is planned.

48 trees (seeds 11–13), Unitree walker + v6.5 + 1 retry, remembered goal:

| variant | deposited | drift p90 | trees drift > 15 cm |
|---|---:|---:|---:|
| default (old carry) | 37/48 | 22.7 cm | 5 |
| heading + odometry + deposit waist, palm-up, joint flip + walk-back | 36/48 | — | — |
| palm-up, policy palm-down turn | 37/48 | 24.5 cm | 11 |
| same + retry before release | 34/48 | 24.5 cm | 10 |
| **old carry + heading + odometry + deposit waist + station keeping (outside estimate)** | **39/48 = 81%** | 8.1 cm | 2 |
| palm-up + policy turn + retry + station keeping | 34/48 | 12.5 cm | 3 |

- Palm-up carry: 0 drops on the way to the basket (default 3). The palm held the apple well (normal·up 0.75–1.0).
- But the palm-up deposit loses more at the end:
  - Joint flip: the joint lags the command (opening while it swung flung the apple). And the apple moves 10–15 cm with the turn (5 cm off the roll axis); 15–53 cm when the shoulder yaw helps with a bent elbow.
  - Policy palm-down turn: the pocket reaches the drop point, but the apple shifts inside the grasp onto the fingers. It falls 5–23 cm off-centre at up to 1.7 m/s and bounces off the rim.
  - Holding the arm out palm up doubled the walker's drift (11 vs 5 trees > 15 cm).
- Old carry + station keeping: 3 gained / 1 lost vs the default (p = 0.63, not significant on 48 trees). 0 falls.
- Videos (palm-up, policy turn, no station keeping):
  - logs/v7_work/video/palmup_success_t13e3.mp4;
  - logs/v7_work/video/palmup_fail_t13e4.mp4.

## 17. Corrections after the palm-up videos + grip-quality world model (2026-12-26 night)

Your corrections, what was found, what changed (scripts/play_harvest_robot.py, new options default off):

| issue | cause found | change |
|---|---|---|
| arm and hand oscillate after the pull | the return leg is short (0.2–0.5 s) and ends at the full 1.2 rad/s; the next state froze the command at once, the wrist overshot 0.05–0.1 rad and swung back (trace of 16 trees) | `--leg_brake 1`: the command brakes at the limiter's deceleration, CHECK waits for the arm to be still (< 0.15 rad/s, ≤ 1.5 s). Palm speed in CHECK now ≤ 0.14 m/s |
| carry too fast | carry at 1.2 rad/s (palm 0.2–0.26 m/s, peaks 0.5); the pull is 0.08 m/s | `--carry_vscale 0.5` (policy legs with the apple) + `--carry_speed 0.4` (scripted carry): palm p90 0.14 m/s |
| arm stretched while walking | walker commands (station keeping, heading) ran during arm moves | `--walk_arm_close 1`: walker commands only with the arm tucked (READY/HOME/carry pose); first station keeping at READY, then the arm goes out |
| walk back when the basket was reachable | — | reach is measured on the odometry-believed basket; walk-backs stay off (they caused the falls) |
| fingers on the trunk (2-finger grasps) | the aim map v6.5 already uses the noisy trunk bearing | `--aim_trunk_cost` with `--aim_trunk_src meas` (the same detector errors: ±25°, 7 % mirrored, 25 % unknown). Tested at 0.3: changed the approach on 18/48 trees, +3 / −6. **Not used** |
| feet on the tree base | the base plate is visual only (no collision; only the trunk collides) | plate drawn 12 cm instead of 30 cm |
| 28 s of video after the deposit | — | video ends 2 s after the filmed apple is in the basket |
| 90° tilt release, arm close to the body | — | `--carry_mode close --release_mode tilt`: 10/16 on seed 13 (ext_old 12/16): the palm-up carry pose timed out (normal·up 0.71), the hand could not get palm-up over the drop point (19–24 cm off), an apple bounced out from 20 cm above the rim. **Not used** |

48 trees (seeds 11–13), Unitree walker + v6.5 + 1 retry:

| variant | deposited | drift p90 | carry palm p90 | median t deposit |
|---|---:|---:|---:|---:|
| old default | 37/48 | 22.7 cm | – | – |
| ext_old (best before) | 39/48 | 7.3 cm | – | 36.6 s |
| corrections + trunk penalty (corr2) | 35/48 | 15.1 cm | – | – |
| **corrections, no trunk penalty, station keeping at READY (corr3) = new default** | **38/48 = 79%** | 8.6 cm | 0.14 m/s | 42.5 s |
| corr3 + grip model gate (budget 1 regrasp) | 38/48 | – | – | – |
| corr3 + grip model gate + 1 extra model regrasp | 38/48 | – | – | – |

- corr3 vs ext_old: 3 vs 4 discordant trees: the same rate, with your rules kept (no walking with the arm out, moderate carry, no oscillation). 0 falls.
- **Grip-quality world model** (`scripts/build_grip_model.py` -> `envs/assets/grip_model.pt`): P(the apple survives detach + carry + deposit | the grasp right after the close). Robot-sensed inputs only: thumb / index joint angles, thumb pad forces, the joint-angle fit's offset, which fingers rest on the apple, regrasps so far. 1465 grasps from the bench CSVs, grouped CV **AUC 0.87**; grasps under 0.5 fail 70 %, the rest 10 %.
  - As a regrasp gate (`--grip_model --grip_q 0.5 [--grip_extra 1]`) it does not help: low scores appear after the fit's regrasp, and a second regrasp fixed 1 tree and lost 1 (3 trees gated). The model predicts the bad grasps; a regrasp is not the action that fixes them. **Not in the default.**

## 18. New default on 80 trees, independent MuJoCo run, orchard videos (2026-12-26)

**80 trees (seeds 11–15), the same trees as the last 80-tree bench** (v6.5 + Unitree, perfect goal, 57/80):

| run | deposited | 95% CI | paired vs last 80 (gained / lost, p) | drift p90 | falls | median t deposit |
|---|---:|---|---|---:|---:|---:|
| **new default, robot-only** (heading hold + odometry + deposit waist + arm-close + brake + carry ×0.5), remembered goal | **62/80 = 78%** | 67–85% | 11 / 6, p = 0.33 | 9.0 cm | 0 | 40.5 s |
| same + outside-camera station keeping | 59/80 = 74% | 63–82% | 9 / 7, p = 0.80 | 9.8 cm | 0 | 41.3 s |
| last 80-tree bench (perfect goal) | 57/80 = 71% | 60–80% | – | – | 0 | – |

- With the corrections the outside camera no longer helps (4 vs 7 discordant trees, p = 0.55): heading hold + no walking with the arm out keep the drift as low. **The default is robot-only** (no outside camera; the user's earlier choice rested on it being the best, and it needs hardware the robot does not have).
- Losses (robot-only, 18): 8 empty closes, 5 carry drops, 2 missed releases, 2 reaches ending > 5 cm from the apple, 1 detach slip.

**Independent MuJoCo run** (`mj_harvest/sm.py`, env `mjwarp_harvest`): the full state machine runs in MuJoCo; every transition is decided from the MuJoCo state (leg arrival, close, the robot's twist plan from `robot_moves_server.py`, the pull on the arm's own MuJoCo path, held check, station keeping / heading, odometry deposit waist, palm-down deposit, release, 1 retry). From Isaac only the tree and the physics-free planning taken at the start (aim offsets in the torso frame, perceived-apple bias, walk-in step, skip). Not ported: the joint-angle fit / regrasp, push-in.

| MuJoCo contact setting (80 trees, robot-only default) | deposited | falls | main loss |
|---|---:|---:|---|
| raw (elliptic cones, impratio 10) | 36/80 = 45% | 0 | 29 apples slip out in the carry |
| **noslip solver (MuJoCo's recommended setting for grasping)** | **65/80 = 81%** | 0 | 4 released outside the basket |

- Against Isaac on the same trees (62/80): 56 deposited in both, 9 only in MuJoCo, 6 only in Isaac.
- The reach, walker, twist, pull and deposit transfer to MuJoCo; the whole gap is grip slip under a steady load (raw MuJoCo soft contacts creep). With noslip the system works as in Isaac, with no fall and no physics exploit visible. Open point: which contact model is closer to the real Dex3 grip; the real-robot carry tests decide.
- Two state-machine bugs found on the way: the aim waist (logged only in the goal events) and a chain-step index; fixed before the 80-tree run.

**Videos:**
- Isaac, orchard backdrop, new default, tactile pads + head camera + policy / controller annotations: `logs/v7_work/video/orchard_def3/isaac_orchard_def3_s221.mp4` (46 s, ends 2 s after the deposit).
- MuJoCo, orchard (the NOVA meshes as visual scenery), independent run, annotations: `logs/v7_work/video/mujoco/mj_orchard_def3_s12e13_v2.mp4` (40 s, walk-in + deposit). Earlier takes kept: `mj_orchard_def3_s12e13.mp4` (black sky), `mj_orchard_def3_s13e1.mp4`.

**Thesis bench, 240 trees (seeds 11–25), robot-only default** (`bench/def3_noext_80.csv` + `bench/def3_noext_s16_25.csv`):

| run | deposited | 95% CI | falls | drift p90 | carry palm p90 | median t deposit |
|---|---:|---|---:|---:|---:|---:|
| **Isaac, new default (robot-only)** | **184/240 = 76.7%** | 70.9–81.6% | 0 | 9.5 cm | 0.15 m/s | 41.2 s |
| MuJoCo independent run, noslip | 207/240 = 86.2% | 81.3–90.0% | 0 | – | – | – |
| MuJoCo independent run, raw contacts | 130/240 = 54.2% | 47.8–60.4% | 0 | – | – | – |

- Paired on the same 160 trees (seeds 11–20): new default 123 vs v6.5 fixed base 116 (29 gained / 22 lost, p = 0.4); vs the IK baseline 77 (60 gained / 14 lost, **p = 6×10⁻⁸**).
- Isaac losses (56): 21 empty closes, 18 carry drops, 10 reaches ending > 5 cm from the apple, 4 detach slips, 3 missed releases. 38 trees needed the retry; 8 walked.
- MuJoCo (noslip) vs Isaac per tree: 170 both, 37 only MuJoCo, 14 only Isaac. MuJoCo closes better (3 empty closes vs 21). Raw MuJoCo: 110 both, 20 only MuJoCo, 74 only Isaac; the losses are 69 carry drops + 18 twist / detach slips (grip creep).
- Reading: no Isaac-specific exploit shows up. Walker (0 falls), reach, twist, pull and deposit transfer to a second engine; the result depends on the contact model of the grip, which only real carry tests can settle.

## 19. Collidable peduncle, 120° lateral carry, MuJoCo ground flicker (2026-12-27)

**What changed**
- Collidable peduncle: `--ped_collide 1` (Isaac, `envs/mdp/peduncle_collider.py`; MuJoCo, `mj_harvest/peduncle.py`). 3 capsules per stem (r 2.5 mm), kept 8 mm from the fruit and 3 mm from the bark. Fingers can no longer pass through the stem. A finger pressing the stem bends it (300 N/m, ≤ 15 mm) and passes up to 5 N to the apple as a lever, so the apple swings. Collides with the robot only. On GPU PhysX the capsules are teleported every substep (kinematic targets are not implemented on GPU).
- Lateral carry, `--carry_angle 120`: the palm faces sideways and tilts 30° up. The palm turns down before release. Palm speed is capped at 0.15 m/s (`--carry_vcap`), and the deposit legs get 2.5× the timeout.
- MuJoCo ground flicker fixed. The cause was coplanar soil/grass strips plus a reflective hidden floor and 3 shadow-casting lights. Fix: soil lowered 1 cm, the floor hidden and not reflective, one shadow light, softer headlight.

**Key finding: per-tree outcomes are chaotic.** The bench is deterministic (same config → identical outcomes). But adding *any* body, even capsules parked off-scene and never moved, re-orders the GPU contact solve. The first close then matched in only 4/15 envs, against 14/15 for a plain rerun. So changes are compared against a **null control** (capsules present but off-scene); about ±3 trees of 48 is noise.

**48 trees (seeds 11–13)**

| run | deposited | paired |
|---|---:|---|
| null control (= default, re-ordered) | 37/48 | – |
| default + collidable peduncle | 35/48 | vs null 1 gained / 3 lost, p = 0.62 |
| lateral 120° + peduncle | 36/48 | vs null 2 / 3, p = 1 |

Lateral was not better, so the default stays carry-down, now with the collidable peduncle.

**240 trees (seeds 11–25), default + collidable peduncle**

| run | deposited | previous default (§18) | paired |
|---|---:|---:|---|
| Isaac (`bench/def4_pedc_240.csv`) | **180/240 = 75.0%** (69.2–80.1%) | 184/240 | 14 gained / 18 lost, p = 0.60 |
| MuJoCo independent, noslip (`mjsm/def4_pedc_240_ns5.csv`) | 198/240 = 82.5% | 207/240 | 6 / 15, p = 0.08 |
| MuJoCo independent, raw contacts (`mjsm/def4_pedc_240_ns0.csv`) | 128/240 = 53.3% | 130/240 | 18 / 20, p = 0.87 |

- The stem is touched in 68 Isaac trees and 67 MuJoCo trees. In Isaac, 3 trees had a capsule touch the apple; 1 of them slipped in the twist. `ped_peak_f` is the raw sensor peak (up to 175 N on teleport hits); the force passed to the fruit is capped at 5 N.
- MuJoCo noslip is the one borderline drop. On stem-touched trees, deposits fell from 90% to 81% (−6 of 67); untouched trees went from 85% to 83%. The new failures include 6 "stem held" (2 before), possibly the mocap capsule blocking the fingers, and carry drops that happen after detach (capsules parked → chaos). Not significant; worth a look if MuJoCo matters.
- Falls: 0 in all runs.

**Videos (new; old ones kept)**
- Isaac, orchard, tactile pads + head camera + annotations, peduncles collide: `logs/v7_work/video/orchard_def4/isaac_orchard_def4_pedc_s221.mp4`
- MuJoCo, orchard, flicker fixed: `logs/v7_work/video/mujoco/mj_orchard_def4_pedc_s19e8.mp4`. This tree was deposited in both engines and has the highest stem-contact force.
