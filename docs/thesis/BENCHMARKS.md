# Harvest benchmarks: which numbers are current

Updated 2026-12-29. Every count, CI and p-value below was recomputed from the CSVs.
**All of these are simulation results, not real-robot harvests.**
CI = 95% Wilson; paired p = exact McNemar on the same trees (same seed + env).
Result files are copied to `docs/thesis/benchmarks/` (`bench/`, `mjsm/`, `REPORT.md`), with the same relative paths as the
originals in `logs/v7_work/`. Section numbers in brackets refer to REPORT.md. Scripts and videos are only in `logs/v7_work/`.

## CURRENT (2026-12-29): final benches, robot information only

**Since 2026-12-30 the thesis reports MuJoCo with slip correction (noslip 5) as the MAIN result** (policies were trained in Isaac): hybrid 295/400 = 73.8% vs ik 89/400 = 22.3%.
Isaac is complementary and the only one with apple forces; MuJoCo raw (60.8 / 13.0%) is always reported too. Numbers: `build/estadisticas_mujoco.py`.

Every decision uses only what the real robot has (`--robot_info 1`), the peduncle follows Li et al. (2016) during the whole
episode, and a fruit knocked off before the close is a miss. 400 trees (seeds 11-25, 27-30, 38-40, 44-46 x 16); the config was tuned on seeds 31-37.
Names: **hybrid** = v6.5 policy + aim map + leg odometry; **ik** = the original IK reach. Same close, tilt and carry in both.
Frozen code and flags: `logs/v7_work/frozen_h5/`; runner `logs/v7_work/docbench.sh`.

| Bench (Isaac) | Deposited | 95% CI | File |
|---|---:|---|---|
| **hybrid, balancing, 100 % force** | **287/400 = 71.8%** | 67.1-75.9% | `bench/doc_hyb_bal.csv` |
| ik, balancing, 100 % force | 75/400 = 18.8% | 15.2-22.9% | `bench/doc_ik_bal.csv` |
| hybrid, fixed base, 100 % force | 335/400 = 83.8% | 79.8-87.0% | `bench/doc_hyb_fix.csv` |
| ik, fixed base, 100 % force | 102/400 = 25.5% | 21.5-30.0% | `bench/doc_ik_fix.csv` |
| hybrid, balancing, 50 % force | 209/400 = 52.3% | 47.4-57.1% | `bench/doc_hyb_bal50.csv` |

Extended from 240 to 400 trees on 2026-12-30 (seeds 27-30, 38-40, 44-46; same frozen code) for +-5 points at 95 % (n = 385, worst case).
Seeds 11-25 oriented earlier design decisions and 27-30 evaluated B9; 38-40 and 44-46 were never used: hybrid 70/96 = 72.9%, ik 18/96.
First 240 / added 160: 176/111, 41/34, 199/136, 66/36, 132/77. The 240-tree files: `logs/v7_work/backup_240/`.

| Same five in MuJoCo (`mj_harvest/sm.py`, 400 trees) | Isaac | MuJoCo noslip 5 | MuJoCo raw |
|---|---:|---:|---:|
| hybrid, balancing | 287 | 295 = 73.8% | 243 = 60.8% |
| ik, balancing | 75 | 89 = 22.3% | 52 = 13.0% |
| hybrid, fixed base | 335 | 332 = 83.0% | 286 = 71.5% |
| ik, fixed base | 102 | 98 = 24.5% | 67 = 16.8% |
| hybrid, balancing, 50 % force | 209 | 217 = 54.3% | 205 = 51.3% |

**Slip settings (2026-12-30).** "Raw" already = elliptic cones + impratio 10 + Newton (tolerance 1e-8). Without noslip, `MJ_IMPRATIO=100` gives the same
result as noslip 5 on the 400 balancing trees: hybrid 300 = 75.0% (Wilson 70.5-79.0; vs noslip 5: 23 / 18, p = 0.53; vs raw 72 / 15, p < 1e-6), ik 85 = 21.3%
(13 / 17, p = 0.58); hybrid vs ik 237 / 22. Files `mjsm/doc{,x}_{hyb,ik}_bal_imp100.csv`. 80-tree screen (hybrid): raw 41, impratio 10 + tolerance 1e-10 40,
impratio 100 56, impratio 100 + tolerance 1e-10 53, noslip 2 58, noslip 5 58 (`mjsm/slip80_*.csv`).

Files `mjsm/doc_*_{ns,raw}.csv`. Noslip 5: no bench differs from Isaac (p >= 0.21). Hybrid > ik, fixed > balancing (hybrid only) and
100 % > 50 % force hold in both settings; ik fixed vs balancing does not (p = 0.44 / 0.10). Same rate, not the same trees (282/400 agree).
The fixed-base runs of the first 240 were redone on 2026-12-30: `--fixed_base` first re-pinned the pelvis after each step and gave 0/240 (bench bug);
it now removes the floating joint.

Hybrid vs ik, paired: balancing 231 gained / 19 lost, p = 1.8e-47; fixed base 242 / 9, p = 5.4e-60 (no odometry involved).
50 % vs 100 % force (hybrid, balancing): 15 gained / 93 lost, p = 6.4e-15; losses at the detach 34 -> 96; trees over 24.33 N 189 -> 117, over
11.23 N 379 -> 296; mean carry force (median) 15.6 -> 7.0 N.
Fixed vs balancing: hybrid 81 / 33, p = 8e-6; ik 74 / 47, p = 0.018. The reach differs as a whole (motion, sway correction, walking).

### October 2026 system on the same 400 trees (2026-12-31, Isaac only)

The system as last run on the robot (2026-10-21), robot information only: **81/400 = 20.3 %** (Wilson 16.6-24.5). Final hybrid on the same trees 287/400:
226 trees won / 20 lost, McNemar p < 1e-44. Against `ik` (75/400): 68 / 62, p = 0.66. Outcomes: nothing in the hand after the pull 143, knocked off in the
approach 134, hand short of the apple 19, lost during the carry 17, out of reach 6. Files `bench/doc_octA.csv` + `bench/doc_octB.csv`; run with
`logs/v7_work/dococt.sh`. Limits: hanging apples with weight instead of the lab's light apples on magnets, ideal pads. It measures progress on the
simulated task, not the real rate of October.

## Design comparisons (C1-C58) and observations without a bench (O1-O8)

Every design decision in thesis section 3.5.9 cites a code from the register in Annex A. Source: `build/comparaciones.py`
(reference CSV, variant CSV, probable cause, decision); CSV copies in `benchmarks/comparaciones/`; counts and McNemar p are
computed when the document is built. `python3 build/comparaciones.py` prints them. C1-C44 used simulator truth and the weak
peduncle (relative value only); C45 is the removal of that truth; C46-C58 are robot information only with the Li et al. law.
IMU-input reach policies: C9 (24 vs 29 of 48), C10 (10 vs 37), C11 (24 vs 37).

# SUPERSEDED: everything below

**Do not cite the rates below as the system's performance.** Those benches read exact simulator data in some decisions (so
"robot sensors only" below is WRONG), weakened the peduncle to 6-10 N after the close, and their IK replica was incomplete.
They only compare variants run under equal conditions.

## Former benchmark: `def4_pedc_240` (2026-12-27) [§19]

240 trees (seeds 11–25 × 16 envs), staked tree with hanging apples, swaying trunk, collidable peduncle.

| Simulator | Deposited | 95% CI | File |
|---|---:|---|---|
| **Isaac (main result)** | **180/240 = 75.0%** | 69.2–80.1% | `bench/def4_pedc_240.csv` |
| MuJoCo, independent run, noslip | 198/240 = 82.5% | 77.2–86.8% | `mjsm/def4_pedc_240_ns5.csv` |
| MuJoCo, independent run, raw contacts | 128/240 = 53.3% | 47.0–59.5% | `mjsm/def4_pedc_240_ns0.csv` |

Report both MuJoCo settings: the result depends strongly on the contact model of the grip. 0 falls in all three.

**System:** Unitree walker, v6.5 arm-pose policy (RL) + aim map, scripted grasp / twist / pull with tactile close,
carry with the palm down, one regrasp allowed (`--retry_on_tree 1`), robot sensors only (no outside camera).
Exact flags: `night3.sh` (calls `bench_dep.sh`, then `bench.sh`).

**Isaac losses (60):** 19 empty closes, 12 reaches that timed out, 12 drops on the way to the basket, 11 slips in the
twist or detach, 5 sequences finished without the apple in the basket (`done`), 1 empty hand after the pull.

## Baselines: 160 trees (seeds 11–20) [§1, §6, §7]

| System | Deposited | 95% CI | File |
|---|---:|---|---|
| IK reach (g1_fruits_picker) + our grasp | 77/160 = 48.1% | 40.5–55.8% | `bench/ik_cal.csv` |
| Original system: IK reach + picker grasp | 10/160 = 6.2% | 3.4–11.1% | `bench/ik_picker.csv` |
| v6.5 reach + our grasp, same conditions as the IK | 116/160 = 72.5% | 65.1–78.8% | `bench/v65.csv` |

Paired comparisons:

| Comparison | Trees | Result | Gained / lost | p |
|---|---:|---|---|---|
| v6.5 fixed base vs IK (**like for like: only the reach changes**) | 160 | 116 vs 77 | 58 / 19 | 9.8e-6 |
| Current system vs IK | 160 | 119 vs 77 | 56 / 14 | 4.3e-7 |
| Current system vs original system | 160 | 119 vs 10 | 112 / 3 | 1.2e-29 |

**Caution:** the baselines ran with a fixed base, one try per tree and no collidable peduncle. The current system walks,
may regrasp and has the peduncle. So "current vs IK" compares whole systems; do not credit that gain to the reach policy
alone. Use the like-for-like row for that claim. On the shared seeds the current system has 119/160, not 180/240.

## Superseded: cite only as history

| Benchmark | Result | Why it is not current |
|---|---|---|
| `def3_noext` (12-26) [§18] | Isaac 184/240 = 76.7%; MuJoCo 207/240 noslip, 130/240 raw | Fingers passed through the peduncle. Isaac difference vs current is noise (p = 0.60) |
| 48-tree runs (`corr3`, `null48`, `pedc`, `lat_pedc2`, ...) | – | Development runs; ±3 trees is noise |
| 82.2% long bench (12-18) | – | Older, easier tree: apples on short branches, no trunk contact |

## Before citing

- Code of the current benchmark: commit `5a74547` (branch `thesis-benchmarks`). It was committed after the run, from the same working tree.
- Not in git (`logs/` and `*.pt` are ignored): the v6.5 policy
  (`logs/rsl_rl/apple_arm_pose_v65/2026-12-23_06-41-32_v65/exported/policy.pt`), the aim map, the walker, the bench scripts,
  the MuJoCo dump and the videos. Back these up separately.
- Seeds 11–13 were also used to tune the system, so they are not held-out trees.

## Videos of the current system

- Isaac: `video/orchard_def4/isaac_orchard_def4_pedc_s221.mp4`
- MuJoCo: `video/mujoco/mj_orchard_def4_pedc_s19e8.mp4`
