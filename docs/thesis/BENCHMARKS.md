# Harvest benchmarks: which numbers are current

Updated 2026-12-29. Every count, CI and p-value below was recomputed from the CSVs.
**All of these are simulation results, not real-robot harvests.**
CI = 95% Wilson; paired p = exact McNemar on the same trees (same seed + env).
Result files are copied to `docs/thesis/benchmarks/` (`bench/`, `mjsm/`, `REPORT.md`), with the same relative paths as the
originals in `logs/v7_work/`. Section numbers in brackets refer to REPORT.md. Scripts and videos are only in `logs/v7_work/`.

## CURRENT (2026-12-29): final benches, robot information only

Every decision uses only what the real robot has (`--robot_info 1`), the peduncle follows Li et al. (2016) during the whole
episode, and a fruit knocked off before the close is a miss. 240 trees (seeds 11-25 x 16); the config was tuned on seeds 31-37.
Names: **hybrid** = v6.5 policy + aim map + leg odometry; **ik** = the original IK reach. Same close, tilt and carry in both.
Frozen code and flags: `logs/v7_work/frozen_h5/`; runner `logs/v7_work/docbench.sh`.

| Bench (Isaac) | Deposited | 95% CI | File |
|---|---:|---|---|
| **hybrid, balancing, 100 % force** | **176/240 = 73.3%** | 67.4-78.5% | `bench/doc_hyb_bal.csv` |
| ik, balancing, 100 % force | 41/240 = 17.1% | 12.8-22.4% | `bench/doc_ik_bal.csv` |
| hybrid, fixed base, 100 % force | 199/240 = 82.9% | 77.6-87.2% | `bench/doc_hyb_fix.csv` |
| ik, fixed base, 100 % force | 66/240 = 27.5% | 22.2-33.5% | `bench/doc_ik_fix.csv` |
| hybrid, balancing, 50 % force | 132/240 = 55.0% | 48.7-61.2% | `bench/doc_hyb_bal50.csv` |

| Same five in MuJoCo (`mj_harvest/sm.py`, 240 trees) | Isaac | MuJoCo noslip 5 | MuJoCo raw |
|---|---:|---:|---:|
| hybrid, balancing | 176 | 176 = 73.3% | 151 = 62.9% |
| ik, balancing | 41 | 47 = 19.6% | 30 = 12.5% |
| hybrid, fixed base | 199 | 202 = 84.2% | 175 = 72.9% |
| ik, fixed base | 66 | 55 = 22.9% | 39 = 16.3% |
| hybrid, balancing, 50 % force | 132 | 131 = 54.6% | 126 = 52.5% |

Files `mjsm/doc_*_{ns,raw}.csv`. Noslip 5: no bench differs from Isaac (p >= 0.18). Hybrid > ik, fixed > balancing (hybrid only) and
100 % > 50 % force hold in both settings; ik fixed vs balancing does not (p = 0.38 / 0.23). Same rate, not the same trees (170/240 agree).
The fixed-base runs were redone on 2026-12-30: `--fixed_base` first re-pinned the pelvis after each step and gave 0/240 (bench bug);
it now removes the floating joint. Balancing rows are unaffected (identical rows before and after the change).

Hybrid vs ik, paired: balancing 145 gained / 10 lost, p = 7.7e-32; fixed base 141 / 8, p = 1.5e-32 (no odometry involved).
50 % vs 100 % force (hybrid, balancing): 9 gained / 53 lost, p = 1.1e-8; losses at the detach 17 -> 53; trees over 24.33 N 114 -> 70, over
11.23 N 228 -> 174; mean carry force (median) 15.9 -> 7.1 N.
Fixed vs balancing: hybrid 48 / 25, p = 0.0095; ik 48 / 23, p = 0.0041. The reach differs as a whole (motion, sway correction, walking).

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
