# Harvest benchmarks: which numbers are current

Updated 2026-12-28. Every count, CI and p-value below was recomputed from the CSVs.
**All of these are simulation results, not real-robot harvests.**
CI = 95% Wilson; paired p = exact McNemar on the same trees (same seed + env).
Result files are copied to `docs/thesis/benchmarks/` (`bench/`, `mjsm/`, `REPORT.md`), with the same relative paths as the
originals in `logs/v7_work/`. Section numbers in brackets refer to REPORT.md. Scripts and videos are only in `logs/v7_work/`.

## Current benchmark: `def4_pedc_240` (2026-12-27) [§19]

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
