#!/usr/bin/env python3
"""The ROBOT's autonomous harvest (sim2real/toy_harvest.py) in sim, many envs at once, recorded as a video.

Mirrors the real command

    g1_launch.sh toy --vision onboard -- harvest --policy apple_arm_pose/2026-10-19_13-31-55/exported/policy.pt
        --speed 0.3 (sim default 1.0) --target detection --onboard --trunk_side off --reactive off --grasp_mode policy
        --grip_n 20 --grip_stop_n 30

with the same policies and the same per-apple sequence (toy_harvest.harvest_one + deposit):

  READY      HOME (tucked) -> home_ready_via -> READY, scripted quintic joint moves (moves.speed_rad_s 0.6)
  APPROACH   the arm-pose policy (AppleArmPose-v1, the robot's export) at --speed through the robot's
             limiter (1.2 rad/s, 5 rad/s^2, braking, x speed): STAGING (0.24 m from the torso axis at the
             apple's height; left at 5 cm / 30 deg or 2.4 s / speed), then the APPLE (pocket on the
             perceived apple, the trained 2 cm / 15 deg / 0.2 s stop test, 4 s / speed timeout); the hand
             fully open (harvest_config reach_hand). The arm's path is recorded for the detach.
             More than 5 cm off at the end = no grasp (GRASP_MAX_ERR).
  PREGRASP   the hand to the pregrasp cup, cup_s 1.0
  GRASP      --grasp policy: the hand-only grasp policy (AppleGraspSpindle-v2 model 1499, the robot's
             default), FINGERS only, the arm held, grip command --grip_n, its hand limiter at --speed;
             done when two fingers > 0.5 N for 0.3 s and kept --grasp_hold_s, or --grasp_s without a grip;
             the fingers stop where they are above --grip_stop_n.
             --grasp scripted: the "traditional" close (each finger closes until it feels the fruit, then
             squeezes on), held CLOSE_HOLD_S -- the picker's close as on most successful robot runs.
  TWIST      45 deg about the palm normal through the pocket, hold 0.2 s, back (harvest_config twist)
  DETACH     the approach's recorded arm path played backwards for 8 cm of pocket travel at 0.03 m/s
  RETURN     arm-pose policy: staging back, READY; then the held check (the fruit in the pocket)
  HOME       READY -> via -> HOME
  DEPOSIT    the waist into [-15, 0] deg (only as far as needed), HOME -> deposit_start_q (scripted), the
             arm-pose policy to the drop (the basket point fixed to the ground, palm DOWN, fingers along the
             arm), the hand opens (1.5 s), the policy back to deposit start, HOME, the waist back.

The world is AppleGraspArmPose-v1's (the tree the head camera sees, a random fixed waist yaw per tree,
the perceived apple with the camera-ray bias, breakable stems on every fruit) + a basket under the drop.
A miss (no grasp / the stem held / nothing in the hand) tries the same apple again (up to --max_tries); a
fruit that came off the tree without being deposited gives that env a new tree once its arm is home.
The video ends when every env has deposited one apple (+ --tail_s), or at --max_s.

    ~/miniconda3/envs/env_isaaclab/bin/python -u scripts/play_harvest_robot.py --headless --num_envs 9 \\
        --video logs/videos/harvest_robot_sim.mp4
"""
import argparse
from collections import Counter as _Counter_tk
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--num_envs", type=int, default=9)
p.add_argument("--arm_policy", default=os.path.join(REPO, "logs/rsl_rl/apple_arm_pose/2026-10-19_13-31-55/exported/policy.pt"))
p.add_argument("--grasp", choices=["policy", "scripted"], default="scripted",
               help="scripted: the traditional close (most successful robot runs); policy: the robot command's "
                    "--grasp_mode policy (AppleGraspSpindle-v2 1499)")
p.add_argument("--grasp_policy", default=os.path.join(REPO, "envs/agents/best_weights/grasp_spindle_v2_1499.pt"))
p.add_argument("--speed", type=float, default=1.0,
               help="speed factor of the arm-pose policy limiter and the grasp limiter (the robot runs 0.3)")
p.add_argument("--grip_n", type=float, default=20.0)
p.add_argument("--grip_stop_n", type=float, default=30.0)
p.add_argument("--grasp_s", type=float, default=4.0)
p.add_argument("--close_delay_rand", type=float, nargs=2, default=None, metavar=("LO", "HI"),
               help="(close-gate data, 2026-12-24) extra wait before the FIRST close of a tree, uniform in [LO, HI] s; "
                    "logged with robot-available features at the close moment (IMU, arm encoders) -> CSV cg_*")
p.add_argument("--close_gate", default=None,
               help="(world-model close gate, 2026-12-24) JSON logistic model from logs/v7_work/close_gate.py: after the cup, close "
                    "the first time P(success | IMU + encoder features, wait so far) >= its threshold, or at --close_gate_max")
p.add_argument("--close_gate_max", type=float, default=1.5, help="longest extra wait the close gate may take, s")
p.add_argument("--close_gate_thr", type=float, default=None, help="override the model's threshold")
p.add_argument("--grasp_hold_s", type=float, default=2.0)
p.add_argument("--close_speed", type=float, default=0.8, help="(scripted) finger closing speed, rad/s")
p.add_argument("--close_force", type=float, default=1.0, help="(scripted) contact force that stops a finger, N")
p.add_argument("--squeeze", type=float, default=1.4,
               help="(scripted) how far past full closure the finger targets may go, rad")
p.add_argument("--close_mode", choices=["group", "wrap", "sync"], default="sync",
               help="(scripted; default sync since 2026-12-15: 53/80 vs group+pads 27/80) group: each finger's base and tip close together from the cup (the picker's close); "
                    "wrap: the base closes while the tip opens, the base stops on its proximal pad, then the tip closes "
                    "until its distal pad touches, then each finger holds on its pad force (user 2026-12-14); sync: all six "
                    "flexion joints move together from the cup to the calibrated pocket pose for the estimated radius "
                    "(--calib_pocket: each pad just touching an apple at the pocket), arriving at the same time, each "
                    "finger pushing the fruit toward the pocket; then every joint not yet on its pad closes on until "
                    "it touches, then the squeeze as wrap")
p.add_argument("--close_sense", choices=["ideal", "pads"], default="ideal",
               help="(scripted, group close) what stops / regulates the fingers: ideal = the sim's noiseless force on any "
                    "face of each finger link (default, as before); pads = the realistic pad readings (as the wrap close)")
p.add_argument("--wrap_touch_n", type=float, default=1.0,
               help="(wrap) sensed pad force that stops a joint, N (above the pads' 0.2-0.6 N dead band)")
p.add_argument("--wrap_tip_open", type=float, default=0.3,
               help="(wrap) the index/middle tip opens to this many rad from fully open while its base closes")
p.add_argument("--wrap_stall", type=float, default=0.25,
               help="(wrap) a joint this far (rad) behind its closing target is blocked (encoder fallback for a dead pad)")
p.add_argument("--wrap_max_lag", type=float, default=0.3,
               help="(wrap) a finger joint is never commanded more than this (rad) past its measured angle in the "
                    "closing direction: caps each joint's squeeze at hand_kp x lag (encoders only, works with a blind pad)")
p.add_argument("--sync_s", type=float, default=1.0, help="(sync) time for the joints to reach the pocket pose, s")
p.add_argument("--sync_r_noise", type=float, default=0.004,
               help="(sync) the apple radius the close uses = the true one + uniform noise of this half-width, m "
                    "(the detector's size estimate)")
p.add_argument("--sync_over", type=float, default=0.05,
               help="(sync) the joints aim this far (rad) past the pocket pose, so every pad presses")
p.add_argument("--sync_preload", type=float, default=0.2,
               help="(sync) once every finger touches, each joint closes this far (rad) past the angle it touched at and "
                    "stays there (no force loop on the pads: under-reading pads curl the tips to their limits)")
p.add_argument("--thumb_tip_extra", type=float, default=0.3,
               help="(sync) the thumb tip (thumb_2) aims this much (rad) further closed than the others, in the pocket "
                    "pose and in its preload, and may lag its encoder by this much more (a deeper tip wrap)")
p.add_argument("--thumb_tip_min", type=float, default=None,
               help="(sync) the thumb tip's preload target is at least this closed (rad, e.g. -0.75): small apples, "
                    "where the tip only touches the fruit's edge, get a deeper wrap; large ones are already past it")
p.add_argument("--thumb_tip_small_r", type=float, default=0.039,
               help="(sync) --thumb_tip_extra applies only to apples whose estimated radius is below this (m); 0 = all. "
                    "Default 0.3 rad below 39 mm (2026-12-15, 80 trees: 66/80 vs 61/80 without; +0.3 on every apple "
                    "61/80: large apples, whose tip already wraps, then slip or drop)")
p.add_argument("--calib_pocket", default=None,
               help="calibration only: the apple held still at the pocket (every tree's own radius), each finger's base "
                    "then tip closed slowly until its link touches the apple; the joint angles saved to this .npz, exit")
p.add_argument("--pad_realism", type=int, default=1,
               help="(wrap) 1: the pads read through the real-pad model (dead band, gain, noise, 3%% dead taxels)")
p.add_argument("--hold_n", type=float, default=25.0,
               help="(scripted) each finger group's contact force kept from the close until the release, N (the "
                    "picker's settle_and_hold: closes, then keeps every finger on its pressure)")
p.add_argument("--hand_kp", type=float, default=3.0,
               help="(scripted) hand joint stiffness, N*m/rad: the Dex3 SDK's grip mode (the sim's own 1.0 is its "
                    "rotate-mode-like default, which the grasp policy trained with)")
p.add_argument("--perceived_apple", action="store_true",
               help="aim at the perceived apple (the world's camera-ray bias); default: the true centre (perfect "
                    "perception: the fruit then sits between all three fingers)")
p.add_argument("--max_tries", type=int, default=3)
p.add_argument("--mj_dump", default=None,
               help="(MuJoCo validation bench, 2026-12-24) JSONL: per tree the scene (robot, trunk, apples + their stems, "
                    "camera bias, basket) and the plan events (aim, walks, every arm-policy goal, states) -> mj_harvest/")
p.add_argument("--retry_on_tree", type=int, default=0,
               help="(with --one_try 1) after a miss with the apple still hanging, this many more tries at it")
p.add_argument("--retry_min_left_s", type=float, default=20.0, help="(retry) only start a retry with this much time left")
p.add_argument("--one_try", type=int, default=1,
               help="1: ONE harvest episode per env (deposit or miss), the video ends when every env is done")
p.add_argument("--hand_friction", type=float, nargs=2, default=[1.2, 1.0],
               help="hand static, dynamic friction (the world randomizes 0.6-1.0 / 0.45-0.8; the Dex3 pads are rubber)")
p.add_argument("--reaim", type=int, default=0,
               help="1: if the apple is > 2.5 cm from the pocket when the reach ends (pushed, or stopped short), one more "
                    "arm-pose leg (2.5 s) to where it is now (a fresh detection)")
p.add_argument("--reach_hand", choices=["cup", "open"], default="cup",
               help="hand during the reach: the pregrasp cup (default) or fully open (harvest_config reach_hand)")
p.add_argument("--stems", choices=["magnet", "tree"], default="tree",
               help="magnet: every fruit on the lab replica apples' magnet attachment (pregrasp.MAGNET_STEM_PARAMS: "
                    "1-3 N pull beyond the weight, 0.5-1.5 N sideways); tree: the world's real-stem limits (15-25 N "
                    "pull, twist breaks at 41-92 deg: the 45 deg twist rarely detaches, the pull slips out of the "
                    "sim grip)")
p.add_argument("--stem_break_pull", type=float, nargs=2, default=[6.0, 10.0],
               help="the TARGET apple's straight-pull break force range, N (the tree's own 15-25 N, kept for the "
                    "neighbours, is beyond the sim Dex3 grip: median 12 N measured; 0 0 = the tree's)")
p.add_argument("--target_bend", type=float, nargs=2, default=[0.15, 0.25],
               help="the TARGET's sideways-bend break moment once held, N*m (the pull is mostly across the stem)")
p.add_argument("--stem_law", choices=["weaken", "li2016"], default="weaken",
               help="weaken: --stem_break_pull / --target_bend once the hand holds the target (benches up to 2026-12-28). "
                    "li2016: the measured law of envs/mdp/peduncle_law.py, the same during the whole episode for every "
                    "apple; a target knocked off before the close starts ends the episode as a miss (needs --hang 1)")
p.add_argument("--ik_balance", type=int, default=0,
               help="(--control ik on --loco) 1: like the picker's SM on the robot: the target in the leaning torso's frame (torso "
                    "camera), one re-detection after the waist turn that re-solves the same approach at that waist or aborts "
                    "the attempt, no correction during the motion, no stepping; the return with the apple at --carry_speed")
p.add_argument("--carry_speed", type=float, default=0.6, help="scripted moves with the apple in the hand, rad/s (robot 0.6)")
p.add_argument("--neighbour_bend", type=float, nargs=2, default=[0.5, 0.9],
               help="every stem's sideways-bend break moment, N*m (~7-13 N push at the fruit; the tree's own 0.25-0.45 "
                    "= 4-6 N let the reach knock neighbours off too easily)")
p.add_argument("--apples", type=int, nargs=2, default=[2, 5], help="apples per tree, min max (random per tree)")
p.add_argument("--apple_gap", type=float, default=0.10,
               help="neighbours kept only this far (surface to surface) from the apple to pick, m; every apple hangs "
                    "alone (no clusters; the world's own: clusters of 1-4 touching fruit, 6 cm between clusters, which "
                    "is also the sampler's limit for 5 apples in the reachable view)")
p.add_argument("--basket_xy", type=float, nargs=2, default=None,
               help="basket axis, env-local (default: under the robot's drop point, computed by --probe)")
p.add_argument("--probe", action="store_true", help="print the drop points and the basket position, then exit")
p.add_argument("--yaw_range", type=float, nargs=2, default=[-15.0, 15.0],
               help="each tree's fixed waist yaw range, deg (the world's -45..15: at the far right the trunk stands in "
                    "the basket)")
p.add_argument("--move_speed", type=float, default=1.2, help="scripted joint moves, rad/s (robot 0.6)")
p.add_argument("--twist_deg", type=float, default=0.0, help="twist before the pull, deg (robot 45; off: the sim's "
               "IK twist pulled apples out of the hand)")
p.add_argument("--pull_m", type=float, default=0.12, help="detach pull length, m (robot 0.08)")
p.add_argument("--pull_speed", type=float, default=0.08, help="detach pull speed, m/s (robot 0.03)")
p.add_argument("--close_hold_s", type=float, default=0.5, help="grip held this long after the close, s")
p.add_argument("--full_cycle", type=int, default=0,
               help="1: the robot's whole cycle (READY -> HOME -> waist -> deposit start, back HOME after the drop); "
                    "0: READY -> deposit start while the waist turns, the episode ends with the apple in the basket")
p.add_argument("--trunk_h", type=float, default=1.70, help="trunk height, m (the world's 2.0-2.5)")
p.add_argument("--trunk_h_range", type=float, nargs=2, default=None, help="trunk height drawn per tree, m (overrides --trunk_h)")
p.add_argument("--clusters", type=int, default=0,
               help="1: the world's own fruit clusters of 1-4 touching apples (the October 2026 grasp world); 0: every apple alone")
p.add_argument("--trunk_r_top", type=float, default=None,
               help="radius of the UPPER trunk segment (above the kink), m; default: the lower one (3 cm). The lab "
                    "tree: 0.015. Apples on that segment hang that much closer to the trunk axis")
p.add_argument("--trunk_collide", type=int, default=0,
               help="1: the trunk COLLIDES (kinematic capsules, envs/mdp/trunk_collider.py) and the bench logs every "
                    "robot-link / trunk contact per phase (trunk_* CSV columns); 0: visual-only trunk, as before")
p.add_argument("--hang", type=int, default=0,
               help="1: the LAB tree -- every apple hangs from its peduncle straight off the trunk, resting against the "
                    "bark, and swings (harvest.PendulumStem: rod to a pivot on the bark, gravity, the trunk collider); "
                    "implies --trunk_collide 1. 0: apples on short horizontal branches, as before")
p.add_argument("--spur", type=float, nargs=2, default=[0.0, 0.01],
               help="(hang) the pivot's distance from the bark (a short spur), m")
p.add_argument("--ped_collide", type=int, default=0,
               help="1 (user 2026-12-27, needs --hang): the peduncles collide (envs/mdp/peduncle_collider.py: 3 kinematic "
                    "capsules per stem, clear of the fruit and the bark; the robot's force on them swings the fruit)")
p.add_argument("--trunk_show", type=int, default=0, help="1: draw the trunk colliders (magenta), for checking")
p.add_argument("--trunk_sway", type=int, default=0,
               help="1: the trunk moves (implies --trunk_collide): above a hinge 0.45 m below the kink it is a spring-"
                    "damped articulation (base hinge --trunk_k, kink hinge --trunk_k_kink); hanging apples ride on it "
                    "(trunk_collider SWAY)")
p.add_argument("--trunk_k", type=float, default=3000.0,
               help="(sway) ground hinge stiffness, Nm/rad (staked / trellis-tied tree: 10 N at 1 m -> ~3 mm)")
p.add_argument("--trunk_k_kink", type=float, default=300.0,
               help="(sway) kink hinge stiffness, Nm/rad (the tied leader: 10 N 0.3 m above the kink -> ~3 mm)")
p.add_argument("--trunk_zeta", type=float, default=0.3, help="(sway) damping ratio of both hinges")
p.add_argument("--trunk_scale", type=float, nargs=2, default=[1.0, 1.0],
               help="(sway) trunk radius factor per tree, uniform (lower and upper segment together; each env keeps "
                    "its trunk for the run, drawn from --seed), e.g. 0.8 1.2")
p.add_argument("--trunk_k_range", type=float, nargs=2, default=[1.0, 1.0],
               help="(sway) stiffness factor per tree, log-uniform, base and kink drawn separately, e.g. 0.5 2")
p.add_argument("--trunk_zeta_range", type=float, nargs=2, default=None, help="(sway) damping ratio per tree, uniform")
p.add_argument("--aim_trunk_cost", type=float, default=0.0,
               help="(aim) > 0: the aim map's score loses this x max(0, palm approach . into the trunk): the fingers "
                    "wrap round the fruit's far side, so prefer approaches whose far side is not the bark")
p.add_argument("--aim_trunk_src", choices=["meas", "true"], default="meas",
               help="(aim) the trunk side for --aim_trunk_cost: meas = the detector's noisy bearing (+-25 deg, 7 %% mirrored, "
                    "25 %% unknown, as the v7 input); true = the simulator's trunk (not robot data)")
p.add_argument("--leg_brake", type=int, default=0,
               help="1: when a policy leg ends into CHECK the arm command brakes at the limiter's amax instead of "
                    "freezing at full speed, and CHECK waits for the arm to settle (qd < 0.15 rad/s, at most 1.5 s)")
p.add_argument("--pull_dir", choices=["path", "trunk"], default="path",
               help="the detach: path = back along the recorded approach (--detach_path); trunk = a straight pull of "
                    "--pull_m AWAY from the trunk (blended with straight back by --pull_trunk_w) and --pull_down_deg "
                    "down, by damped Jacobian steps with the palm orientation held (sim; as the regrasp moves)")
p.add_argument("--pull_down_deg", type=float, default=30.0, help="(pull_dir trunk) pull direction below horizontal")
p.add_argument("--pull_trunk_w", type=float, default=0.6,
               help="(pull_dir trunk) horizontal part: w x away-from-trunk + (1-w) x straight back along the approach")
p.add_argument("--lean_deg", type=float, nargs=2, default=[2.0, 7.0],
               help="lean of the upper trunk, deg (the world's 3-15)")
p.add_argument("--stand_h", type=float, default=0.42, help="height of the box under the basket, m (basket.py 0.58)")
p.add_argument("--open_s", type=float, default=0.8, help="the hand opens over this long at the basket (a snap-open "
               "flings the squeezed sim apple out)")
# ── 2026-11-13: the retrained chain (AppleArmPose-v5 fruit reach, AppleGraspArmPose-v2 grasp, the aim map) ──
p.add_argument("--belief_goal", type=int, default=None, help="1: the arm policy sees the REMEMBERED goal (no odometry: true goal + torso translation since the goal was set; envs/mdp/arm_pose_v8.py). Default: on for --arm_layout v8, off otherwise")
p.add_argument("--arm_layout", choices=["v1", "v5", "v6", "v65", "v7", "v8"], default="v1",
               help="v5: --arm_policy is an AppleArmPose-v5 export (37 inputs: + fruit flag + waist yaw; the robot's "
                    "shoulder-roll limit); the apple goal is a FRUIT goal")
p.add_argument("--stage", choices=["stop", "via", "none"], default="stop",
               help="the staging waypoint before the apple: a stop goal (the robot's), a pass-through goal, or none "
                    "(v5 comes in along the palm normal by itself)")
p.add_argument("--stage_back", type=float, default=None,
               help="the staging waypoint this far (m) straight back from the apple along the chosen palm normal (0: "
                    "the old rule, STAGE_RADIUS from the torso); the hand gets to the apple's height and line there. "
                    "Default: 0.12 with --arm_layout v6 (2026-12-15: 61/80 with --ready_back 0.5 vs 53/80 without), "
                    "else 0")
p.add_argument("--ready_back", type=float, default=None,
               help="the approach starts this fraction of the way from READY back to the HOME->READY via pose (0: "
                    "READY, the robot's; 1: the via pose): READY puts the hand 2-10 cm from the apple, the scripted "
                    "move in and the swing back to the staging point knock it. Default: 0.5 with --arm_layout v6, else 0")
p.add_argument("--stage_line", type=int, default=0,
               help="pass-through goals evenly spaced on the straight line staging -> apple, so the last leg stays on "
                    "the line (each a short arm-pose leg)")
p.add_argument("--detach_path", choices=["raw", "monotone"], default="raw",
               help="the pull's end pose on the recorded approach: raw = --pull_m of PATH LENGTH back (the jitter of a "
                    "reach that hovered at the goal uses it up: the hand hardly moves, 'the stem held'); monotone = "
                    "the first recorded pose --pull_m AWAY from the grasp pose (the robot's monotone-away samples)")
p.add_argument("--track", type=int, default=0,
               help="1: the head camera keeps tracking the apple (visible_tracking: ~10 Hz, latency, noise, missed "
                    "frames, hidden by the arm) and the apple goal follows it; 0: one detection before the reach")
p.add_argument("--learned_grasp", default=None,
               help="an AppleGraspArmPose-v2 export (65 in / 14 out): it drives the fingers AND small arm adjustments "
                    "from the reach's end until two fingers hold, then keeps the fingers while the arm pulls and carries "
                    "(overrides --grasp)")
p.add_argument("--learned_arm", type=int, default=0,
               help="(--learned_grasp) 1: the grasp policy's arm outputs move the arm (0.05 rad / unit) in the GRASP state; "
                    "0: fingers only (AppleGraspArmPose-v2 as trained)")
p.add_argument("--learned_hold", choices=["policy", "freeze_after_grasp", "freeze_after_detach"], default="policy",
               help="(--learned_grasp) who holds the fruit after the grip: the policy all the way to the basket, or the "
                    "fingers frozen at their last command once the grip is held / once the detach is over")
p.add_argument("--aim", default=None,
               help="aim map (.pt, scripts/build_aim_map.py): the waist yaw and the palm heading / tilt for each apple "
                    "are chosen from it before the reach (default: the tree's waist yaw, the palm along the torso -> "
                    "apple line)")
p.add_argument("--control", choices=["hybrid", "ik"], default="hybrid",
               help="ik: the ORIGINAL control as the IK baseline -- g1_fruits_picker's tree grasp solver (top_grasps, "
                    "TreeReachPolicy level approaches, waist yaw, neighbour clearance) + descent_q_waypoints (standoff -> "
                    "fruit) via robot_moves_server grasp_plan, played as joint paths; the return retraces the descent. "
                    "Grasp, twist, detach and deposit are the bench's own (the same for both controls)")
p.add_argument("--ik_attempts", type=int, default=7, help="--control ik: candidates the solver offers (the SM's verify_attempts)")
p.add_argument("--ik_standoff", type=float, default=0.09, help="--control ik: the descent's standoff (APPLE_PICKER_TREE_STANDOFF_M)")
p.add_argument("--ik_settle_s", type=float, default=1.0,
               help="--control ik: after the descent, wait until the arm is within 0.02 rad of the plan (the SM waits for "
                    "arrival), at most this long")
p.add_argument("--ik_gc_gain", type=float, default=0.05,
               help="--control ik: outer-loop gain per step on the joint error during the settle (0: none)")
p.add_argument("--ik_vmax", type=float, default=0.5, help="--control ik: peak joint speed on the descent, rad/s")
p.add_argument("--grasp_style", choices=["ours", "picker"], default="ours",
               help="picker (with --control ik): the g1_fruits_picker grasp -- approach with its hand_open_target, CLOSE = "
                    "ramp to its hand_close_target at close_speed 0.45 rad/s, hold 1.0 s (the fingers keep closing), then "
                    "LIFT = retrace the descent and back to READY (no twist / detach); apple_picker_config.json values")
p.add_argument("--aim_headings", type=float, nargs="+", default=None,
               help="(aim) the palm headings the aim map may choose, deg (default -45 .. 45 by 15)")
p.add_argument("--aim_tilts", type=float, nargs="+", default=None,
               help="(--aim) palm tilt candidates, deg (default: the map's -30 -15 0 15 30)")
p.add_argument("--aim_waist", type=int, default=1, help="(--aim) 0: keep the tree's waist yaw, choose only the palm direction")
p.add_argument("--skip_q", type=float, default=0.0,
               help="(--aim) skip an apple whose best predicted reach success (aim map Q, waist turn included) is "
                    "below this -- out of the arm's reach; counted as 'skipped: out of reach' (2026-11-14: 0.5)")
p.add_argument("--roll_down", type=int, default=0,
               help="1: after the grip the ARM-POSE POLICY turns the hand about the palm normal until the (closed) "
                    "fingers point to the ground (goal: same pocket, same normal, finger direction = down; as far "
                    "as it gets in its goal budget), then pulls back along the normal with the fingers still down "
                    "(a policy goal too) -- instead of the joint-space detach (user, 2026-11-14: bend the stem off, "
                    "the fruit cradled by the fingers)")
p.add_argument("--twist_away_deg", type=float, default=0.0,
               help="(--roll_down 1) first turn the hand this far about the palm normal the way the WRIST ROLL has "
                    "room (2026-11-14: the roll towards 'down' ends on the wrist roll limit after ~35 deg), to break "
                    "the stem by the twist; then ONE goal: back to fingers down while pulling back")
p.add_argument("--twist_joint", type=int, default=0,
               help="(--twist_away_deg) 1: the twist is a plain WRIST ROLL joint move of that many degrees (sim probe: "
                    "the v5 arm-pose policy keeps the wrist roll on its limit and turned the hand only ~20 of the "
                    "100 deg asked as a finger-direction goal), 1.5 rad/s; then the policy's return + pull goal")
p.add_argument("--grip_kp", type=float, default=0.0,
               help="> 0: once the grip is confirmed with the fruit in the pocket, the finger joints' stiffness (and "
                    "damping, same factor) ramps from the soft reach / close value (1.0 N m/rad) to this in 0.3 s; "
                    "back to soft at a miss and at the release (user, 2026-11-14: soft to touch the tree, rigid to "
                    "hold the fruit through the detach)")
p.add_argument("--csv", default=None, help="append one row per episode (outcome, geometry) to this CSV")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--diag", action="store_true", help="per-state motion stats (joint speed, lag, palm detour) at the end")
p.add_argument("--max_s", type=float, default=300.0, help="simulated seconds at most")
p.add_argument("--tail_s", type=float, default=2.0, help="recorded after the last env finished")
p.add_argument("--video", type=str, default=None, help="mp4, timed in simulated time (works headless)")
p.add_argument("--video_fps", type=int, default=25)
p.add_argument("--video_res", type=int, nargs=2, default=[1920, 1080])
p.add_argument("--cam_eye", type=float, nargs=3, default=None, help="relative to the centre of the env grid")
p.add_argument("--cam_lookat", type=float, nargs=3, default=None)
p.add_argument("--cam_move", type=int, default=1, help="(video) a moving camera: walk shot (left), wide (right front), close-up at the grasp")
p.add_argument("--cam_tau", type=float, default=0.45, help="(cam_move) smoothing time constant, s (2 stages: ~2 s to settle)")
p.add_argument("--cam_walk_eye", type=float, nargs=3, default=[0.3, 2.3, 1.0], help="(cam_move) walk shot, from the robot base")
p.add_argument("--cam_walk_look", type=float, nargs=3, default=[0.2, 0.0, 0.62])
p.add_argument("--cam_wide_eye", type=float, nargs=3, default=[1.6, -2.6, 1.0])
p.add_argument("--cam_wide_look", type=float, nargs=3, default=[0.2, -0.15, 0.55])
p.add_argument("--cam_close", type=float, nargs=3, default=[0.12, -0.72, 0.16], help="(cam_move) close-up eye from the apple")
p.add_argument("--cam_close_near", type=float, default=0.12, help="(cam_move) zoom in when the pocket is this close to the apple")
p.add_argument("--cam_env", type=int, default=None, help="(video) --cam_eye / --cam_lookat relative to this env's origin")
p.add_argument("--orchard_slot", choices=("gap", "end"), default="end", help="(--orchard_backdrop) where the bench tree goes in orchard row 2")
p.add_argument("--env_spacing", type=float, default=None, help="(video) metres between env origins (default 2.5): wider keeps the neighbours out of the walking shot; envs are independent, so results do not change")
p.add_argument("--video_overlay", type=int, default=1,
               help="1 (with --video): the pocket drawn on top (green ring, env 0), the head camera's own image in the "
                    "bottom-right corner (the pocket drawn there too) and a caption with the apple size and the state")
p.add_argument("--video_annot", type=int, default=0,
               help="1 (with --video_overlay): a panel naming the policies / controllers active in each phase")
p.add_argument("--video_cam_scale", type=float, default=1.5, help="the head camera inset's size x its 424x240 image")
p.add_argument("--regrasp", type=int, default=1,
               help="(sync) after the close, the apple's centre is fitted from the finger JOINT ANGLES alone (a sphere of "
                    "the estimated radius that every blocked finger touches and no link enters: hand collision hulls, "
                    "envs/assets/hand_collision_points.npz); a finger closed on air, or a fitted centre more than "
                    "--regrasp_tol off the pocket -> the fingers open a little (a missed finger to the cup), ONE "
                    "Jacobian (DLS) step moves the pocket onto the fitted centre, the sync close again. At most this "
                    "many times per apple (0 = fit and log only)")
p.add_argument("--grip_model", type=str, default=None,
               help="grip-quality world model (.pt, scripts/build_grip_model.py): P(the apple survives detach + carry + "
                    "deposit | the grasp as sensed right after the close); below --grip_q the hand regrasps (within --regrasp)")
p.add_argument("--grip_q", type=float, default=0.5)
p.add_argument("--grip_extra", type=int, default=0, help="regrasps the grip model may ask for beyond --regrasp")
p.add_argument("--regrasp_tol", type=float, default=0.015,
               help="(regrasp) with every finger on: the fitted centre this far (m, the --regrasp_axes components) from "
                    "--regrasp_target triggers too; a finger closed on air always triggers")
p.add_argument("--regrasp_target", type=float, nargs=3, default=[-0.013, 0.012, 0.001],
               help="(regrasp) where the apple centre sits in a GOOD grasp, palm frame from the pocket, m (x along the "
                    "fingers, y out of the palm, z to the index): the median of 54 deposited 3-finger grasps, 2026-12-16")
p.add_argument("--regrasp_axes", type=float, nargs=3, default=[1.0, 0.0, 1.0],
               help="(regrasp) per palm axis share of the correction: the fit is good along x / z (p90 5 / 3 mm) and "
                    "poor along y, out of the palm (p90 29 mm) -> y not corrected")
p.add_argument("--regrasp_open", type=float, default=0.25, help="(regrasp) each touching joint opens this much, rad")
p.add_argument("--regrasp_move_s", type=float, default=0.5, help="(regrasp) time of each Jacobian move, s")
p.add_argument("--regrasp_max_m", type=float, default=0.03, help="(regrasp) the largest correction, m")
p.add_argument("--block_lag", type=float, default=0.08,
               help="(fit) a joint this far (rad) behind its closing command, not at its joint limit, is blocked by "
                    "the fruit (encoders only)")
p.add_argument("--loco", default=None,
               help="FREE BASE: Unitree's whole-body locomotion policy (envs/assets/unitree_wholebody_loco.pt, from "
                    "unitree_sim_isaaclab) drives the 12 leg joints the whole time (balance during the reach / grasp / "
                    "carry), Unitree's leg gains and standing pose; the chain keeps the waist and arms")
p.add_argument("--walk", type=int, default=0,
               help="(loco) 1: an apple the aim map scores below --walk_q (out of the arm's space) -> the robot STEPS "
                    "first: the smallest base shift (grid, pelvis frame) the aim map scores >= --walk_q_goal, walked "
                    "OPEN LOOP as a velocity command with smooth ramps (the real LocoClient.SetVelocity), settle, "
                    "re-detect from HOME and re-aim (at most --walk_max steps); after the pull it walks back to where "
                    "it started (the basket stays put)")
p.add_argument("--walk_q", type=float, default=0.8)
p.add_argument("--walk_dist", type=float, default=0.52, help="(walk) also walk when the apple is farther than this from the shoulder (m)")
p.add_argument("--walk_dist_goal", type=float, default=0.48, help="(walk) the step aims at <= this from the shoulder")
p.add_argument("--walk_basket_clear", type=float, default=0.40, help="(walk) the pelvis stays >= this from the basket axis (m)")
p.add_argument("--walk_carry", type=int, default=1, help="(walk) the arm at READY while walking to the apple")
p.add_argument("--arm_start", choices=["home", "limp"], default="home", help="limp: the arm starts as logged at power-on, motors off")
p.add_argument("--arm_escape", choices=["roll", "direct"], default="roll", help="(limp) roll out first, or straight to HOME")
p.add_argument("--self_collide", type=int, default=0, help="1: robot self-collision on (hand vs legs)")
p.add_argument("--stand_style", choices=["box", "table"], default="table", help="the basket's stand: solid box or a table")
p.add_argument("--orchard_backdrop", type=int, default=0, help="the NOVA orchard as visual scenery around the bench tree (1 env)")
p.add_argument("--trace_dir", type=str, default=None, help="per-step trace npz of --trace_envs (documentation plots)")
p.add_argument("--trace_envs", type=int, nargs="*", default=[0])
p.add_argument("--walk_q_goal", type=float, default=0.9)
p.add_argument("--walk_max", type=int, default=2)
p.add_argument("--walk_v", type=float, nargs=2, default=[0.7, 0.6], help="(walk) forward / sideways speed, m/s")
p.add_argument("--apple_iters", type=int, default=0, help="(--loco) the apples' solver position iterations; 0: PhysX default (16)")
p.add_argument("--walk_vmin", type=float, default=0.6, help="(walk) minimum speed command while outside the stop radius (from a standstill the walker ignores commands under ~0.5 m/s)")
p.add_argument("--walk_ramp_s", type=float, default=0.5, help="(walk) speed ramp up / down time, s")
p.add_argument("--walk_settle_s", type=float, default=1.5, help="(walk) standing still before the re-detection, s")
p.add_argument("--walk_yaw_gain", type=float, default=2.0, help="(--loco *.npz, walk) heading hold: turn command per rad of yaw error")
p.add_argument("--loco_mask", default="", help="(--loco *.npz) DIAGNOSTIC: a = arm joints, w = waist shown to the leg policy at q0")
p.add_argument("--loco_hold", type=float, default=0.0, help="(--loco *.npz) station keeping between walks: twist per m of base error (0: off)")
p.add_argument("--loco_hold_db", type=float, default=0.03, help="(loco_hold) dead band, m")
p.add_argument("--loco_hold_v", type=float, nargs=2, default=[0.3, 0.25], help="(loco_hold) max vx vy, m/s")
# 2026-12-26 (user): keep the basket reachable without an outside position -- the walker drifted 23-53 cm and turned
# 13-57 deg on 3/48 trees and the drop point ended over the rim
p.add_argument("--hold_heading", type=float, default=0.0,
               help="(any --loco) outside walks, wz = gain x (the tree's start yaw - the IMU yaw), |wz| <= 0.4 rad/s (0: off)")
p.add_argument("--hold_heading_db", type=float, default=4.0, help="(hold_heading) dead band, deg")
p.add_argument("--ext_hold", type=float, default=0.0,
               help="(any --loco) STATION KEEPING from an EXTERNAL position estimate (an outside camera: not on the real "
                    "robot yet, planned): outside walks, (vx, vy) = gain x (hold point - estimated base), dead band "
                    "--ext_hold_db, at least --ext_hold_vmin when active (the walker ignores tiny commands); 0: off")
p.add_argument("--ext_hold_db", type=float, default=0.04, help="(ext_hold) m")
p.add_argument("--ext_hold_vmin", type=float, default=0.15, help="(ext_hold) m/s")
p.add_argument("--ext_noise", type=float, nargs=2, default=[0.015, 0.01],
               help="(ext_hold) the outside estimate's error: per-tree bias sigma, per-step noise sigma (m)")
p.add_argument("--odom", type=int, default=0,
               help="1: leg odometry (joint encoders = feet relative to the pelvis, + the IMU, anchored on the stance foot); "
                    "the deposit aims at the basket where the odometry believes it is (true basket + odometry error)")
p.add_argument("--dep_aim", type=int, default=0,
               help="1: the deposit waist yaw is the one (in --dep_waist_range, nearest the old rule) that brings the "
                    "believed basket within the arm's reach")
p.add_argument("--dep_waist_range", type=float, nargs=2, default=[-60.0, 15.0], help="(dep_aim) deg")
p.add_argument("--dep_ok", type=float, default=0.06,
               help="(dep_aim) the basket counts as reachable when the drop point is pulled in by at most this (m): the old "
                    "waist rule is kept then (the nominal basket point is ~2-4 cm beyond max_reach_m already)")
p.add_argument("--dep_walk_max", type=int, default=2, help="(dep_walk) walk-backs per apple")
p.add_argument("--dep_walk_min", type=float, default=0.08, help="(dep_walk) only when the odometry moved at least this (m)")
p.add_argument("--carry_up", type=int, default=0,
               help="1 (user 2026-12-26): after the pull the arm-pose policy turns the palm UP where the hand is, carries "
                    "the apple palm up (waist turning) to the drop point over the basket, then the wrist roll (+ shoulder "
                    "yaw if needed, the arm nearly straight) turns the palm down and the hand opens")
p.add_argument("--flip_mode", choices=["joint", "policy"], default="joint",
               help="(carry_up) the palm-down turn over the basket: joint = the wrist roll (+ shoulder yaw) by a scripted "
                    "joint move (the apple's landing point corrected first); policy = a second arm-pose goal at the same "
                    "drop point with the palm DOWN (the pocket stays over the basket), then the usual release")
p.add_argument("--carry_mode", choices=["far", "close"], default="far",
               help="(carry_up) far = palm up where the hand is after the pull; close (user 2026-12-26) = palm up at "
                    "--carry_pose near the body (moves with the torso), settle there, then reach the basket")
p.add_argument("--carry_angle", type=float, default=180.0,
               help="(carry_up, carry_mode close) the palm's turn from palm-down in the carry pose, deg: 180 = palm up "
                    "(as before); 90 = lateral (palm facing the body's left, i.e. medially for the right hand); 120 (user "
                    "2026-12-27) = lateral tilted 30 deg up. Below 179 the deposit reach itself turns the palm DOWN at the "
                    "drop point (arm-pose policy goal, as the default deposit) and the hand opens there")
p.add_argument("--carry_pose", type=float, nargs=3, default=[0.25, 0.0, -0.25],
               help="(carry_mode close) the pocket from the right shoulder, torso frame (m): forward, left, up")
p.add_argument("--carry_vscale", type=float, default=1.0,
               help="joint speed (and sqrt acceleration) scale of the arm policy in RETURN / carry / deposit "
                    "(0.5 = 0.6 rad/s, about the pull's speed)")
p.add_argument("--carry_leg_timeout", type=float, default=1.0,
               help="(carry_up) the policy's carry-pose and deposit legs get this many times the usual goal budget "
                    "(the deposit leg covers the whole carry-pose -> basket distance at the --carry_vcap speed)")
p.add_argument("--carry_vcap", type=float, default=0.0,
               help="(m/s, 0 = off) palm speed cap in the policy carry legs (carry_up / settle / deposit): the arm "
                    "policy's joint speed limit is scaled down while the MEASURED palm speed is above it (feedback, "
                    "x0.85 per step over, x1.03 back under; floor 0.15)")
p.add_argument("--release_mode", choices=["flip", "tilt"], default="flip",
               help="(carry_up) flip = palm down (--flip_mode); tilt = the wrist roll tilts the palm ~90 deg sideways "
                    "toward the basket centre and the hand opens")
p.add_argument("--tilt_s", type=float, default=1.5, help="(release_mode tilt) s")
p.add_argument("--walk_arm_close", type=int, default=0,
               help="1: station keeping / heading commands only while the arm is tucked or in the carry pose (never "
                    "with the arm stretched)")
p.add_argument("--dep_retry", type=int, default=0,
               help="no release while the pocket is more than accept_m from the drop point: recompute the drop point "
                    "from the current pose and send the same goal again, at most this many times per apple (0: off)")
p.add_argument("--flip_s", type=float, default=2.0, help="(carry_up) the palm-down turn over the basket, s")
p.add_argument("--flip_nz", type=float, default=-0.5,
               help="(carry_up) the hand opens only once the MEASURED palm normal . up is below this (or 1.5 s after the "
                    "command ended): the wrist lags the command and opening while it swings flings the apple")
p.add_argument("--dep_walk", type=float, default=0.0,
               help="(--odom, a walker) if the basket is still this far (m) out of reach at the best waist yaw, walk "
                    "back to the odometry's tree start before the deposit (0: off)")
p.add_argument("--robot_start_dx", type=float, default=0.0, help="(--loco, demo) the robot spawns this far along x (m; negative = farther from the tree, so it walks to the apple)")
p.add_argument("--demo_reach", type=float, nargs=2, default=None, help="(demo video) target apples this far from the shoulder (m), e.g. 0.53 0.60: out of reach, so the robot walks")
p.add_argument("--loco_iters", type=int, default=4, help="(--loco *.npz) the robot's solver position iterations")
p.add_argument("--loco_cmd", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="(loco) walk command vx vy yaw-rate")
p.add_argument("--robot_twist", type=int, default=1,
               help="1: before the pull, the ROBOT's twist (toy_harvest.ToyHarvest.twist: 45 deg about the palm normal "
                    "through the pocket, else 25, the direction with the most joint room, DLS on the URDF, body-checked, "
                    "quintic at 0.8 rad/s, hold 0.2 s, back), served by scripts/robot_moves_server.py (robot python)")
p.add_argument("--body_check", type=int, default=1,
               help="1: every Jacobian move (regrasp, push-in) is checked against the robot's body cover first "
                    "(g1_fruits_picker body_collision via scripts/robot_moves_server.py); a colliding step is halved, "
                    "twice, then skipped")
p.add_argument("--move_vmax", type=float, default=0.6,
               help="peak joint speed of the scripted Jacobian moves and the pull, rad/s (the robot's moves.speed_rad_s)")
p.add_argument("--goal_deep", type=float, default=0.0,
               help="the reach's apple goal this far (m) PAST the detected apple along the approach normal: the "
                    "apple starts closer to the palm (2026-12-16: good grasps sat 1.2 cm out of the pocket, failures 2-4 cm)")
p.add_argument("--push_in", type=float, default=0.025,
               help="(sync) > 0: after the close (and any regrasp), the palm pads reading nothing (sum <= --curl_palm_n) "
                    "= the apple is not against the palm: the fingers loosen (--regrasp_open), the palm advances along "
                    "its normal up to this far (m; Jacobian steps), stopping early once the palm pads read, then the sync "
                    "close again. Once per apple. Safe without the pads: a seated apple just swings with the hand. "
                    "2026-12-16, 80 trees: 69/80 vs 62/80 without (detach slips 10 -> 1); 0 = off")
p.add_argument("--curl", type=int, default=0,
               help="(sync) after the close (and any regrasp): CURL-IN, the proximal joints (index_0, middle_0, "
                    "thumb_1) curl on while the tips keep their preload, to draw the apple into the palm; each "
                    "proximal joint stops when it stalls (its encoder lag --curl_stall over its lag at the start), all "
                    "stop on palm pad force, --curl_max, or a tip running free (lost the apple)")
# (curl, 2026-12-16 seed 11: no gain, 13/16 either way: the proximal joints stall at once and the apple slides to the
#  wrist, not into the palm -- left off)
p.add_argument("--curl_max", type=float, default=0.4, help="(curl) the most each proximal joint curls on, rad")
p.add_argument("--curl_speed", type=float, default=0.4, help="(curl) proximal curl speed, rad/s")
p.add_argument("--curl_stall", type=float, default=0.06, help="(curl) proximal joint lag increase = stalled, rad")
p.add_argument("--curl_palm_n", type=float, default=0.5, help="(curl) palm pads (sum, sensed) over this = in the palm, N")
p.add_argument("--curl_tip_max", type=float, default=0.5,
               help="(curl) a tip joint that closes this far during the curl ran free off the apple: stop, rad")
p.add_argument("--curl_joints", nargs="+", default=["index_0", "middle_0", "thumb_1"], help="(curl) joints that curl")
p.add_argument("--stop_after_pull", action="store_true",
               help="end the run once every env's pull is over (apple detached in the hand, or a failure): reach, "
                    "pregrasp, grasp and pull only, for short videos (no return / deposit; the CSV counts it as not deposited)")
p.add_argument("--apple_r_mm", type=float, default=None, help="every apple this radius (mm) instead of 32-48 at random")
p.add_argument("--robot_info", type=int, default=0,
               help="1 (user 2026-12-29: nothing the real robot does not have): every decision uses only the head camera's "
                    "sightings (when the arm does not cover the fruit), encoders, IMU, leg odometry and the pads. One sighting "
                    "before the reach, kept in the torso frame (it drifts with the body); arrival, the fruit in the hand "
                    "(finger command - encoder), the pull's end, retries and walks are the robot's belief, not the sim's truth")
p.add_argument("--reach_odom", type=int, default=0,
               help="(--robot_info) 1: the remembered fruit is also corrected by the leg odometry (encoders + IMU)")
p.add_argument("--odom_noise", type=float, default=0.0,
               help="(a walker) error added to the leg odometry (cm): the MEDIAN size of its change during a 4 s reach. Slow (2 s), "
                    "its scale drawn per tree (log-normal 0.7, so the 90 %% value is 3x the median). 0.4 = the gap between the IMU and "
                    "the leg kinematics in the October robot logs. Used by the reach, the return and the basket")
p.add_argument("--keep_hold", type=float, default=0.0,
               help="(N) after a close, when all three fingers are blocked and each one's pads read more than this, the hand is NOT "
                    "opened again to re-centre (no regrasp, no push-in). 0 = off")
p.add_argument("--pull_arc", type=float, default=0.0,
               help="(deg) TILT the fruit before pulling (Li et al. 2016: the peduncle holds ~26 N straight, ~5 N at 30 deg, and lets "
                    "go by bending alone at 30-71 deg): the palm carries the fruit back and up on a circle around the estimated "
                    "peduncle top, by this angle, instead of the twist + straight pull. 0 = off")
p.add_argument("--arc_stem", type=float, default=0.023, help="(--pull_arc) assumed peduncle length, m")
p.add_argument("--arc_beta", type=float, default=30.0, help="(--pull_arc) assumed lean of the hanging peduncle, deg")
p.add_argument("--reach_thumb", type=float, default=None,
               help="rad: thumb_1 during the reach (default the cup's 0.15, the thumb points ahead of the palm and hit the fruit first; "
                    "0.6 = open); the cup is taken at the pregrasp")
p.add_argument("--reach_fingers", type=float, default=None, help="rad: index_1 / middle_1 during the reach (cup 1.4, 0 = open)")
p.add_argument("--keep_two", type=int, default=0,
               help="(--keep_hold) 1: the thumb and ONE other finger holding (blocked, pads) with the fruit within 3 cm of the pocket are "
                    "enough not to open the hand again")
p.add_argument("--no_reopen", type=int, default=0,
               help="1: a hand whose thumb and one finger are blocked (encoders) is never opened again for a regrasp or a push-in")
p.add_argument("--seat_in", type=float, default=0.0,
               help="m, > 0: before the first close, with the hand in its cup, the palm advances along its normal up to this far "
                    "and stops as soon as the palm pads read")
p.add_argument("--hold_follow", type=float, default=0.0,
               help="(sync) > 0: from the close to the release, a finger (index / middle) whose two joints together lag their "
                    "command by less than this times --sync_preload presses on nothing: it closes on at --hold_follow_speed "
                    "until it does (encoders only)")
p.add_argument("--hold_follow_speed", type=float, default=0.5, help="(--hold_follow) rad/s")
p.add_argument("--pull_straight", type=int, default=0, help="1: no twist and no tilt, only the pull back along the approach")
p.add_argument("--stage_extra", type=float, default=0.0,
               help="the staging point this much (m) farther back along the approach (its advance rule is kept): the policy's first "
                    "leg swings past it and knocked fruits off")
p.add_argument("--held_lag", type=float, default=None,
               help="(--robot_info) the apple is in the hand while the finger joints lag their closing command by more than this "
                    "in total (rad; default --sync_preload) and the fingers are less than --held_travel closed")
p.add_argument("--held_travel", type=float, default=0.85,
               help="(--robot_info) mean closing travel from which the hand is empty (harvest_config.json grasp_check.travel_empty)")
p.add_argument("--october", type=int, default=0,
               help="(--robot_info) 1: the system as last run on the robot (2026-10-21), 2026-12-30 bench: the learned grasp sees the "
                    "REMEMBERED fruit, not the true one; held or not is decided only at READY, by the camera; the basket "
                    "is where it was relative to the body (no odometry); the robot's right shoulder-roll limit also with --arm_layout v1")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.robot_info:
    assert not (args.carry_up or args.roll_down or args.curl or args.track or args.reaim or args.ext_hold or args.loco_hold), \
        "--robot_info: those options still read the sim's truth"
    assert args.pull_dir == "path" and args.robot_twist, "--robot_info needs --pull_dir path --robot_twist 1"
    if args.held_lag is None:
        args.held_lag = args.sync_preload
    args.belief_goal = 0                              # the belief is in the goal itself (goals_update), not only in the policy's input
_V6 = args.arm_layout in ("v6", "v65", "v7", "v8")
if args.belief_goal is None:
    args.belief_goal = int(args.arm_layout == "v8")
if args.arm_layout == "v8":
    REACH_LAYOUT = "arm_pose_v8"
elif args.arm_layout in ("v6", "v65") and args.belief_goal:
    REACH_LAYOUT = "arm_pose_v6_belief"
else:
    REACH_LAYOUT = {"v5": "arm_pose_v5", "v6": "arm_pose_v6", "v65": "arm_pose_v6", "v7": "arm_pose_v7"}.get(args.arm_layout, "arm_pose")     # v65: v6 inputs retrained on the staked tree; v7: + trunk bearing
if args.stage_back is None:
    args.stage_back = 0.12 if _V6 else 0.0
if args.ready_back is None:
    args.ready_back = 0.5 if _V6 else 0.0
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

sys.path.insert(0, REPO)
os.chdir(REPO)
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul  # noqa: E402

import envs  # noqa: E402,F401
from envs.apple_arm_pose_env_cfg import POCKET  # noqa: E402
from envs.apple_grasp_arm_pose_env_cfg import AppleGraspArmPoseEnvCfg  # noqa: E402
from envs.apple_grasp_arm_pose_v2_env_cfg import AppleGraspArmPoseV2EnvCfg  # noqa: E402
from envs.apple_reach_visible_v2_env_cfg import SHOULDER_ROLL_MAX  # noqa: E402
from envs.mdp import arm_pose_fruit as apf  # noqa: E402
from envs.apple_grasp_env_cfg import RIGHT_ARM_JOINTS  # noqa: E402
from envs.apple_grasp_tree_env_cfg import HandOnlyObservationsCfg  # noqa: E402
from envs.apple_reach_spindle_env_cfg import ARM_TARGET_CLIP, REACH_HAND_PRESHAPE  # noqa: E402
from envs.mdp import apple_tree as at  # noqa: E402
from envs.mdp import arm_pose as ap  # noqa: E402
from envs.mdp import basket as bk  # noqa: E402
from envs.mdp import grasp_autoplay as ga  # noqa: E402
from envs.mdp import harvest as hv  # noqa: E402

HC = json.load(open(os.path.join(REPO, "sim2real", "harvest_config.json")))
HOME_Q = HC["home_q"]
READY_Q = [-0.15, -0.15, -0.15, 0.5, 0.0, 0.0, 0.0]          # reach_io.HOME_Q (harvest_config ready_q null)
VIA_Q = HC["home_ready_via"]
DEP_Q = HC["deposit_start_q"]
MOVE_SPEED = args.move_speed
BASKET = HC["basket"]
TWIST = {**HC["twist"], "deg": args.twist_deg}
DETACH = {**HC["detach"], "pull_speed_m_s": args.pull_speed, "pull_m": args.pull_m}
REACH_HAND = HC["reach_hand"]
# arm_pose_io / toy_arm_pose / toy_harvest constants
STAGE_RADIUS, MIN_STAGE_BACK = 0.24, 0.08
STAGE_ADV_D, STAGE_ADV_DEG, STAGE_ADV_S = 0.05, 30.0, 2.4
FRUIT_LAYOUT = args.arm_layout in ("v5", "v6", "v65", "v7", "v8")      # v5 / v6: fruit-aware arm policies (v6: 34 inputs, no flags)
WAYPOINT_TIMEOUT = (5.0 if FRUIT_LAYOUT else 4.0) / args.speed     # the policies' own goal budgets
TRACK = dict(pos_tol=0.02, ang_tol_deg=15.0, finger_tol_deg=25.0, speed_tol=0.08, hold_time=0.2,
             via_pos_tol=0.03, via_ang_tol_deg=25.0)
GRASP_MAX_ERR = 0.05
CLOSE_HOLD_S, RELEASE_S = args.close_hold_s, 1.5
LEAVE = 0.06                    # fruit this far from the pocket = not in the hand
ARM_VMAX, ARM_AMAX = 1.2, 5.0   # the arm-pose policy's limiter (reach_io "arm_pose" layout), braking
WAIST_SPEED = math.radians(30.0)

# ── env ──
from envs import apple_grasp_tree_env_cfg as tree_cfg_mod  # noqa: E402

tree_cfg_mod.APPLES_PER_TREE = args.apples[1]                 # read by the scene / event cfgs below
LEARNED = args.learned_grasp is not None
if LEARNED:
    args.grasp = "policy"
NEW_CHAIN = FRUIT_LAYOUT or LEARNED or bool(args.track) or bool(args.october)
if NEW_CHAIN:
    # the world of the retrained chain: + camera tracking, the fruit-in-pocket input zero once held
    os.environ.setdefault("ARM_POSE_V5_POLICY", args.arm_policy if args.arm_layout == "v5" else "")
    cfg = AppleGraspArmPoseV2EnvCfg()
    if not FRUIT_LAYOUT:
        base = AppleGraspArmPoseEnvCfg()
        for k in ("reach_policy_path", "reach_obs_layout", "reach_arm_pose", "clip"):
            setattr(cfg.actions.right_arm, k, getattr(base.actions.right_arm, k))
    else:
        cfg.actions.right_arm.reach_policy_path = args.arm_policy
        if _V6:
            cfg.actions.right_arm.reach_obs_layout = REACH_LAYOUT
    cfg.events.arm_ready_start = AppleGraspArmPoseEnvCfg().events.arm_ready_start
    cfg.actions.right_arm.scale = 0.05                     # this script drives the arm through that action (the task: 0)
    cfg.events.camera_tracking_reset.params["frozen_prob"] = 0.0 if args.track else 1.0
    cfg.curriculum.handoff = None
    cfg.events.record_handoff = None
else:
    cfg = AppleGraspArmPoseEnvCfg()
cfg.scene.num_envs = args.num_envs
if args.env_spacing:
    cfg.scene.env_spacing = args.env_spacing
cfg.seed = args.seed
cfg.episode_length_s = 1.0e5
for name in list(vars(cfg.terminations)):
    if not name.startswith("_"):
        setattr(cfg.terminations, name, None)
cfg.terminations.next_apple = TerminationTermCfg(func=at.next_apple_requested)
cfg.events.release_stem_and_load = None                  # the training's twist / pull load
cfg.events.reset_arm_jitter = None
cfg.events.friction_hand.params.update(static_friction_range=(args.hand_friction[0],) * 2,
                                       dynamic_friction_range=(args.hand_friction[1],) * 2)
cfg.events.randomize_tree.params["yaw_range_deg"] = tuple(args.yaw_range)
if args.demo_reach:                              # (demo) target apples just out of the arm's reach: the robot walks first
    for _k in ("seed_envelope", "member_envelope"):
        _e = dict(cfg.events.randomize_tree.params[_k])
        _e["reach_min"], _e["reach_max"] = args.demo_reach
        cfg.events.randomize_tree.params[_k] = _e
    cfg.events.randomize_tree.params["workspace_map"] = None
cfg.events.randomize_tree_geometry.params["trunk_height_range"] = tuple(args.trunk_h_range or (args.trunk_h, args.trunk_h))
cfg.events.randomize_tree.params["spindle"] = {**cfg.events.randomize_tree.params["spindle"],
                                               "lean_deg": tuple(args.lean_deg)}
TRUNK_R_LOW = float(cfg.events.randomize_tree.params["spindle"]["trunk_radius"])
TRUNK_R_TOP = TRUNK_R_LOW if args.trunk_r_top is None else float(args.trunk_r_top)
if args.trunk_r_top is not None:
    cfg.events.randomize_tree.params["spindle"]["trunk_radius_top"] = TRUNK_R_TOP
    if getattr(cfg.scene, "tree_trunk_top", None) is not None:
        cfg.scene.tree_trunk_top = cfg.scene.tree_trunk_top.replace(
            spawn=cfg.scene.tree_trunk_top.spawn.replace(radius=TRUNK_R_TOP))
if args.hang:
    cfg.events.randomize_tree.params["spindle"].update(hang=True, spur_range=tuple(args.spur))
    # the peduncle drawn a bit thicker (4 mm radius, visual only: stems have no collider) in a light olive green
    # that stands out against the bark
    import isaaclab.sim as _su3
    for _k, _v in list(vars(cfg.scene).items()):
        if _k.startswith("apple_stem") and _v is not None:
            setattr(cfg.scene, _k, _v.replace(spawn=_v.spawn.replace(
                radius=0.004, visual_material=_su3.PreviewSurfaceCfg(diffuse_color=(0.55, 0.65, 0.18), roughness=0.8))))
    args.trunk_collide = 1
if args.trunk_sway:
    args.trunk_collide = 1
TRUNK = bool(args.trunk_collide)
from envs.mdp import arm_pose_trunk as apt  # noqa: E402
if TRUNK:
    from envs.mdp import trunk_collider as TKC
    from isaaclab.managers import EventTermCfg as _ETC
    TRUNK_SCALES = None
    if args.trunk_sway and tuple(args.trunk_scale) != (1.0, 1.0):
        TRUNK_SCALES = [round(float(x), 3) for x in
                        np.random.RandomState(args.seed + 9173).uniform(args.trunk_scale[0], args.trunk_scale[1], args.num_envs)]
        cfg.events.randomize_tree.params["spindle"]["radius_scale_env"] = TRUNK_SCALES
    TRUNK_KINKS = None
    if args.trunk_sway:
        # each env's trunk is built with its hinge at the ground and its kink hinge at ITS kink: draw the kinks now
        _kr = cfg.events.randomize_tree.params["spindle"]["kink_range"]
        TRUNK_KINKS = [round(float(x), 3) for x in
                       np.random.RandomState(args.seed + 9174).uniform(_kr[0], _kr[1], args.num_envs)]
        cfg.events.randomize_tree.params["spindle"]["kink_env"] = TRUNK_KINKS
    TKC.add_to_scene(cfg.scene, TRUNK_R_LOW, TRUNK_R_TOP, visible=bool(args.trunk_show),
                     sway=(dict(k_base=args.trunk_k, k_kink=args.trunk_k_kink, zeta=args.trunk_zeta, scales=TRUNK_SCALES,
                                kinks=TRUNK_KINKS,
                                k_range=tuple(args.trunk_k_range),
                                zeta_range=tuple(args.trunk_zeta_range) if args.trunk_zeta_range else None)
                           if args.trunk_sway else None))
    # declared last -> runs after randomize_tree (same "reset" mode, declaration order)
    cfg.events.place_trunk_collider = _ETC(func=TKC.place, mode="reset")
sp = dict(cfg.events.randomize_tree.params.get("stem_params") or {})
if args.stems == "magnet":
    from envs.mdp.pregrasp import MAGNET_STEM_PARAMS
    sp.update(MAGNET_STEM_PARAMS)
sp["break_bend"] = tuple(args.neighbour_bend)
if args.stem_law == "li2016":
    assert args.hang and args.one_try and args.stems == "tree", "--stem_law li2016 needs --hang 1 --one_try 1 --stems tree"
    sp.update(law="li2016", law_seed=args.seed)
if not args.clusters:
    cfg.events.randomize_tree.params.update(cluster_sizes=(1,), cluster_weights=(1.0,))      # no touching clusters
print("[harvest sim] tree cfg", {k: v for k, v in cfg.events.randomize_tree.params.items() if k in (
    "cluster_sizes", "cluster_weights", "cluster_gap", "sep_min", "yaw_range_deg", "n_apples", "stem_length_range", "spindle")},
    "stem", sp, "trunk h", cfg.events.randomize_tree_geometry.params["trunk_height_range"], flush=True)
cfg.events.randomize_tree.params["stem_params"] = sp
cfg.events.randomize_tree.params["new_tree_each_reset"] = False
cfg.events.reset_reach_grasp_phase.params.update(
    stem_release_schedule=None, stem_release_time_range=None, release_on_latch=False, shaping_grace_s=None)
# this script drives the arm from the first step: the "hand-off" right away
cfg.events.update_reach_grasp_phase.params.update(handoff_mode="fixed", handoff_time_s=1e-3)
# the grasp policy's 44 inputs as their own group (the env's own policy group is the 65-input one)
cfg.observations.grasp = HandOnlyObservationsCfg.PolicyObs()
if args.basket_xy is not None:
    bk.CENTER_XY = tuple(args.basket_xy)
else:
    bk.CENTER_XY = (0.0, -0.60)                          # under the drop point (--probe: waist 0 and -15 both y -0.60)
# a shorter stand, the basket itself unchanged (its heights are module constants derived from the stand)
bk.STAND_SIZE = (bk.STAND_SIZE[0], bk.STAND_SIZE[1], args.stand_h)
bk.STAND_STYLE = args.stand_style
bk.FLOOR_Z = bk.STAND_SIZE[2] + bk.FLOOR_THICKNESS
bk.RIM_Z = bk.FLOOR_Z + bk.DEPTH
if not args.probe:
    bk.add_to_scene(cfg.scene)
if args.grasp == "scripted" and not args.learned_grasp:
    cfg.scene.robot.actuators["right_hand"].stiffness = args.hand_kp
if args.orchard_backdrop:
    # the NOVA commercial orchard as SCENERY (visual only, no colliders): the bench's tree, apples, stems and physics
    # are unchanged; the robot stands in the alley facing a row, the bench tree in a gap of that row
    from envs.mdp import orchard as ORCH
    from isaaclab.assets import RigidObjectCfg as _ROC
    import isaaclab.sim as _su2
    ORCH.build_usd()
    cfg.scene.orchard = _ROC(
        prim_path="{ENV_REGEX_NS}/Orchard",
        spawn=_su2.UsdFileCfg(usd_path=ORCH.USD_PATH,
                              rigid_props=_su2.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                              collision_props=_su2.CollisionPropertiesCfg(collision_enabled=False)),
        init_state=_ROC.InitialStateCfg(pos=(0.0, 0.0, -50.0)))
    cfg.scene.ground.spawn.visible = False
if args.self_collide:
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
LEGPOL = bool(args.loco) and args.loco.endswith(".npz")      # the HAU leg policy (g1-leg-policy-), envs/mdp/leg_policy_loco.py
if args.loco:
    from envs.mdp import unitree_loco as ULOCO
    if LEGPOL:
        from envs.mdp import leg_policy_loco as LEGP
        LEGP.configure_robot(cfg.scene.robot, args.loco, solver_iters=args.loco_iters)
    else:
        ULOCO.configure_robot(cfg.scene.robot)
    if args.robot_start_dx:                      # (demo) the robot starts this far along x (negative: back from the tree)
        _p = cfg.scene.robot.init_state.pos
        cfg.scene.robot.init_state.pos = (_p[0] + args.robot_start_dx, _p[1], _p[2])
    # Unitree's wholebody task physics for the feet: ground friction 1.0 with "max" combine (that mode wins only for
    # contacts with the ground: the hand / apple friction is unchanged), their friction correlation distance and bounce
    import isaaclab.sim as _su
    cfg.scene.ground.spawn.physics_material = _su.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                                                                      friction_combine_mode="max")
    cfg.sim.physx.friction_correlation_distance = 0.00625
    cfg.sim.physx.bounce_threshold_velocity = 0.01
    # the robot runs at Unitree's 4 position iterations (the walker needs them). The apples are left at PhysX's
    # rigid-body default (16; their contact pairs use the higher count): 2026-12-18 seed 11, setting them to 8 cost
    # 3/16, to 4 -> 1/16 deposited. --apple_iters > 0 overrides.
    for _k, _v in vars(cfg.scene).items():
        if args.apple_iters > 0 and _k.startswith("apple") and hasattr(getattr(_v, "spawn", None), "rigid_props") and _v.spawn.rigid_props is not None:
            _v.spawn.rigid_props.solver_position_iteration_count = args.apple_iters
if args.apple_r_mm is not None:
    cfg.events.randomize_tree_geometry.params["radius_range"] = (args.apple_r_mm / 1000.0,) * 2
OVERLAY = bool(args.video) and bool(args.video_overlay)
OV = int(args.cam_env or 0)   # the env the overlay describes (the one the camera follows)
if OVERLAY:
    from envs.apple_reach_visible_env_cfg import CAMERA_D435I
    from envs.mdp.visible_reach import head_camera_sensor_cfg
    cfg.scene.head_camera_image = head_camera_sensor_cfg(CAMERA_D435I)
if args.video:
    cfg.viewer.resolution = tuple(args.video_res)
PED_N = 0
if args.ped_collide and args.hang:
    from envs.mdp import peduncle_collider as PCOL
    PED_N = int(args.apples[1])
    PCOL.add_to_scene(cfg.scene, PED_N, TKC.LINKS)
env = gym.make("AppleGrasp-v1", cfg=cfg, render_mode="rgb_array" if args.video else None).unwrapped
if PED_N:
    PCOL.install(env, PED_N)
if os.environ.get("LOCO_CFG_DUMP"):
    _rc = cfg.scene.robot
    print("[cfgdump] sim", cfg.sim, flush=True)
    for _k, _v in vars(cfg.scene).items():
        if not _k.startswith("_") and _v is not None:
            print("[cfgdump] scene", _k, type(_v).__name__, getattr(getattr(_v, "spawn", None), "__class__", type(None)).__name__,
                  getattr(getattr(_v, "init_state", None), "pos", None), flush=True)
    print("[cfgdump] artic", _rc.spawn.articulation_props, "\n[cfgdump] rigid", _rc.spawn.rigid_props, flush=True)
    for _k, _a in _rc.actuators.items():
        print("[cfgdump] act", _k, _a.joint_names_expr, "kp", _a.stiffness, "kd", _a.damping, "arm", _a.armature, flush=True)
    for _k, _e in vars(cfg.events).items():
        if _e is not None and not _k.startswith("_"):
            print("[cfgdump] event", _k, getattr(_e, "mode", None), getattr(getattr(_e, "func", None), "__name__", None), flush=True)
N, dev, dt = env.num_envs, env.device, env.step_dt
robot = env.scene["robot"]
apple = env.scene["apple"]
arm = env.action_manager.get_term("right_arm")
hand = env.action_manager.get_term("right_hand")
AD, HD = arm.action_dim, hand.action_dim
arm_ids = list(arm._joint_ids)
arm_names = [robot.joint_names[j] for j in arm_ids]
perm = [RIGHT_ARM_JOINTS.index(n) for n in arm_names]          # RIGHT_ARM_JOINTS order -> term order
hand_names = [robot.joint_names[j] for j in hand._joint_ids]
wj = robot.joint_names.index("waist_yaw_joint")
torso_id = robot.data.body_names.index("torso_link")
shoulder_id = robot.data.body_names.index("right_shoulder_pitch_link")
palm_id = robot.data.body_names.index("right_hand_palm_link")
from envs.mdp.grasp_rewards import _max_link_apple_force  # noqa: E402
from isaaclab.managers import SceneEntityCfg as _SEC  # noqa: E402
_AF_CFG = _SEC("contact_forces")
try:
    _AF_CFG.resolve(env.scene)
except Exception:
    pass
from envs.mdp.observations import apple_force_per_link  # noqa: E402
FF_LINKS = [["right_hand_thumb_0_link", "right_hand_thumb_1_link", "right_hand_thumb_2_link"],
            ["right_hand_index_0_link", "right_hand_index_1_link"], ["right_hand_middle_0_link", "right_hand_middle_1_link"]]
FF_BUF = torch.zeros(10, N, 3, device=dev)                                     # 0.2 s
FF_ST = [{} for _ in range(N)]
ST_ = {k: torch.zeros(N, device=dev) for k in ("qd_max", "qdd_max", "jk_max", "jk_ss", "jk_n", "f_apple", "n")}
ST_["qd_prev"] = torch.zeros(N, len(arm_ids), device=dev)
ST_["qdd_prev"] = torch.zeros(N, len(arm_ids), device=dev)
ST_["grip_min"] = [float("inf")] * N
ph_time = [dict() for _ in range(N)]
# trunk contacts (--trunk_collide): per env, max force per phase group, contact time, first touch, trunk grip
TK_ = [dict(f_reach=0.0, f_grasp=0.0, f_detach=0.0, f_transport=0.0, f_max=0.0, contact_s=0.0, first="",
            grip=0, grip_s=0.0, apple_f=0.0, links=set()) for _ in range(N)]
TRUNK_TOUCH_N = 0.3                               # a link "touches" the trunk above this, N
TRACE, TRACE_ENVS = None, []
if args.trace_dir:
    TRACE_ENVS = [int(v) for v in args.trace_envs]
    TRACE = {k: [] for k in TRACE_ENVS}
ARM_TRACE = None
if os.environ.get("ARM_TRACE"):                          # debug: "env,t0,t1" -> arm joints + hand-to-thigh-axis distance
    import isaaclab.utils.math as math_utils
    _e, _t0, _t1 = os.environ["ARM_TRACE"].split(",")
    ARM_TRACE = (int(_e), float(_t0), float(_t1))
    _TR_HIP = robot.data.body_names.index("right_hip_roll_link")
    _TR_KNEE = robot.data.body_names.index("right_knee_link")
    _hp_ = np.load(os.path.join(REPO, "envs", "assets", "hand_collision_points.npz"))
    _TR_HAND = {k: (robot.data.body_names.index(k), torch.tensor(_hp_[k], device=dev, dtype=torch.float32))
                for k in _hp_.files if k != "note"}
LOCO = None
if args.loco:
    LOCO = LEGP.LegPolicyLoco(robot, args.loco, N, dev, dt=dt, mask=args.loco_mask) if LEGPOL else ULOCO.UnitreeLoco(robot, args.loco, N, dev)
    _wj = [robot.joint_names.index(j) for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
    print(f"[harvest sim] loco waist kp {robot.data.joint_stiffness[0, _wj].tolist()} kd {robot.data.joint_damping[0, _wj].tolist()}", flush=True)
    LEFT_ARM_IDS = [robot.joint_names.index(n) for n in robot.joint_names if n.startswith("left_") and
                    any(j in n for j in ("shoulder", "elbow", "wrist"))]
    LOCO.cmd[:, :3] = torch.tensor(args.loco_cmd, device=dev)
    print(f"[harvest sim] LOCO: {args.loco}, free base, command {args.loco_cmd}", flush=True)


def step_env(a):
    """env.step with the leg controller first (--loco)"""
    if LOCO is not None:
        # the idle left arm hangs straight (all 0): at our parked pose (shoulder 0.3, elbow 0.8) the walker
        # leans but never steps (scripts/loco_probe.py --arms default vs zero)
        if LEGPOL:                                   # the leg policy's own standing arm pose (q0)
            robot.set_joint_position_target(LOCO.left_arm_q0.expand(N, -1).contiguous(), joint_ids=LOCO.left_arm_ids)
        else:
            robot.set_joint_position_target(torch.zeros(N, len(LEFT_ARM_IDS), device=dev), joint_ids=LEFT_ARM_IDS)
        LOCO.step(robot.data.joint_pos_target)
    return env.step(a)


def q_term(q):
    return torch.tensor([q[i] for i in perm], device=dev, dtype=torch.float32)


HOME, READY, VIA, DEPS = q_term(HOME_Q), q_term(READY_Q), q_term(VIA_Q), q_term(DEP_Q)
CLIP_LO = torch.tensor([ARM_TARGET_CLIP[n][0] for n in arm_names], device=dev)
CLIP_HI = torch.tensor([ARM_TARGET_CLIP[n][1] for n in arm_names], device=dev)
if args.october or FRUIT_LAYOUT:
    CLIP_HI[arm_names.index("right_shoulder_roll_joint")] = SHOULDER_ROLL_MAX      # the robot's limit (v5 trained in it)
ARM_DEFAULT = arm._offset if isinstance(arm._offset, torch.Tensor) else robot.data.default_joint_pos[:, arm_ids]


def hand_q(d):
    base = robot.data.default_joint_pos[0, hand._joint_ids].clone()
    for k, n in enumerate(hand_names):
        if n in d:
            base[k] = float(d[n])
    return base


# the reach: fully open (reach_hand); the pregrasp: the policy's trained cup, or the picker's cup + reach thumb
H_REACH = hand_q({**REACH_HAND_PRESHAPE, **{f"right_hand_{k}_joint": v for k, v in REACH_HAND.items() if k != "cup_s" and not k.startswith("_")}})
H_CUP = hand_q(REACH_HAND_PRESHAPE) if args.grasp == "policy" else hand_q(
    {**REACH_HAND_PRESHAPE, **{f"right_hand_{k}_joint": v for k, v in REACH_HAND.items() if k.startswith("thumb")}})
H_OPEN = robot.data.default_joint_pos[0, hand._joint_ids].clone()
if LEARNED:
    H_CUP = hand_q(REACH_HAND_PRESHAPE)
if args.reach_hand == "cup":
    H_REACH = H_CUP.clone()
if args.reach_thumb is not None:                                # (the cup itself is taken at the pregrasp, as before)
    H_REACH[hand_names.index("right_hand_thumb_1_joint")] = args.reach_thumb
if args.reach_fingers is not None:
    for _n in ("index_1", "middle_1"):
        H_REACH[hand_names.index(f"right_hand_{_n}_joint")] = args.reach_fingers
PICKER = args.grasp_style == "picker"
if PICKER:
    assert args.control == "ik" and args.grasp == "scripted", "--grasp_style picker needs --control ik --grasp scripted"
    _DEX3 = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]   # rt/dex3/right order
    # g1_fruits_picker/apple_picker/apple_picker_config.json: hand_open_target_right / hand_close_target_right
    H_PK_OPEN = hand_q({f"right_hand_{n}_joint": v for n, v in zip(_DEX3, [0.5236, -0.15, -0.3, 0.55, 0.3, 0.55, 0.3])})
    H_PK_CLOSE = hand_q({f"right_hand_{n}_joint": v for n, v in zip(_DEX3, [0.0, -0.95, -1.5, 1.35, 1.2, 1.2, 1.25])})
    PK_SPEED, PK_HOLD_S = 0.45, 1.0                              # close_speed_rad_s_right, close_hold_s_right
    H_REACH, H_CUP = H_PK_OPEN.clone(), H_PK_OPEN.clone()        # the approach / pregrasp hand = its open target

arm_pol = torch.jit.load(args.arm_policy, map_location=dev).eval()
grasp_pol = torch.jit.load(args.learned_grasp if LEARNED else args.grasp_policy, map_location=dev).eval() \
    if args.grasp == "policy" else None
GRASP_OBS = "policy" if LEARNED else "grasp"
P = ap.pose_state(env)
FR = apf.fruit_state(env)
GRIP = None
if args.grip_model:
    _g = torch.load(args.grip_model, map_location=dev, weights_only=False)
    _gnet = torch.nn.Sequential(torch.nn.Linear(_g["dims"][0], 32), torch.nn.ELU(), torch.nn.Linear(32, 32), torch.nn.ELU(),
                                torch.nn.Linear(32, 1)).to(dev)
    _gnet.load_state_dict(_g["state_dict"])
    _gnet.eval()
    GRIP = dict(net=_gnet, mu=torch.as_tensor(_g["mean"], device=dev), sd=torch.as_tensor(_g["std"], device=dev), F=_g["features"])
    print(f"[harvest sim] grip model {args.grip_model}: {len(_g['features'])} features, CV AUC {_g.get('cv_auc', 0):.3f}, gate p < {args.grip_q}")


def grip_p(i, dec, rg):
    """the grip model's P(hold to the basket) from what the robot senses after this close"""
    E = ep_info[i]
    b = dec.get("blocked_s", "") if dec is not None else ""
    bl = [float(ch.isupper()) for ch in b] if len(b) == 3 else [-1.0] * 3
    off = dec["e_norm"] * 100 if dec is not None else -1.0
    x = torch.tensor([E.get("close_q_t1", -1.0), E.get("close_q_t2", -1.0), E.get("close_q_i1", -1.0),
                      E.get("close_pad_t1", -1.0), E.get("close_pad_t2", -1.0), off, *bl, float(rg)], device=dev)
    with torch.no_grad():
        return float(torch.sigmoid(GRIP["net"](((x - GRIP["mu"]) / GRIP["sd"]).view(1, -1).float()))[0, 0])


AIM = None
if args.aim:
    from envs.mdp import aim as aim_mod
    AIM = aim_mod.load(args.aim, dev)
ik = hv.DifferentialIK(robot, "right_hand_palm_link", arm_ids)
c_local = torch.tensor(POCKET, device=dev).expand(N, 3)
UP = torch.tensor([0.0, 0.0, 1.0], device=dev)


def T():
    return env._tree


# ── scripted grasp (the "traditional" close) ──
_lim = robot.data.soft_joint_pos_limits[0, hand._joint_ids]
_far = torch.where((_lim[:, 1] - H_OPEN).abs() > (_lim[:, 0] - H_OPEN).abs(), _lim[:, 1], _lim[:, 0])
_dir = torch.sign(_far - H_OPEN)
_goal = H_OPEN + 0.95 * (_far - H_OPEN)
SC_GROUPS = {"thumb": ["right_hand_thumb_1_joint", "right_hand_thumb_2_joint"],
             "index": ["right_hand_index_0_joint", "right_hand_index_1_joint"],
             "middle": ["right_hand_middle_0_joint", "right_hand_middle_1_joint"]}
SC_LINKS = {"thumb": ["right_hand_thumb_1_link", "right_hand_thumb_2_link"],
            "index": ["right_hand_index_0_link", "right_hand_index_1_link"],
            "middle": ["right_hand_middle_0_link", "right_hand_middle_1_link"]}
_sensor = env.scene["contact_forces"]
_gmask = torch.zeros(3, HD, device=dev)
_glinks = []
for g, name in enumerate(SC_GROUPS):
    for j in SC_GROUPS[name]:
        _gmask[g, hand_names.index(j)] = 1.0
    _glinks.append([_sensor.body_names.index(l) for l in SC_LINKS[name]])


def finger_forces():
    f = _sensor.data.net_forces_w.norm(dim=-1)
    return torch.stack([f[:, ids].amax(-1) for ids in _glinks], dim=1)       # [N, 3]


# the wrap close (--close_mode wrap): every joint stops on its own pad (tactile_layout.TAXELS order)
WRAP = args.grasp == "scripted" and not args.learned_grasp and args.close_mode in ("wrap", "sync")
SYNC = WRAP and args.close_mode == "sync"
# the pocket pose (--calib_pocket, envs/assets/hand_pocket_calib.npz, 2026-12-14): each flexion joint's angle with
# its pad just touching an apple pinned at the pocket, base closed first (tip open), then tip; quadratic in
# (radius - 40 mm) in mm, fit residual sd 0.01-0.04 rad
POCKET_POSE = {"thumb_1": (0.0004, 0.03025, -0.09615), "thumb_2": (-0.00105, -0.02203, -0.25013),
               "index_0": (0.00102, -0.01494, 0.64058), "index_1": (-0.00055, 0.0115, 0.8174),
               "middle_0": (0.00101, -0.01387, 0.66438), "middle_1": (-0.00032, 0.01574, 0.7311)}
PADS = WRAP or (args.grasp == "scripted" and not args.learned_grasp and args.close_sense == "pads")
if PADS:
    from isaaclab.managers import SceneEntityCfg as _SEC
    from envs.mdp.observations import _sensed_tactile_forces
    _PAD_CFG = _SEC("contact_forces")
if WRAP:
    _WJ = {n: hand_names.index(f"right_hand_{n}_joint") for n in
           ("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")}
    _TX = {"thumb_1": 0, "thumb_2": 1, "middle_0": 2, "middle_1": 3, "index_0": 4, "index_1": 5}
    _WF = [("thumb", "thumb_1", "thumb_2"), ("index", "index_0", "index_1"), ("middle", "middle_0", "middle_1")]
    wrap_ph = torch.zeros(N, 3, dtype=torch.long, device=dev)   # per finger: 0 base closes / tip opens, 1 tip closes, 2 hold
    sync_t = torch.zeros(N, device=dev)                         # (sync) time since the close began
    sync_q0 = H_CUP.expand(N, HD).clone()                       # (sync) the joints at the start, the pocket pose
    sync_q1 = H_CUP.expand(N, HD).clone()
    sync_jd = torch.zeros(N, HD, dtype=torch.bool, device=dev)  # (sync) joint on its pad / blocked / at its end
    sync_qt = torch.zeros(N, HD, device=dev)                    # (sync) each joint's measured angle when it got there
    tip_x = torch.zeros(N, device=dev)                          # (sync) per env thumb tip extra closure, rad
    curl_on = torch.zeros(N, dtype=torch.bool, device=dev)      # (curl) curling now
    curl_off = torch.zeros(N, HD, device=dev)                   # (curl) extra closure on top of touch + preload, rad
    curl_stop = torch.zeros(N, HD, dtype=torch.bool, device=dev)
    curl_lead0 = torch.zeros(N, HD, device=dev)
    curl_q0 = torch.zeros(N, HD, device=dev)
    curl_lost = torch.zeros(N, dtype=torch.bool, device=dev)


def pocket_pose(r):
    """[HD] the hand command with every pad just on an apple of radius r (m) at the pocket (thumb_0: the cup's)."""
    q = H_CUP.clone()
    x = (r - 0.040) * 1000.0
    for n, (a2, a1, a0) in POCKET_POSE.items():
        q[_WJ[n]] = a2 * x * x + a1 * x + a0
    return q


def pad_forces():
    """[N, 9] what the pads report (sensed: pad face only, apple only, the real-pad model if --pad_realism).
    Its noise uses its own seeded stream, so reading the pads leaves the rest of the run (camera noise, reaches)
    exactly as with the group close: the two closes are compared on the same reaches."""
    with torch.random.fork_rng(devices=[torch.device(dev)] if torch.device(dev).type == "cuda" else []):
        torch.manual_seed(args.seed * 100003 + step)
        if RI:                                             # a real pad also reads the neighbours and the trunk
            return _sensed_tactile_forces(env, _PAD_CFG, all_apples=True,
                                          extra=TKC.link_pad_forces(env, robot) if TRUNK else None)
        return _sensed_tactile_forces(env, _PAD_CFG)


def pad_groups(pads):
    return torch.stack([pads[:, 0] + pads[:, 1], pads[:, 4] + pads[:, 5], pads[:, 2] + pads[:, 3]], dim=1)  # [N, 3]


# ── geometry ──
def frames():
    tp, tq = robot.data.body_pos_w[:, torso_id], robot.data.body_quat_w[:, torso_id]
    return tp, tq, robot.data.body_pos_w[:, shoulder_id]


def pocket_now():
    return ap.hand_frame(env, POCKET)


def fruit_to_pocket():
    return (apple.data.root_pos_w - pocket_now()[0]).norm(dim=-1)


# ── --robot_info: what the robot itself knows ──
RI = bool(args.robot_info)
lost_t = torch.full((N,), 1e3, device=dev)         # time since the fingers last held something (encoders), s
SIGHT_W = torch.zeros(N, 3, device=dev)            # the last sighting of the fruit (world, camera bias included)
SIGHT_P = torch.zeros(N, 3, device=dev)            # torso position at the sighting
SIGHT_E = torch.zeros(N, 2, device=dev)            # odometry error at the sighting
PLAN_P, PLAN_E = SIGHT_P.clone(), SIGHT_E.clone()  # the same at the reach's plan
GOAL_W, GOAL_P, GOAL_E = SIGHT_P.clone(), SIGHT_P.clone(), SIGHT_E.clone()     # the active goal and its reference
GOAL_ODO = torch.zeros(N, dtype=torch.bool, device=dev)
GOAL_ON = torch.zeros(N, dtype=torch.bool, device=dev)
PALM_T = None                                      # the palm in the torso frame, last step


def odo_err():
    """[N, 2] true base - leg odometry (0 where there is no odometry: the fixed base)"""
    return torch.where(odo_on.unsqueeze(-1), robot.data.root_pos_w[:, :2] - odo_xy, torch.zeros(N, 2, device=dev))


def belief_shift(p0, e0, odo):
    """[N, 3] how far a remembered point moved in the WORLD since the reference: with the torso (no odometry), or only
    with the odometry's error"""
    d = frames()[0] - p0
    o = torch.cat([odo_err() - e0, torch.zeros(N, 1, device=dev)], dim=-1)
    return torch.where((odo & odo_on).unsqueeze(-1), o, d)


def sight_shift(i, plan=False):
    odo = torch.full((N,), bool(args.reach_odom), device=dev)
    return belief_shift(PLAN_P if plan else SIGHT_P, PLAN_E if plan else SIGHT_E, odo)[i]


def cam_sees(i, p_w=None):
    """the head camera sees this point now (the fruit): in the view, not behind the arm / hand (visible_tracking's test)"""
    from envs.apple_reach_visible_env_cfg import CAMERA_D435I as _C
    from envs.mdp import visible_tracking as vt_
    from envs.mdp.visible_reach import camera_pose_w, sees_t
    a = apple.data.root_pos_w[i] if p_w is None else p_w
    cp, cR = camera_pose_w(env, _C)
    if not bool(sees_t(a.view(1, 1, 3), cp[i:i + 1], cR[i:i + 1], _C)[0, 0]):
        return False
    V_ = env._vt
    pts = torch.cat([robot.data.body_pos_w[i, V_.occ_ids], vt_.fingertip_points(env)[i]], 0)
    rad = torch.cat([V_.occ_r, torch.full((len(pts) - len(V_.occ_ids),), vt_.TIP_RADIUS, device=dev)])
    dv = a - cp[i]
    L = dv.norm().clamp(min=1e-6)
    s_ = ((pts - cp[i]) * dv / L).sum(-1)
    gap = (pts - cp[i] - s_.unsqueeze(-1) * dv / L).norm(dim=-1) - rad
    return not bool(((s_ > 0) & (s_ < L - 0.02) & (gap < 0.02)).any())


def take_sight(i, force=False):
    """a new sighting of the fruit if the camera sees it (force: the tree's first one) -> bool"""
    ok = bool(T().target_stem.active[i]) and not bool(T().target_stem.broken[i]) and cam_sees(i)
    if ok or force:
        SIGHT_W[i] = apple.data.root_pos_w[i] + meas_bias[i]
        SIGHT_P[i], SIGHT_E[i] = frames()[0][i], odo_err()[i]
    return ok


def r_est(i):
    """the detector's radius estimate of this apple (one draw per apple)"""
    if rhat[i] is None:
        rhat[i] = float(env._apple_radius[i]) + float(np.random.default_rng((args.seed, i, 77)).uniform(-args.sync_r_noise, args.sync_r_noise))
    return rhat[i]


def goals_update():
    """--robot_info: the goal the arm follows = the remembered one"""
    live = GOAL_ON & ((st == S_APPROACH) | (st == S_RETURN) | (st == S_DEPOSIT) | (st == S_BACK))
    P.target[:] = torch.where(live.unsqueeze(-1), GOAL_W + belief_shift(GOAL_P, GOAL_E, GOAL_ODO), P.target)


def held_update():
    """the robot's own held check: the fingers push on something (closing command - encoder) and are not fully closed"""
    qh = robot.data.joint_pos[:, hand._joint_ids]
    on = _gmask.sum(0) > 0
    hc = torch.where(use_policy_hand.unsqueeze(-1), hand._processed_actions, h_cmd) if args.october else h_cmd
    lag = (((hc - qh) * _dir).clamp(min=0.0) * on).sum(-1)
    travel = (((qh - H_OPEN) / torch.where(on, _goal - H_OPEN, torch.ones_like(_goal))) * on).sum(-1) / on.sum()
    ok = (lag > args.held_lag) & (travel < args.held_travel)
    lost_t[:] = torch.where(ok, torch.zeros_like(lost_t), lost_t + dt)


def in_hand(i):
    return float(lost_t[i]) < 0.25 if RI else float(fruit_to_pocket()[i]) < LEAVE


def cam_holds(i):
    """--october: the robot's check at READY (toy_harvest.vision_verdict): the detector's apple within 5 cm of the pocket"""
    return float((apple.data.root_pos_w[i] + meas_bias[i] - pocket_now()[0][i]).norm()) <= 0.05


def base_xy(i):
    return odo_xy[i].clone() if RI and bool(odo_on[i]) else robot.data.root_pos_w[i, :2].clone()


def true_off_palm(i):
    """sim truth: apple centre - pocket in the palm frame (x fingers, y out of the palm, z index), m -> numpy [3]"""
    pq = robot.data.body_quat_w[i:i + 1, palm_id]
    return quat_apply_inverse(pq, (apple.data.root_pos_w[i] - pocket_now()[0][i]).view(1, 3))[0].cpu().numpy()


# the basket point B: fixed to the ground, from the shoulder with the waist at 0 (computed once per env at
# the first reset: the robot's pelvis is fixed, so it is the same in env-local terms every time)
B_LOCAL = None


J_WR = [robot.joint_names[k] for k in arm_ids].index("right_wrist_roll_joint")
J_SY = [robot.joint_names[k] for k in arm_ids].index("right_shoulder_yaw_joint")
B_WR = robot.data.body_names.index("right_wrist_roll_link")
# the PHYSICAL limits (g1_29dof_with_hand_rev_1_0.urdf) minus 0.05 rad: ARM_TARGET_CLIP is wider for these two
LIM_WR, LIM_SY = 1.972 - 0.05, 2.618 - 0.05
B_SY = robot.data.body_names.index("right_shoulder_yaw_link")


def _rot(axis, th, v):
    """v rotated by th (rad, [K]) about the unit axis: [K, 3] (Rodrigues)"""
    c, s_ = torch.cos(th).unsqueeze(-1), torch.sin(th).unsqueeze(-1)
    return v * c + torch.cross(axis.expand_as(v), v, dim=-1) * s_ + axis * (axis * v).sum(-1, keepdim=True) * (1 - c)


def flip_plan(i):
    """(arm target [7], normal.up after the wrist roll, after the shoulder yaw): the palm turned down over the basket
    by the wrist roll (axis along the forearm) within its limits; the shoulder yaw (the upper arm's axis: with the arm
    nearly straight it turns the hand the same way) adds the rest if the palm is not yet facing down (normal.up > -0.7)"""
    q = q_cmd[i].clone()
    n = pocket_now()[1][i]
    p_ = pocket_now()[0][i]
    a1 = quat_apply(robot.data.body_quat_w[i:i + 1, B_WR], torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
    th = torch.linspace(float(-LIM_WR - q[J_WR]), float(LIM_WR - q[J_WR]), 81, device=dev)
    n1s = _rot(a1, th, n.expand(len(th), 3))
    k = int(torch.argmin(n1s[:, 2]))
    q[J_WR] += th[k]
    n1 = n1s[k]
    nz2 = float(n1[2])
    c1 = robot.data.body_pos_w[i, B_WR]
    p_ = c1 + _rot(a1, th[k:k + 1], (p_ - c1).view(1, 3))[0]        # the pocket turns about the forearm axis
    if float(n1[2]) > -0.7:
        a2 = quat_apply(robot.data.body_quat_w[i:i + 1, B_SY], torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0]
        th2 = torch.linspace(float(-LIM_SY - q[J_SY]), float(LIM_SY - q[J_SY]), 81, device=dev)
        n2s = _rot(a2, th2, n1.expand(len(th2), 3))
        k2 = int(torch.argmin(n2s[:, 2]))
        if float(n2s[k2, 2]) < float(n1[2]) - 0.05:
            q[J_SY] += th2[k2]
            nz2 = float(n2s[k2, 2])
            c2 = robot.data.body_pos_w[i, B_SY]
            p_ = c2 + _rot(a2, th2[k2:k2 + 1], (p_ - c2).view(1, 3))[0]
    flip_plan.pocket_after = p_
    return q, float(n1[2]), nz2


def carry_goal(i):
    """(pocket, palm normal, finger dir) of the carry pose: --carry_pose from the right shoulder in the torso frame,
    the palm UP, the fingers forward (moves with the torso / waist)"""
    tp, tq, sh = frames()
    q1 = tq[i:i + 1]
    pk_ = sh[i] + quat_apply(q1, torch.tensor([args.carry_pose], device=dev))[0]
    up_ = quat_apply(q1, UP.view(1, 3))[0]
    fw_ = quat_apply(q1, torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
    if args.carry_angle < 179.0:                  # lateral: the palm faces the body's left (medial), tilted up
        lf_ = quat_apply(q1, torch.tensor([[0.0, 1.0, 0.0]], device=dev))[0]
        th_ = math.radians(args.carry_angle)
        n_ = -math.cos(th_) * up_ + math.sin(th_) * lf_
        return pk_, n_ / n_.norm().clamp(min=1e-9), fw_
    return pk_, up_, fw_


def tilt_plan(i):
    """(arm target, predicted pocket after): the wrist roll tilts the palm ~90 deg so its normal is horizontal and
    faces the basket centre (the apple rolls off that way); the pocket turns about the forearm axis"""
    q = q_cmd[i].clone()
    n = pocket_now()[1][i]
    p_ = pocket_now()[0][i]
    a1 = quat_apply(robot.data.body_quat_w[i:i + 1, B_WR], torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
    th = torch.linspace(float(-LIM_WR - q[J_WR]), float(LIM_WR - q[J_WR]), 121, device=dev)
    ns = _rot(a1, th, n.expand(len(th), 3))
    dc = basket_seen(i) - p_
    dc[2] = 0.0
    dc = dc / dc.norm().clamp(min=1e-6)
    score = 2.0 * ns[:, 2].abs() - (ns * dc).sum(-1)
    k = int(torch.argmin(score))
    q[J_WR] += th[k]
    c1 = robot.data.body_pos_w[i, B_WR]
    return q, c1 + _rot(a1, th[k:k + 1], (p_ - c1).view(1, 3))[0], float(ns[k, 2])


def start_release(i, msg):
    note(i, msg)
    kp_goal[i] = KP_SOFT
    holding[i] = False
    pk_on[i] = False
    if bool(use_policy_hand[i]):
        h_cmd[i] = hand._processed_actions[i].clone()
        use_policy_hand[i] = False
    if not isinstance(tw[i], dict):
        tw[i] = {}
    tw[i]["h_closed"] = h_cmd[i].clone()
    go(i, S_RELEASE)


def held_now(i):
    return (not outcome[i]) and in_hand(i)


def basket_seen(i):
    """the basket point (world) where the robot believes it is: with --odom, the true point + the odometry error
    (the arm aims at believed-basket - believed-self, i.e. world = true self + that)"""
    B = B_LOCAL + env.scene.env_origins[i]
    if args.odom and odo_on[i]:
        B = B.clone()
        B[:2] += robot.data.root_pos_w[i, :2] - odo_xy[i]
    elif args.october and odo_on[i]:                      # remembered relative to the body
        B = B.clone()
        B[:2] += robot.data.root_pos_w[i, :2] - start_xy[i]
    return B


def dep_waist(i):
    """(deposit waist yaw, short m at it): the old rule (the tree's yaw clamped to the config range); with --dep_aim
    the yaw in --dep_waist_range nearest it that brings the believed basket within max_reach_m of the shoulder (the
    shoulder rotated about the torso's vertical axis)."""
    lo_, hi_ = math.radians(BASKET["waist_range_deg"][0]), math.radians(BASKET["waist_range_deg"][1])
    nominal = min(max(float(w_ep[i]), lo_), hi_)
    tp, tq, sh = frames()
    B = basket_seen(i)
    w_now = float(robot.data.joint_pos[i, wj])

    def short_at(w):
        a = w - w_now
        c, s_ = math.cos(a), math.sin(a)
        r = sh[i] - tp[i]
        shc = tp[i] + torch.stack([c * r[0] - s_ * r[1], s_ * r[0] + c * r[1], r[2]])
        return max(0.0, float((B - shc).norm()) - BASKET["max_reach_m"])

    if not args.dep_aim:
        return nominal, short_at(nominal)
    cands = [math.radians(d) for d in np.arange(args.dep_waist_range[0], args.dep_waist_range[1] + 0.1, 2.5)]
    sc = [(short_at(w), w) for w in cands]
    if short_at(nominal) <= args.dep_ok:
        return nominal, short_at(nominal)
    ok = [w for s_, w in sc if s_ <= args.dep_ok]
    if ok:
        w = min(ok, key=lambda w: abs(w - nominal))
        return w, short_at(w)
    s_, w = min(sc)
    return w, s_


def basket_drop(i):
    """(drop point [3], palm normal, finger dir, short) for env i at its current waist (toy basket_goal)."""
    tp, tq, sh = frames()
    B = basket_seen(i)
    u = B - tp[i]
    u[2] = 0.0
    dB = float(u.norm())
    u = u / max(dB, 1e-9)
    drop = B.clone()
    if float((B - sh[i]).norm()) > BASKET["max_reach_m"]:
        lo, hi = 0.0, dB
        for _ in range(40):
            m = 0.5 * (lo + hi)
            pt = B - m * u
            lo, hi = (lo, m) if float((pt - sh[i]).norm()) <= BASKET["max_reach_m"] else (m, hi)
        drop = B - hi * u
    up = quat_apply(tq[i:i + 1], UP.view(1, 3))[0]
    f = drop - sh[i]
    f = f - (f * up).sum() * up
    f = f / f.norm().clamp(min=1e-9)
    return drop, -up, f, float((B - drop)[:2].norm())


# ── per-env state machine ──
(S_START, S_TO_READY, S_APPROACH, S_PREGRASP, S_GRASP, S_TWIST, S_DETACH, S_RETURN, S_CHECK, S_TO_HOME,
 S_WAIST_DEP, S_TO_DEP, S_DEPOSIT, S_RELEASE, S_BACK, S_DEP_HOME, S_WAIST_BACK, S_FAILHOME, S_DONE, S_ROLL, S_JTWIST) = range(21)
NAMES = ["start", "to_ready", "approach", "pregrasp", "grasp", "twist", "detach", "return", "check", "to_home",
         "waist_dep", "to_dep", "deposit", "release", "back", "dep_home", "waist_back", "fail_home", "done", "roll", "jtwist",
         "regrasp", "rtwist", "walk", "escape", "carry_up", "flip", "settle", "tilt"]
S_REGRASP = 21
S_RTWIST = 22
S_WALK = 23
S_ESCAPE = 24
S_CARRY_UP = 25
S_FLIP = 26
S_SETTLE = 27
S_TILT = 28

st = torch.full((N,), S_START, dtype=torch.long, device=dev)
t_st = torch.zeros(N, device=dev)
q_cmd = HOME.expand(N, AD).clone()                 # the arm target sent (term order)
lim_v = torch.zeros(N, AD, device=dev)
CVS_ = [{} for _ in range(N)]                                # palm speeds per state, this apple
vcap_s = torch.ones(N, device=dev)                           # (--carry_vcap) joint speed scale
CV_ = [[] for _ in range(N)]                                 # palm speeds (world) while carrying, this apple
h_cmd = H_REACH.expand(N, HD).clone()
w_cmd = torch.zeros(N, device=dev)
w_ep = torch.zeros(N, device=dev)                  # this tree's waist yaw
prev_raw = torch.zeros(N, AD, device=dev)
grasp_prev = torch.zeros(N, HD, device=dev)
use_policy_hand = torch.zeros(N, dtype=torch.bool, device=dev)
chain = [None] * N           # joint-space quintic segments [(q0, q1, T)]
seg = [0] * N
legs = [None] * N            # arm-pose policy goals [(name, target, normal, finger, finger_on, via, advance)]
leg = [0] * N
t_leg = torch.zeros(N, device=dev)
path = [[] for _ in range(N)]
detach_path = [None] * N
tw = [None] * N
ik_plan = [None] * N         # --control ik: the picker's plan for this apple (robot_moves_server grasp_plan)
ik_back_q = [None] * N      # --control ik: the descent reversed + READY (the return)
ik_done_t = [0.0] * N
ik_on = [False] * N          # --control ik: this env's APPROACH / RETURN is a joint path, not policy legs
IK = args.control == "ik"
URDF_TORSO0 = torch.tensor([-0.004, 0.0, 0.054])  # torso_link at waist 0 in the pelvis frame (the picker's URDF)
w_move = [None] * N
tries = [0] * N
deposited = [False] * N
outcome = [""] * N
log = [[] for _ in range(N)]
meas_bias = torch.zeros(N, 3, device=dev)
grip_since = torch.full((N,), float("nan"), device=dev)
held_since = torch.full((N,), float("nan"), device=dev)
sc_stopped = torch.zeros(N, 3, dtype=torch.bool, device=dev)
holding = torch.zeros(N, dtype=torch.bool, device=dev)       # scripted grip: force-regulated fingers
pk_on = torch.zeros(N, dtype=torch.bool, device=dev)         # --grasp_style picker: fingers ramping to its close target
pk_t0 = [0.0] * N
rg = [None] * N            # (regrasp) the running correction
rg_n = [0] * N             # (regrasp) corrections made on this apple
seated_try = [False] * N   # (--seat_in) the palm's advance before the first close was made in this try
push_n = [0] * N           # (push-in) palm pushes made on this apple
cphase = [None] * N        # (curl) None, dict(phase="curl"|"hold", t0, ...)
rg_keep = [False] * N      # (regrasp) the next close starts from the fingers' current (partly open) pose
rhat = [None] * N          # the radius estimate the close uses, kept across the regrasps of one apple
last_fit = [None] * N      # (fit) the latest joint-angle sphere fit, for the log / video
t_closed = torch.full((N,), float("nan"), device=dev)
twist_sign = torch.ones(N, device=dev)
ready_frame = [None] * N
apple_goal = [None] * N
dep_goal = [None] * N
reach_err_v = float("nan")       # (video caption) env 0's pocket-goal distance when its reach ended
n_deposits = 0
DIAG, SEG = {}, [None] * N
reaimed = [False] * N
REAIM_S = 2.5
learn_arm = torch.zeros(N, dtype=torch.bool, device=dev)     # the learned grasp also drives the arm (GRASP state)
sr_flag = torch.ones(N, dtype=torch.bool, device=dev)        # env._stem_released: False = the fruit still hangs free
aim_n = [None] * N                                           # the approach normal chosen for this apple (torso frame)
trunk_meas = [None] * N                                      # the trunk bearing apple -> trunk a detector reported (world, unit) or None
TRK_RNG = np.random.RandomState(args.seed + 9175)          # detector noise like the v7 training: +-25 deg, 7 % mirrored, 25 % unknown


def measure_trunk(i):
    """once per apple: what a trunk detector would report -> beta (rad, bearing apple -> trunk from the horizontal
    waist-axis -> apple direction, as aim_map_trunk) or None (unknown); sets trunk_meas[i]"""
    trunk_meas[i] = None
    if not TRUNK:
        return None
    a = aim_point(i)
    b = -TKC.trunk_out(env, i, a)                            # apple -> trunk (world, horizontal)
    u = a - frames()[0][i]
    u = u.clone()
    u[2] = 0.0
    u = u / u.norm().clamp(min=1e-6)
    beta = math.atan2(float(u[0] * b[1] - u[1] * b[0]), float(u[0] * b[0] + u[1] * b[1]))
    noise, flip, unknown = TRK_RNG.uniform(-1, 1), TRK_RNG.rand() < 0.07, TRK_RNG.rand() < 0.25
    beta = beta + math.radians(25.0) * noise
    if flip:
        beta = -beta                                         # mirrored about the line of sight
    ep_info[i].update(trunk_beta_deg=round(math.degrees(beta), 1), trunk_known=int(not unknown))
    if unknown:
        return None
    c, s_ = math.cos(beta), math.sin(beta)
    trunk_meas[i] = torch.tensor([c * float(u[0]) - s_ * float(u[1]), s_ * float(u[0]) + c * float(u[1]), 0.0], device=dev)
    return beta


def fill_trunk_obs():
    """v7 policy input: the measured bearing in the CURRENT torso frame on apple legs, zeros otherwise"""
    T_ = apt.trunk_state(env)
    _, tq_, _ = frames()
    T_.obs[:] = 0.0
    for i in range(N):
        if trunk_meas[i] is not None and bool(FR.on[i]):
            bt = quat_apply_inverse(tq_[i].view(1, 4), trunk_meas[i].view(1, 3))[0]
            ang = math.atan2(float(bt[1]), float(bt[0]))
            T_.obs[i] = torch.tensor([math.cos(ang), math.sin(ang), 1.0], device=dev)
aim_w = [None] * N                                           # the waist move to the chosen yaw (w0, w1, T, t)
ep_info = [dict() for _ in range(N)]
_vt0 = [None] * N
appr_a0 = torch.zeros(N, 3, device=dev)            # the true apple at the approach start
appr_push = torch.zeros(N, device=dev)             # its largest displacement during the approach (pushed), m
appr_hit = torch.zeros(N, dtype=torch.bool, device=dev)
ready_a0 = torch.zeros(N, 3, device=dev)           # the true apple when the arm leaves HOME
ready_push = torch.zeros(N, device=dev)            # its largest displacement during HOME -> READY, m
appr_push0 = torch.zeros(N, device=dev)            # ... while still on the first leg (to the staging waypoint)


def _vt_counts(i: int) -> dict:
    """The head-camera tracker's frame counters for env i (visible_tracking): due frames, detections, frames with
    the arm/hand covering the apple, frames with the apple out of the view."""
    T_ = getattr(env, "_vt", None)
    if T_ is None:
        return {"frames": 0.0, "det": 0.0, "occl": 0.0, "out": 0.0}
    return {"frames": float(T_.n_frames[i]), "det": float(T_.n_det[i]), "occl": float(T_.n_occl[i]),
            "out": float(T_.n_out[i])}
KP_SOFT, KD_SOFT = 1.0, 0.05                                 # the hand actuator (apple_grasp_env_cfg)
kp_goal = torch.full((N,), KP_SOFT, device=dev)
kp_now = torch.full((N,), KP_SOFT, device=dev)
roll = [None] * N                                            # --roll_down: this apple's roll / pull record


def finger_from_down(i):
    """(deg between the finger direction and 'down' in the plane across the palm normal, that down direction)."""
    pk_, nrm_, fin_ = pocket_now()
    dn = -UP - float((-UP * nrm_[i]).sum()) * nrm_[i]
    dn = dn / dn.norm().clamp(min=1e-6)
    c = float((fin_[i] * dn).sum())
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))), dn


def start_roll(i):
    pk_, nrm_, fin_ = pocket_now()
    deg0, dn = finger_from_down(i)
    n0 = nrm_[i].clone()
    p0 = pk_[i].clone()
    roll[i] = dict(deg0=deg0, t0=float(sim_t), broke=None)
    ep_info[i].update(roll_deg0=round(deg0, 1))
    if args.twist_away_deg > 0:
        # which way about the normal the wrist roll has room: its joint axis (link x) against the palm normal
        wl = robot.data.body_names.index("right_wrist_roll_link")
        ax = quat_apply(robot.data.body_quat_w[i:i + 1, wl], torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
        al = float((ax * n0).sum())
        k = list(arm_names).index("right_wrist_roll_joint")
        wr = float(robot.data.joint_pos[i, arm_ids][k])
        lo, hi = ARM_TARGET_CLIP["right_wrist_roll_joint"]
        room_pos = (hi - wr) if al > 0 else (wr - lo)         # room for a + rotation about the normal
        room_neg = (wr - lo) if al > 0 else (hi - wr)
        sgn = 1.0 if room_pos >= room_neg else -1.0
        th = sgn * math.radians(args.twist_away_deg)
        f0 = fin_[i]
        ft = f0 * math.cos(th) + torch.linalg.cross(n0, f0) * math.sin(th)
        roll[i].update(sgn=sgn)
        ep_info[i].update(roll_room_deg=round(math.degrees(max(room_pos, room_neg)), 0), roll_axis_dot=round(al, 2))
        note(i, f"  twist {sgn * args.twist_away_deg:+.0f} deg about the normal (wrist roll {wr:+.2f}, axis.normal {al:+.2f}, "
                f"room {math.degrees(room_pos):.0f} / {math.degrees(room_neg):.0f} deg)")
        pull = ("roll pull", p0 - DETACH["pull_m"] * n0, n0, dn.clone(), True, False, False)
        if args.twist_joint:
            dq = (1.0 if (sgn > 0) == (al > 0) else -1.0) * min(math.radians(args.twist_away_deg),
                                                                 max(room_pos, room_neg) - 0.05)
            roll[i].update(k=k, q0=float(q_cmd[i, k]), dq=dq, T=max(0.6, 1.875 * abs(dq) / 1.5), pull=pull)
            return
        start_legs(i, [("twist", p0, n0, ft, True, False, False), pull])
        return
    start_legs(i, [("roll", p0, n0, dn.clone(), True, False, False),
                   ("roll pull", p0 - DETACH["pull_m"] * n0, n0, dn.clone(), True, False, False)])


def where(i):
    """The fruit in the palm frame minus the pocket (cm), its distance, the finger forces (N), stem state."""
    pq = robot.data.body_quat_w[i:i + 1, palm_id]
    rel = quat_apply_inverse(pq, (apple.data.root_pos_w[i] - robot.data.body_pos_w[i, palm_id]).view(1, 3))[0] - c_local[0]
    st_ = T().target_stem
    return (f"[fruit-pocket {np.round(rel.cpu().numpy() * 100, 1).tolist()} cm, |{float(rel.norm()) * 100:.1f}|; "
            f"fingers {np.round(finger_forces()[i].cpu().numpy(), 1).tolist()} N; stem "
            f"{'broken' if bool(st_.broken[i]) else ('on' if bool(st_.active[i]) else 'off')}]")


def note(i, msg):
    log[i].append(f"{float(sim_t):6.1f}s {msg}")
    print(f"  [env {i:2d} {float(sim_t):6.1f}s] {msg}", flush=True)


def go(i, s):
    if args.mj_dump:
        mj_event(i, "state", s=int(s), name=NAMES[int(s)],
                 q=robot.data.joint_pos[i], root_pos=robot.data.root_pos_w[i], root_quat=robot.data.root_quat_w[i],
                 h_cmd=h_cmd[i] if isinstance(h_cmd[i], torch.Tensor) else None, w_cmd=w_cmd[i])
    if IK and s == S_RETURN:
        ik_start_return(i)
    elif IK and s != S_APPROACH:
        ik_on[i] = False
    st[i] = s
    t_st[i] = 0.0


def start_chain(i, points, speed=MOVE_SPEED, then=None):
    pts = [q_cmd[i].clone()] + list(points)
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        d = float((b - a).abs().max())
        segs.append((a, b, max(0.5, 1.875 * d / speed, math.sqrt(5.77 * d / 1.5))))
    chain[i], seg[i] = segs, 0
    lim_v[i] = 0.0
    return segs


def chain_step(i):
    """-> True when the chain is done."""
    segs = chain[i]
    a, b, Tm = segs[seg[i]]
    f = float(hv.smoothstep(torch.tensor(float(t_st[i]) / Tm)))
    q_cmd[i] = a + (b - a) * f
    if float(t_st[i]) >= Tm:
        seg[i] += 1
        t_st[i] = 0.0
        if seg[i] >= len(segs):
            return True
    return False


def set_goal(i, g):
    mj_goal(i, g)
    name, tgt, nrm, fin, fon, via, adv = g
    P.target[i], P.normal[i], P.finger[i] = tgt, nrm, fin
    if RI:
        plan_goal = name.startswith(("staging", "line", "apple", "ready"))
        GOAL_W[i], GOAL_ON[i] = tgt, True
        GOAL_P[i], GOAL_E[i] = (PLAN_P[i], PLAN_E[i]) if plan_goal else (frames()[0][i], odo_err()[i])
        GOAL_ODO[i] = bool(args.reach_odom) or name == "basket"            # the basket: always by the odometry (--odom)
        P.target[i] = tgt + belief_shift(GOAL_P, GOAL_E, GOAL_ODO)[i]
    P.finger_on[i], P.via[i] = fon, via
    P.start[i] = pocket_now()[0][i]
    P.pending[i] = False
    P.hold[i] = 0.0
    P.success[i] = False
    P.arrived[i] = False
    FR.on[i] = FRUIT_LAYOUT and name.startswith("apple")
    t_leg[i] = 0.0


def start_legs(i, goals):
    legs[i], leg[i] = goals, 0
    lim_v[i] = 0.0
    if not goals:                                # --control ik: the return is a joint path (ik_start_return)
        return
    set_goal(i, goals[0])


def aim_point(i):
    if RI:
        return SIGHT_W[i] + sight_shift(i)                    # the last sighting, as the robot remembers it
    a = apple.data.root_pos_w[i]
    if args.track and getattr(env, "_apple_meas", None) is not None:
        return env._apple_meas[i].clone()                 # the latest detection (bias, noise, latency, occlusion)
    return a + meas_bias[i] if args.perceived_apple else a


def approach_dir(i, a):
    """The palm normal for this apple: along the horizontal torso -> apple line, or the aim map's choice."""
    tp, tq, sh = frames()
    u = a - tp[i]
    u[2] = 0.0
    u = u / u.norm().clamp(min=1e-6)
    if aim_n[i] is not None:
        return quat_apply(tq[i:i + 1], aim_n[i].view(1, 3))[0], u
    return u, u


def make_plan(i):
    """arm_pose_io.make_plan from READY: STAGING (advance rule), APPLE; and the way back."""
    tp, tq, sh = frames()
    if RI:
        if not take_sight(i):                                  # the arm at READY covers it: the sighting from HOME stays
            note(i, "  the camera does not see the fruit from READY: the sighting from HOME is kept")
        PLAN_P[i], PLAN_E[i] = tp[i], odo_err()[i]
    a = aim_point(i)
    axis = tp[i]
    nrm_a, u = approach_dir(i, a)
    d_goal = float(((a - axis) * u).sum())
    r = min(STAGE_RADIUS, d_goal - MIN_STAGE_BACK)
    stage = axis + r * u
    stage[2] = a[2]
    if aim_n[i] is not None:
        stage = a - (d_goal - r) * nrm_a              # straight back along the chosen approach
    u = nrm_a
    pk, nrm, fin = pocket_now()
    if args.stage_back > 0:
        stage = a - args.stage_back * nrm_a
    stage = stage - args.stage_extra * nrm_a      # farther back: the first leg swings past the fruit
    plan = [("staging", stage, u.clone(), fin[i].clone(), False, args.stage == "via", args.stage_back <= 0)]
    for k in range(1, args.stage_line + 1):
        f = k / (args.stage_line + 1)
        plan.append((f"line {k}", stage + (a - stage) * f, u.clone(), fin[i].clone(), False, True, False))
    plan.append(("apple", a + args.goal_deep * u, u.clone(), fin[i].clone(), False, False, False))
    if args.stage == "none":
        plan = plan[1:]
    ready_frame[i] = (pk[i].clone(), nrm[i].clone(), fin[i].clone())
    _rt = lambda v: np.round((quat_apply_inverse(tq[i:i + 1], v.view(1, 3))[0] * 100).cpu().numpy(), 1).tolist()
    ep_info[i]["ready_push_cm"] = round(float(ready_push[i]) * 100, 2)
    note(i, f"  pushed {float(ready_push[i]) * 100:.1f} cm on the way HOME -> READY; "
            f"plan (torso frame, cm, from the apple): READY pocket {_rt(pk[i] - a)}, staging {_rt(stage - a)}, "
            f"approach normal {np.round(quat_apply_inverse(tq[i:i + 1], u.view(1, 3))[0].cpu().numpy(), 2).tolist()}")
    back = [("staging back", stage, u.clone(), fin[i].clone(), False, False, True)]
    if args.full_cycle:
        back.append(("ready", ready_frame[i][0], ready_frame[i][1], ready_frame[i][2], True, False, False))
    apple_goal[i] = a.clone()
    return plan, back


def legs_step(i, d, ang):
    """The arm-pose goal events (arm_pose_io.goal_event) -> None (going on), or "reached" / "timeout" of the LAST
    goal; an advance goal moves on to the next."""
    g = legs[i][leg[i]]
    adv = g[6]
    ev = ""
    if adv and float(d[i]) < STAGE_ADV_D and float(ang[i]) < math.radians(STAGE_ADV_DEG):
        ev = "passed"
    elif adv and float(t_leg[i]) >= STAGE_ADV_S / args.speed:
        ev = "timer"
    elif bool(P.arrived[i]):
        ev = "reached"
    elif float(t_leg[i]) >= WAYPOINT_TIMEOUT * (args.carry_leg_timeout if args.carry_up and g[0] in ("basket", "carry_up")
                                                 else 1.0):
        ev = "timeout"
    if not ev:
        return None
    if leg[i] + 1 < len(legs[i]):
        leg[i] += 1
        set_goal(i, legs[i][leg[i]])
        return None
    return ev


pull_p0 = [None] * N


def palm_torso(i):
    tp, tq, _ = frames()
    return quat_apply_inverse(tq[i:i + 1], (robot.data.body_pos_w[i, palm_id] - tp[i]).view(1, 3))[0]


def start_detach(i):
    """The approach's measured arm path backwards for pull_m of pocket travel (toy_harvest.replay_path)."""
    pull_p0[i] = palm_torso(i)
    if args.pull_dir == "trunk" and TRUNK:
        return start_detach_trunk(i)
    rec = path[i]
    qs = torch.stack([r[0] for r in rec]).flip(0)
    ps = torch.stack([r[1] for r in rec]).flip(0)
    dist = torch.cat([torch.zeros(1, device=dev), (ps[1:] - ps[:-1]).norm(dim=-1).cumsum(0)])
    k = int((dist < DETACH["pull_m"]).sum())
    k = max(2, min(k + 1, len(qs)))
    if args.detach_path == "monotone":
        away = (ps - ps[0]).norm(dim=-1)
        far = (away >= DETACH["pull_m"]).nonzero(as_tuple=True)[0]
        k = int(far[0]) + 1 if len(far) else len(qs)
        k = max(2, k)
    # the time from the STRAIGHT pocket travel (2026-12-17: the recorded PATH length -- the policy's jitter, the
    # staging detour -- made 12 cm pulls last 6-26 s instead of ~3)
    L = float((ps[k - 1] - pocket_now()[0][i]).norm())
    Tm = max(1.0, 1.875 * max(L, 0.02) / DETACH["pull_speed_m_s"], move_time(q_cmd[i], qs[k - 1]))
    # ONE smooth joint move to the pose 8 cm back along the approach (replaying the recorded path replayed the
    # policy's jitter too: 1.6 rad/s joint speed on a 0.75 rad/s pull)
    detach_path[i] = (q_cmd[i].clone(), qs[k - 1].clone(), Tm)


def start_detach_trunk(i):
    """--pull_dir trunk: the pocket travels pull_m in a straight line away from the trunk (blended with straight
    back along the approach) and pull_down_deg down; the palm keeps its orientation."""
    pp = robot.data.body_pos_w[i, palm_id].clone()
    pq = robot.data.body_quat_w[i, palm_id].clone()
    a = apple.data.root_pos_w[i]
    out = TKC.trunk_out(env, i, a)
    nrm = pocket_now()[1][i].clone()               # the palm normal (hand -> apple)
    back = -nrm
    back[2] = 0.0
    back = back / back.norm().clamp(min=1e-6)
    w = float(args.pull_trunk_w)
    h = w * out + (1.0 - w) * back
    h = h / h.norm().clamp(min=1e-6)
    b = math.radians(args.pull_down_deg)
    d = h * math.cos(b) + torch.tensor([0.0, 0.0, -math.sin(b)], device=dev)
    L = float(DETACH["pull_m"])
    Tm = max(1.0, 1.875 * L / DETACH["pull_speed_m_s"])
    detach_path[i] = dict(cart=True, p0=pp, q=pq, d=d, L=L, T=Tm)
    note(i, f"PULL away from the trunk: dir [{d[0]:+.2f} {d[1]:+.2f} {d[2]:+.2f}] (trunk->apple "
            f"[{out[0]:+.2f} {out[1]:+.2f}], back [{back[0]:+.2f} {back[1]:+.2f}]), {L * 100:.0f} cm in {Tm:.1f} s")


def start_arc(i):
    """--pull_arc: the palm carries the fruit on a circle around the peduncle's estimated top: a joint path planned and
    body-checked by the robot's own code (robot_moves_server: arc) before it moves. -> False: no clear path"""
    RMv = robot_moves()
    rod = r_est(i) + args.arc_stem
    Tm = max(1.0, 1.875 * rod * math.radians(args.pull_arc) / DETACH["pull_speed_m_s"])
    up = quat_apply_inverse(frames()[1][i:i + 1], torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0]            # IMU
    r = RMv.ask(op="arc", q0=RMv.to_robot(q_cmd[i]), up=[float(v) for v in up], rod=rod, beta=args.arc_beta, time_s=Tm,
                degs=[args.pull_arc * f for f in (1.0, 0.8, 0.6)], yaws=[0.0, 30.0, -30.0, 60.0, -60.0], **RMv.ctx(i))
    ep_info[i].update(arc_deg=r["deg"], arc_yaw=r["yaw"], twist_deg=0)
    if not r["ok"]:
        note(i, f"TILT not possible ({r['why']}): straight pull {where(i)}")
        return False
    pull_p0[i] = palm_torso(i)
    detach_path[i] = dict(arc=torch.stack([RMv.to_sim(q) for q in r["traj"]]), dt=RMv.dt)
    note(i, f"TILT {r['deg']:.0f} deg on a {rod * 100:.1f} cm circle, back (turned {r['yaw']:+.0f} deg) and up, "
            f"{len(r['traj']) * RMv.dt:.1f} s, body {r['worst'] * 100:+.1f} cm {where(i)}")
    return True


def detach_step(i):
    if isinstance(detach_path[i], dict) and "arc" in detach_path[i]:
        D = detach_path[i]
        k = int(float(t_st[i]) / D["dt"])
        q_cmd[i] = D["arc"][min(k, len(D["arc"]) - 1)]
        return k >= len(D["arc"]) + int(0.3 / D["dt"])
    if isinstance(detach_path[i], dict):
        D = detach_path[i]
        f = float(hv.smoothstep(torch.tensor(min(float(t_st[i]) / D["T"], 1.0))))
        pos = robot.data.body_pos_w[:, palm_id].clone()
        quat = robot.data.body_quat_w[:, palm_id].clone()
        pos[i], quat[i] = D["p0"] + D["d"] * D["L"] * f, D["q"]
        q_cmd[i] = ik.step(pos, quat, base=q_cmd, max_dq=0.02, gain=0.2)[i].clone()
        return float(t_st[i]) >= D["T"] + 0.5
    q0, q1, Tm = detach_path[i]
    f = float(hv.smoothstep(torch.tensor(min(float(t_st[i]) / Tm, 1.0))))
    q_cmd[i] = q0 + (q1 - q0) * f
    return float(t_st[i]) >= Tm


def start_twist(i):
    pq = robot.data.body_quat_w[i, palm_id]
    pp = robot.data.body_pos_w[i, palm_id]
    axis = quat_apply(pq.view(1, 4), torch.tensor([[0.0, 1.0, 0.0]], device=dev))[0]
    pivot = pp + quat_apply(pq.view(1, 4), c_local[:1])[0]
    deg = float(TWIST["deg"])
    Tm = max(0.6, 1.875 * math.radians(deg) / float(TWIST["speed_rad_s"]))
    tw[i] = dict(p0=pp.clone(), q0=pq.clone(), axis=axis, pivot=pivot, rad=math.radians(deg), T=Tm,
                 hold=float(TWIST["hold_s"]), q_start=q_cmd[i].clone())


def twist_target(ids):
    """Desired palm poses for the twisting envs (out, hold, back)."""
    pos = robot.data.body_pos_w[:, palm_id].clone()
    quat = robot.data.body_quat_w[:, palm_id].clone()
    p0 = pos.clone(); q0 = quat.clone(); piv = pos.clone(); ax = torch.zeros(N, 3, device=dev); ang = torch.zeros(N, device=dev)
    ax[:, 1] = 1.0
    for i in ids:
        w = tw[i]
        t = float(t_st[i])
        if t < w["T"]:
            f = float(hv.smoothstep(torch.tensor(t / w["T"])))
        elif t < w["T"] + w["hold"]:
            f = 1.0
        else:
            f = 1.0 - float(hv.smoothstep(torch.tensor((t - w["T"] - w["hold"]) / w["T"])))
        p0[i], q0[i], piv[i], ax[i] = w["p0"], w["q0"], w["pivot"], w["axis"]
        ang[i] = float(twist_sign[i]) * w["rad"] * f
    zero = torch.zeros(N, device=dev)
    return hv.harvest_palm_pose(p0, q0, piv, ax, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(N, 3), zero, ang)


def start_waist(i, target):
    mj_event(i, "waist", target=target)
    w0 = float(w_cmd[i])
    d = abs(target - w0)
    w_move[i] = (w0, target, max(0.6, 1.875 * d / WAIST_SPEED))


def waist_step(i):
    w0, w1, Tm = w_move[i]
    f = float(hv.smoothstep(torch.tensor(float(t_st[i]) / Tm)))
    w_cmd[i] = w0 + (w1 - w0) * f
    return float(t_st[i]) >= Tm + 0.3


# neighbours parked out of sight (2..5 apples per tree: the scene holds args.apples[1])
parked = torch.zeros(N, args.apples[1], dtype=torch.bool, device=dev)
PARK = torch.tensor([0.0, 0.0, -1.0], device=dev)


def choose_apples(i):
    """This tree's apple count: keep the target and a random n-1 of its neighbours, park the rest."""
    M = T().n
    n = int(torch.randint(args.apples[0], args.apples[1] + 1, (1,)))
    pos = torch.stack([o.data.root_pos_w[i] for o in T().objs])
    r = float(env._apple_radius[i]) if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) else 0.04
    gap = (pos[1:] - pos[0]).norm(dim=-1) - 2 * r                     # neighbour k+1 -> target, surface gap
    far = [k + 1 for k in torch.randperm(M - 1).tolist() if float(gap[k]) >= args.apple_gap]
    keep = far[:n - 1] or [int(gap.argmax()) + 1]
    parked[i] = False
    for k in range(1, M):
        if k not in keep:
            parked[i, k] = True
            T().stems[k].release(torch.tensor([i], device=dev))
    n = len(keep) + 1
    return n


def weaken_target(i):
    """Once the hand holds it: the target's pull limit within the sim grip's reach (until then it keeps the tree's
    15-25 N, so the reach does not knock it off)."""
    if args.stem_law == "weaken" and args.stem_break_pull[1] > 0:
        lo, hi = args.stem_break_pull
        T().target_stem.f_break[i] = lo + (hi - lo) * float(torch.rand(1))
        lo, hi = args.target_bend
        T().target_stem.m_bend_break[i] = lo + (hi - lo) * float(torch.rand(1))
        mj_event(i, "weaken", f_break=T().target_stem.f_break[i], m_bend_break=T().target_stem.m_bend_break[i])


def park_apples():
    for k in range(1, T().n):
        ids = parked[:, k].nonzero(as_tuple=True)[0]
        if len(ids):
            o = T().objs[k]
            stt = o.data.default_root_state[ids].clone()
            stt[:, :3] = env.scene.env_origins[ids] + PARK + torch.tensor([0.0, 0.12 * k, 0.0], device=dev)
            stt[:, 7:] = 0.0
            o.write_root_state_to_sim(stt, env_ids=ids)


_ORCH_D = None


def place_orchard(i):
    """--orchard_backdrop: row 2 of the orchard through the bench tree's trunk, the tree half way between two orchard
    trees, the terrain at the robot's feet at the floor's height"""
    global _ORCH_D
    if _ORCH_D is None:
        _e = ORCH.load_export()
        _ORCH_D = {k: _e[k] for k in ("terrain_origin", "terrain_res", "terrain_h")}
    d = _ORCH_D
    tr = T().trunk[i].cpu().numpy()                       # env-local trunk base
    row_x = 0.00925                                       # row 2 in the orchard frame
    # "gap": between its trees at y -1.05 and +0.05 (they stand 0.55 m from the bench tree, both sides);
    # "end": one tree spacing past the row's first tree (y -2.15), the row continues on the robot's left only
    gap_y = -0.5 if args.orchard_slot == "gap" else -2.15 - 1.1
    off = np.array([tr[0] - row_x, tr[1] - gap_y])
    rb = (robot.data.root_pos_w[i, :2] - env.scene.env_origins[i, :2]).cpu().numpy() - off   # robot in the orchard frame
    o, res, H = d["terrain_origin"], float(d["terrain_res"]), d["terrain_h"]
    ix = int(np.clip(round((rb[0] - o[0]) / res), 0, H.shape[0] - 1))
    iy = int(np.clip(round((rb[1] - o[1]) / res), 0, H.shape[1] - 1))
    z = -float(H[ix, iy])
    orch = env.scene["orchard"]
    pose = torch.tensor([[off[0], off[1], z, 1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
    pose[0, :3] += env.scene.env_origins[i]
    orch.write_root_pose_to_sim(pose, env_ids=torch.tensor([i], device=dev))


def begin_apple(i, new_tree):
    """At HOME, the hand open: (re)start the harvest of this env's apple."""
    CV_[i] = []
    CVS_[i] = {}
    if PED_N:
        env._peduncles.peak_f[i] = 0.0
        env._peduncles.f_apple[i] = 0.0
    rg[i], rg_n[i], rg_keep[i], rhat[i], last_fit[i] = None, 0, False, None, None
    dep_goal[i] = None
    push_n[i] = 0
    if new_tree:
        note(i, f"new tree: {int((~parked[i, 1:]).sum()) + 1} apples, neighbours >= {args.apple_gap * 100:.0f} cm away")
        if args.orchard_backdrop:
            place_orchard(i)
        tries[i] = 0
        from envs.mdp import visible_reach as vr
        seen = bool(vr._sees_yaw0(env, torch.tensor([i], device=dev), apple.data.root_pos_w[i].view(1, 1, 3))[0, 0])
        note(i, f"target seen whole by the head camera at this waist: {seen}")
        w_ep[i] = env._fixed_waist_yaw[i]
        w_cmd[i] = w_ep[i]
        m = getattr(env, "_apple_meas", None)
        meas_bias[i] = (m[i] - apple.data.root_pos_w[i]) if m is not None else 0.0
        tp_, tq_, sh_ = frames()
        rel_ = quat_apply_inverse(tq_[i:i + 1], (apple.data.root_pos_w[i] - sh_[i]).view(1, 3))[0]
        ep_info[i] = dict(seed=args.seed, env=i, yaw_deg=round(math.degrees(float(w_ep[i])), 2),
                          x_sh=round(float(rel_[0]), 4), y_sh=round(float(rel_[1]), 4), z_sh=round(float(rel_[2]), 4),
                          dist_sh=round(float(rel_.norm()), 4), seen=int(seen), control=args.control, arm_layout=args.arm_layout,
                          grasp_style=args.grasp_style)
        mj_scene(i)
        walk_n[i] = 0
        wk[i] = None
        home_xy[i] = robot.data.root_pos_w[i, :2].clone()
        hold_xy[i] = home_xy[i]
        hold_yaw[i] = base_yaw_all()[i]
        hold_set[i] = True
        if new_tree and LOCO is not None:
            odo_reset(i)
            ext_bias[i] = args.ext_noise[0] * torch.randn(2, device=dev)
        if RI:
            take_sight(i, force=True)
        if do_aim(i) == "stop":
            return
        if LOCO is not None and args.walk and AIM is not None and needs_walk(i):
            if start_walk_to_apple(i):
                return
    elif RI:
        take_sight(i)
    start_reach(i)


def pelvis_axes(i, v):
    """a world vector in the pelvis axes (yaw only; the fixed base: identity)"""
    q = robot.data.root_quat_w[i]
    yaw = math.atan2(2.0 * float(q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * float(q[2] ** 2 + q[3] ** 2))
    c, s_ = math.cos(yaw), math.sin(yaw)
    out = v.clone()
    out[..., 0] = c * v[..., 0] + s_ * v[..., 1]
    out[..., 1] = -s_ * v[..., 0] + c * v[..., 1]
    return out, yaw


def do_aim(i):
    """the aim map's waist yaw / palm direction for env i's apple -> None, or "stop" (skipped)"""
    tp_, tq_, sh_ = frames()
    if IK:
        return ik_aim(i)
    if True:
        aim_n[i], aim_w[i] = None, None
        if AIM is not None:
            # the aim map: waist yaw + palm direction for this apple (no kinematics: a rotation and a look-up)
            _tk = {}
            _beta = measure_trunk(i)
            if TRUNK and args.aim_trunk_cost > 0:
                if args.aim_trunk_src == "meas":
                    # the detector's noisy bearing (the same errors as the v7 trunk input), unknown = no penalty
                    if trunk_meas[i] is not None:
                        _tk = dict(trunk_out=pelvis_axes(i, -trunk_meas[i])[0].view(1, 3), trunk_cost=args.aim_trunk_cost)
                else:
                    _tk = dict(trunk_out=pelvis_axes(i, TKC.trunk_out(env, i, aim_point(i)))[0].view(1, 3),
                               trunk_cost=args.aim_trunk_cost)
            if getattr(AIM, "trunk_aware", False):
                _tk["beta"] = None if _beta is None else torch.tensor([_beta], device=dev)
            res = AIM.choose(pelvis_axes(i, aim_point(i) - tp_[i])[0].view(1, 3), w_ep[i].view(1), turn_waist=bool(args.aim_waist),
                             **({"tilts_deg": tuple(args.aim_tilts)} if args.aim_tilts else {}), **({"headings_deg": tuple(args.aim_headings)} if args.aim_headings else {}), **_tk)
            aim_n[i] = res["normal_torso"][0].clone()
            yaw_t = float(res["yaw"][0])
            ep_info[i].update(aim_yaw_deg=round(math.degrees(yaw_t), 1),
                              aim_heading_deg=round(math.degrees(float(res["heading"][0])), 1),
                              aim_tilt_deg=round(math.degrees(float(res["tilt"][0])), 1),
                              aim_q=round(float(res["q"][0]), 3), aim_dist=round(float(res["dist"][0]), 3))
            note(i, f"AIM: waist {math.degrees(float(w_ep[i])):+.0f} -> {math.degrees(yaw_t):+.0f} deg, palm heading "
                    f"{math.degrees(float(res['heading'][0])):+.0f} / tilt {math.degrees(float(res['tilt'][0])):+.0f} deg, "
                    f"Q {float(res['q'][0]):.2f} (at the tree's yaw: {float(res['q_now'][0]):.2f})")
            if float(res["q"][0]) < args.skip_q:
                # beyond the arm at any waist yaw the robot may use: the robot leaves it (step closer / squat)
                why = f"skipped: out of reach (Q {float(res['q'][0]):.2f} < {args.skip_q:g})"
                note(i, why.upper())
                outcome[i] = why
                if args.one_try:
                    go(i, S_DONE)
                else:
                    T().new_tree[i] = True
                    T().next_request[i] = True
                    go(i, S_START)
                return "stop"
            if abs(yaw_t - float(w_ep[i])) > math.radians(1.0):
                w0 = float(w_ep[i])
                aim_w[i] = (w0, yaw_t, max(0.6, 1.875 * abs(yaw_t - w0) / WAIST_SPEED), 0.0)
                w_ep[i] = yaw_t
    return None


def picker_frame(i, p):
    """a world point -> the picker's torso frame at waist 0 (pelvis frame - URDF torso_link offset)"""
    if args.ik_balance:
        # the balancing body leans ~3 deg: the target as the head camera gives it, in the torso's own (tilted) frame,
        # turned back by the measured waist yaw
        k = robot.data.body_names.index("torso_link")
        v = quat_apply_inverse(robot.data.body_quat_w[i, k].view(1, 4), (p - robot.data.body_pos_w[i, k]).view(1, 3))[0]
        w = float(robot.data.joint_pos[i, wj])
        c, s_ = math.cos(w), math.sin(w)
        # the sim's G1 (rev 1.0) has the torso_link origin 4.4 cm above the pelvis, the picker's URDF 5.4: same shoulder
        return [c * float(v[0]) - s_ * float(v[1]), s_ * float(v[0]) + c * float(v[1]), float(v[2]) + 0.044 - float(URDF_TORSO0[2])]
    v, _ = pelvis_axes(i, p - robot.data.root_pos_w[i])
    return [float(x) for x in (v - URDF_TORSO0.to(dev))]


def ik_neighbours(i):
    """the neighbours' centres; --robot_info: only those the camera sees, with the camera's bias"""
    ps = [T().objs[k].data.root_pos_w[i] for k in range(1, T().n) if not bool(parked[i, k])]
    return [p_ + meas_bias[i] for p_ in ps if cam_sees(i, p_)] if RI else ps


def ik_ask(i, shift=(0.0, 0.0)):
    """the picker's grasp plan for env i's apple, the base moved by shift (pelvis frame, m)"""
    rad = r_est(i) if RI else float(env._apple_radius[i]) if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) else 0.04
    mv = lambda p: [p[0] - shift[0], p[1] - shift[1], p[2]]  # noqa: E731
    nbs = [mv(picker_frame(i, p_)) for p_ in ik_neighbours(i)]
    return robot_moves().ask(op="grasp_plan", target=mv(picker_frame(i, aim_point(i))), neighbours=nbs, radius=rad,
                             attempts=args.ik_attempts, standoff=args.ik_standoff)


def ik_refine(i):
    """--ik_balance: the picker's SM after the waist turn (_redetect_and_refine): one fresh sighting confirms the target
    (5 cm gate) and the same approach is re-solved with the waist fixed; nothing corrects the path after that.
    -> None, or why the attempt is aborted"""
    c = ik_plan[i]
    psi = float(c["waist"])
    if RI:
        if not take_sight(i):
            note(i, "IK RE-DETECT: the camera does not see the fruit from READY: the first plan is kept")
            return None
    turn = lambda p: [math.cos(psi) * p[0] + math.sin(psi) * p[1], -math.sin(psi) * p[0] + math.cos(psi) * p[1], p[2]]  # noqa: E731
    now, pred = turn(picker_frame(i, aim_point(i))), turn(ik_seen[i])
    moved = math.dist(now, pred)
    ep_info[i]["ik_moved_cm"] = round(100 * moved, 1)
    b0, b1 = abs(math.atan2(ik_seen[i][1], ik_seen[i][0])), abs(math.atan2(now[1], now[0]))
    if moved > 0.05:
        return f"re-detect: the target is {moved * 100:.1f} cm from the prediction"
    if b0 + math.radians(2.0) < b1:                       # more oblique than before the turn: the SM keeps its first plan
        note(i, f"IK RE-DETECT: moved {moved * 100:.1f} cm, first sighting kept ({math.degrees(b0):.0f} vs {math.degrees(b1):.0f} deg off axis)")
        return None
    nbs = [turn(picker_frame(i, p_)) for p_ in ik_neighbours(i)]
    rad = r_est(i) if RI else float(env._apple_radius[i]) if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) else 0.04
    res = robot_moves().ask(op="grasp_refine", target=now, neighbours=nbs, radius=rad, waist=psi, el=c["el"], az=c["az"],
                            standoff=args.ik_standoff)
    note(i, f"IK RE-DETECT: moved {moved * 100:.1f} cm, refine {res['why']}")
    if not res["ok"]:
        return f"re-detect: {res['why']}"
    ik_plan[i] = dict(c, **res["cand"])
    return None


def ik_aim(i):
    """--control ik: the picker's grasp plan for env i's apple -> None, or "stop" (no plan: skipped)"""
    aim_n[i], aim_w[i] = None, None
    ik_plan[i] = None
    t0_ = time.time()
    res = ik_ask(i)
    ep_info[i].update(ik_ms=round(1000 * (time.time() - t0_)), ik_n=len(res["cands"]))
    if not res["ok"]:
        why = f"skipped: no IK plan ({res['why'][:120]})"
        note(i, why.upper())
        outcome[i] = why
        if args.one_try:
            go(i, S_DONE)
        else:
            T().new_tree[i] = True
            T().next_request[i] = True
            go(i, S_START)
        return "stop"
    c = res["cands"][0]
    ik_plan[i] = c
    ik_seen[i] = picker_frame(i, aim_point(i))
    yaw_t = float(c["waist"])
    ep_info[i].update(aim_yaw_deg=round(math.degrees(yaw_t), 1), ik_el=c["el"], ik_az=c["az"], ik_body_cm=round(100 * c["body"], 1))
    note(i, f"IK PLAN (picker): waist {math.degrees(float(w_ep[i])):+.0f} -> {math.degrees(yaw_t):+.0f} deg, approach el "
            f"{c['el']:+.0f} az {c['az']:+.0f}, {len(c['wps'])} descent waypoints, body {c['body'] * 100:+.1f} cm, "
            f"{len(res['cands'])} candidate(s), {ep_info[i]['ik_ms']} ms")
    if abs(yaw_t - float(w_ep[i])) > math.radians(1.0):
        w0 = float(w_ep[i])
        aim_w[i] = (w0, yaw_t, max(0.6, 1.875 * abs(yaw_t - w0) / WAIST_SPEED), 0.0)
        w_ep[i] = yaw_t
    return None


def ik_start_approach(i):
    """--control ik at READY: READY -> standoff -> the descent to the fruit, one joint path"""
    rm = robot_moves()
    c = ik_plan[i]
    qs = [rm.to_sim(q) for q in c["wps"]]
    start_chain(i, qs[:1])
    segs = chain[i]
    pts = [qs[0]] + qs[1:]
    for a, b in zip(pts[:-1], pts[1:]):
        segs.append((a, b, move_time(a, b, t_min=0.25, vmax=args.ik_vmax * args.speed)))
    ik_on[i] = True
    if RI:
        PLAN_P[i], PLAN_E[i] = frames()[0][i], odo_err()[i]
    a = aim_point(i)
    apple_goal[i] = a.clone()
    w = float(c["waist"])
    ap_ = torch.tensor(c["approach"], device=dev)
    nw = torch.tensor([math.cos(w) * float(ap_[0]) - math.sin(w) * float(ap_[1]),
                       math.sin(w) * float(ap_[0]) + math.cos(w) * float(ap_[1]), float(ap_[2])], device=dev)
    _, yaw = pelvis_axes(i, nw)
    cy, sy = math.cos(yaw), math.sin(yaw)
    P.normal[i] = torch.tensor([cy * float(nw[0]) - sy * float(nw[1]), sy * float(nw[0]) + cy * float(nw[1]), float(nw[2])], device=dev)
    if args.ik_balance:                                   # the approach axis from the leaning torso (the waist is turned)
        P.normal[i] = quat_apply(robot.data.body_quat_w[i, robot.data.body_names.index("torso_link")].view(1, 4), ap_.float().view(1, 3))[0]
    tw[i] = dict(back=[])
    ik_back_q[i] = qs[::-1] + [READY.clone()]


def ik_start_return(i):
    """--control ik: retrace the descent from the nearest waypoint (the picker's LIFT), then READY"""
    rev = ik_back_q[i] or [READY.clone()]
    k = min(range(len(rev)), key=lambda j: float((rev[j] - q_cmd[i]).abs().max()))
    pts = rev[k + 1:] if k + 1 < len(rev) else rev[-1:]
    start_chain(i, pts, **({"speed": args.carry_speed} if args.ik_balance and not outcome[i] else {}))
    ik_on[i] = True


def plan_step(i):
    """the smallest base shift (pelvis frame, m) after which the aim map scores the apple >= walk_q_goal
    -> (dx, dy, q) or None"""
    tp_, _, _ = frames()
    p0, _ = pelvis_axes(i, aim_point(i) - tp_[i])
    dxs = torch.arange(-0.15, 0.451, 0.05, device=dev)
    dys = torch.arange(-0.35, 0.351, 0.05, device=dev)
    nx, ny = len(dxs), len(dys)
    D = torch.stack(torch.meshgrid(dxs, dys, indexing="ij"), -1).reshape(-1, 2)
    P = p0.view(1, 3).repeat(len(D), 1)
    P[:, :2] -= D
    res = AIM.choose(P, env._fixed_waist_yaw[i].expand(len(D)), turn_waist=bool(args.aim_waist),
                     **({"tilts_deg": tuple(args.aim_tilts)} if args.aim_tilts else {}), **({"headings_deg": tuple(args.aim_headings)} if args.aim_headings else {}))
    q = res["q"].view(nx, ny)
    near = res["dist"].reshape(-1) <= args.walk_dist_goal
    # robust: the worst of the cell and its 4 neighbours (a few cm of walking error must stay in the reach space)
    # +-10 cm (two grid cells): the walker ends 6-10 cm off
    qr = -torch.nn.functional.max_pool2d(-q.view(1, 1, nx, ny), 5, stride=1, padding=2, ceil_mode=False)[0, 0].reshape(-1)
    qr = torch.where(torch.isfinite(qr), qr, torch.zeros_like(qr))
    Dn = D.norm(dim=-1)
    qf = q.reshape(-1)
    # the walker cannot do less than ~15 cm (2026-12-18 probe: 10 cm steps end half way); never closer than 30 cm in x
    valid = (Dn >= 0.149) & (D[:, 0] <= float(p0[0]) - 0.30)
    # keep clear of the basket: the 18 cm step of seed 11 env 10 left the hand resting on the rim (the arm then
    # snapped free when it moved -> the jerk in the walk video)
    _, yaw_ = pelvis_axes(i, torch.zeros(3, device=dev))
    cy_, sy_ = math.cos(yaw_), math.sin(yaw_)
    pw = base_xy(i).view(1, 2) + torch.stack([cy_ * D[:, 0] - sy_ * D[:, 1], sy_ * D[:, 0] + cy_ * D[:, 1]], -1)
    bkw = env.scene.env_origins[i, :2] + torch.tensor(bk.CENTER_XY, device=dev, dtype=torch.float32)
    valid &= (pw - bkw).norm(dim=-1) >= args.walk_basket_clear
    big = torch.full_like(Dn, 1e9)
    for qs_, tag, nr in ((qr, "robust", near), (qf, "plain", near), (qr, "robust, far", None), (qf, "plain, far", None)):
        ok = valid & (qs_ >= args.walk_q_goal)
        if nr is not None:
            ok &= nr
        if bool(ok.any()):
            k = int(torch.where(ok, Dn, big).argmin())
            return float(D[k, 0]), float(D[k, 1]), float(qf[k]), f"{tag}, {float(res['dist'].reshape(-1)[k]) * 100:.0f} cm from the shoulder"
    k = int(torch.where(valid, -qf, big).argmin())
    return float(D[k, 0]), float(D[k, 1]), float(qf[k]), "best"


def start_walk(i, dx, dy, then, why):
    """OPEN-LOOP velocity walk of (dx, dy) m in the pelvis frame (the real SetVelocity): one speed for both axes so
    the path is straight, smooth ramps; -> S_WALK"""
    mj_event(i, "walk", dx=dx, dy=dy, then=then)
    L = math.hypot(dx, dy)
    _, yaw0 = pelvis_axes(i, torch.zeros(3, device=dev))
    c, s_ = math.cos(yaw0), math.sin(yaw0)
    p0 = base_xy(i)
    goal = p0 + torch.tensor([c * dx - s_ * dy, s_ * dx + c * dy], device=dev)
    wk[i] = dict(goal=goal, then=then, p0=p0, dxy=(dx, dy), v=torch.zeros(2, device=dev), t_in=None, t_end=None, arm=False,
                 yaw0=yaw0)
    if then == "apple" and args.walk_carry and float((q_cmd[i] - READY).abs().max()) > 0.05:
        # carry the arm at READY (the robot's body cover passes it; HOME's abducted hand sits at basket-rim height)
        start_chain(i, [VIA, READY] if float((q_cmd[i] - HOME).abs().max()) < 0.05 else [READY])
        wk[i]["arm"] = True
    note(i, f"WALK {why}: ({dx * 100:+.0f}, {dy * 100:+.0f}) cm in the pelvis frame ({L * 100:.0f} cm), closed loop "
            f"on the base position, <= ({args.walk_v[0]:.2f}, {args.walk_v[1]:.2f}) m/s {where(i)}")
    go(i, S_WALK)


def needs_walk(i):
    """walk when the map doubts the reach OR the apple is far from the shoulder: benches 2026-12-18 (240 trees):
    ~90 % deposited up to 0.50 m from the shoulder, 8/20 at >= 0.55 m (reach misses, fingertip grasps)"""
    E_ = ep_info[i]
    return float(E_.get("aim_q", 1.0)) < args.walk_q or float(E_.get("aim_dist", 0.0)) > args.walk_dist


def start_walk_to_apple(i):
    if walk_n[i] >= args.walk_max:
        return False
    dx, dy, q, tag = plan_step(i)
    if os.environ.get("WALK_FORCE"):                      # debug: the same step on every tree
        dx, dy = (float(v) for v in os.environ["WALK_FORCE"].split(",")); tag = "forced"
    walk_n[i] += 1
    ep_info[i]["walks"] = walk_n[i]
    ep_info[i][f"walk{walk_n[i]}_cm"] = f"{dx * 100:+.0f} {dy * 100:+.0f}"
    start_walk(i, dx, dy, "apple", f"{walk_n[i]} (Q {float(ep_info[i].get('aim_q', 0)):.2f}, {float(ep_info[i].get('aim_dist', 0)) * 100:.0f} cm from the shoulder; "
                                  f"the map scores {q:.2f} after the step, {tag} choice)")
    return True


def start_reach(i):
    tries[i] += 1
    seated_try[i] = False
    path[i] = []
    reaimed[i] = False
    use_policy_hand[i] = False
    holding[i] = False
    pk_on[i] = False
    h_cmd[i] = H_REACH
    note(i, f"apple try {tries[i]} (waist {math.degrees(float(w_ep[i])):+.0f} deg): HOME -> READY")
    if float((q_cmd[i] - READY).abs().max()) < 0.05:     # carried at READY through a walk
        start_chain(i, [READY] if args.ready_back >= 1.0 else [READY + args.ready_back * (VIA - READY)])
    else:
        start_chain(i, [VIA] if args.ready_back >= 1.0 else [VIA, READY + args.ready_back * (VIA - READY)])
    ready_a0[i] = apple.data.root_pos_w[i].clone()
    ready_push[i] = 0.0
    go(i, S_TO_READY)


walk_n = [0] * N
ik_seen = [None] * N                               # (ik_balance) the sighting of the plan, torso frame at waist 0
ik_re = [0] * N                                    # (ik_balance) the try whose plan was already refreshed at READY
# --arm_start limp: the right arm as the real robot logs show it at power-on with the motors off (g1_logs, 7 sessions:
# shoulder roll ~0, the hand against the thigh) -> the escape path to HOME
LIMP_Q = {"limp_a": [0.02, -0.04, -0.15, 1.08, -0.01, 0.1, 0.0], "limp_b": [0.06, -0.02, -1.04, 1.3, 0.0, -0.05, -0.07],
          "limp_c": [0.01, -0.03, -1.21, 1.42, 0.18, -0.09, -0.02], "limp_d": [0.18, -0.03, -0.01, 1.45, -0.22, 0.11, -0.09],
          "limp_e": [-0.13, 0.06, -0.25, 1.31, -0.24, -0.04, 0.04], "limp_f": [0.16, -0.19, 0.01, 1.11, -0.18, 0.09, -0.11]}
escaped = [False] * N
esc_stat = [None] * N


def start_escape(i):
    """the arm starts limp (a logged power-on pose + noise) -> roll out first, then HOME (robot body cover 2026-12-18:
    the direct move / pitch-back / elbow-fold get worse than the start on 3-4 of the 6 logged starts; roll-first never)"""
    names = sorted(LIMP_Q)
    nm = names[int(torch.randint(len(names), (1,)))]
    qr = torch.tensor(LIMP_Q[nm], device=dev) + 0.03 * torch.randn(7, device=dev)
    q0 = q_term(qr.tolist())
    robot.write_joint_state_to_sim(q0.view(1, -1), torch.zeros(1, len(arm_ids), device=dev),
                                   joint_ids=arm_ids, env_ids=torch.tensor([i], device=dev))
    robot.set_joint_position_target(q0.view(1, -1), joint_ids=arm_ids, env_ids=torch.tensor([i], device=dev))
    q_cmd[i] = q0
    if hasattr(arm, "_prev_target"):                      # the rate limiter starts from the limp pose too
        arm._prev_target[i] = q0
        arm._prev_vel[i] = 0.0
    if args.arm_escape == "roll":
        mid = qr.clone()
        mid[1] = HOME_Q[1]
        mid[4:] = 0.0
        pts = [q_term(mid.tolist()), HOME]
    else:
        pts = [HOME]
    start_chain(i, pts)
    esc_stat[i] = dict(name=nm, lag=0.0, qd=0.0)
    note(i, f"ARM START limp ({nm} + noise): escape '{args.arm_escape}' -> HOME")
    go(i, S_ESCAPE)
wk = [None] * N
home_xy = torch.zeros(N, 2, device=dev)
CL0 = [None] * N                                   # close-phase reference (base xy, pocket, gravity) per env
GY_HIST = torch.zeros(N, 15, device=dev)          # |pelvis gyro| of the last 15 steps (0.3 s): close-gate features
CGATE = None
if args.close_gate:
    import json as _json
    CGATE = _json.load(open(args.close_gate))
    if args.close_gate_thr is not None:
        CGATE["thr"] = args.close_gate_thr
    print(f"[harvest sim] close gate {args.close_gate}: features {CGATE['features']}, thr {CGATE['thr']}, max wait {args.close_gate_max} s")


def cg_feats(i, t, wait_s):
    """Close-gate features: only what the robot measures (pelvis IMU, arm/waist encoders, time)."""
    _g = robot.data.projected_gravity_b[i]
    _g0 = G_PRE[i] if G_PRE[i] is not None else _g
    return dict(
        cg_delay_s=float(wait_s), cg_t_pre=float(t),
        cg_tilt_deg=math.degrees(math.acos(float((-_g[2]).clamp(-1, 1)))),
        cg_dtilt_deg=math.degrees(math.acos(float((_g * _g0).sum().clamp(-1, 1)))),
        cg_gyro_now=float(GY_HIST[i, -1]), cg_gyro_max=float(GY_HIST[i].max()), cg_gyro_mean=float(GY_HIST[i].mean()),
        cg_armvel=float(robot.data.joint_vel[i, arm_ids].norm()),
        cg_waist_deg=math.degrees(float(robot.data.joint_pos[i, robot.joint_names.index("waist_yaw_joint")])))


def cg_prob(f):
    z = CGATE["b"] + sum(w * (f[k] - m) / sd for k, w, m, sd in zip(CGATE["features"], CGATE["w"], CGATE["mean"], CGATE["std"]))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


G_PRE = [None] * N                                 # pelvis gravity at the first PREGRASP step of the tree
CG_DELAY = [0.0] * N                               # this tree's extra close wait (--close_delay_rand)
hold_xy = torch.zeros(N, 2, device=dev)            # (--loco *.npz, --loco_hold) where the base is kept between walks
hold_yaw = torch.zeros(N, device=dev)
hold_set = torch.zeros(N, dtype=torch.bool, device=dev)


def base_yaw_all():
    q = robot.data.root_quat_w
    return torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def station_keep():
    """--loco_hold: outside walks, a small closed-loop twist keeps the base at hold_xy / hold_yaw (the leg policy
    drifts 20-50 cm while the arm works)"""
    yaw = base_yaw_all()
    e = hold_xy - robot.data.root_pos_w[:, :2]
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    ex, ey = c * e[:, 0] + s_ * e[:, 1], -s_ * e[:, 0] + c * e[:, 1]
    v = torch.stack([ex, ey], -1) * args.loco_hold
    v = torch.where((e.norm(dim=-1) > args.loco_hold_db).unsqueeze(-1), v, torch.zeros_like(v))
    vmax = torch.tensor(args.loco_hold_v, device=dev)
    v = torch.maximum(torch.minimum(v, vmax), -vmax)
    eyaw = torch.atan2(torch.sin(hold_yaw - yaw), torch.cos(hold_yaw - yaw))
    wz = (args.walk_yaw_gain * eyaw).clamp(-0.4, 0.4)
    on = hold_set & (st != S_WALK)
    LOCO.cmd[:, 0] = torch.where(on, v[:, 0], LOCO.cmd[:, 0])
    LOCO.cmd[:, 1] = torch.where(on, v[:, 1], LOCO.cmd[:, 1])
    LOCO.cmd[:, 2] = torch.where(on, wz, LOCO.cmd[:, 2])


# -- leg odometry + IMU heading hold (2026-12-26) ------------------------------------------------------------------------
# What the robot has: the joint encoders (forward kinematics -> each foot relative to the pelvis) and the IMU
# (orientation). In sim the FK result is body_pos(foot) - root_pos (exact, as FK of the encoders), so the odometry's
# only error is foot slip, as on the robot. The stance foot is the lower one (1 cm hysteresis); while it stays the
# stance foot its world position is held, and the pelvis estimate = stance foot - its offset.
FOOT_IDS = [robot.data.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
odo_xy = torch.zeros(N, 2, device=dev)            # what the robot uses (with --odom_noise)
odo_raw = torch.zeros(N, 2, device=dev)
odo_nz = torch.zeros(N, 2, 2, device=dev)         # [slow, smoothed] error, m
odo_sg = torch.zeros(N, device=dev)
_odo_rng = np.random.default_rng((args.seed, 4242))      # its own generator: the trees of a seed do not change
odo_anchor = torch.zeros(N, 2, device=dev)
odo_stance = torch.zeros(N, dtype=torch.long, device=dev)
odo_on = torch.zeros(N, dtype=torch.bool, device=dev)
start_xy = torch.zeros(N, 2, device=dev)          # the tree's start (the robot is placed at a known spot)
start_yaw = torch.zeros(N, device=dev)
_ar = torch.arange(N, device=dev)


def odo_reset(i):
    rel = robot.data.body_pos_w[i, FOOT_IDS] - robot.data.root_pos_w[i]
    odo_raw[i] = robot.data.root_pos_w[i, :2]
    odo_stance[i] = int(torch.argmin(rel[:, 2]))
    odo_anchor[i] = odo_raw[i] + rel[int(odo_stance[i]), :2]
    if args.odom_noise > 0:
        # sigma so that the median |change| over 4 s of the 2 s process is odom_noise: 1.177 * sqrt(2 (1 - e^-2)) = 1.548
        odo_sg[i] = args.odom_noise / 100.0 / 1.548 * math.exp(0.7 * _odo_rng.normal())
        odo_nz[i] = 0.0
    odo_xy[i] = odo_raw[i]
    start_xy[i] = odo_xy[i]
    start_yaw[i] = base_yaw_all()[i]
    odo_on[i] = True


def odo_update():
    global odo_xy, odo_raw, odo_anchor, odo_stance
    rel = robot.data.body_pos_w[:, FOOT_IDS] - robot.data.root_pos_w[:, None]        # [N, 2, 3]
    z = rel[..., 2]
    cand = torch.argmin(z, dim=1)
    switch = (cand != odo_stance) & ((z[_ar, odo_stance] - z[_ar, cand]) > 0.01)
    new = torch.where(switch, cand, odo_stance)
    odo_anchor = torch.where(switch.unsqueeze(-1), odo_raw + rel[_ar, new, :2], odo_anchor)
    odo_stance = new
    odo_raw = torch.where(odo_on.unsqueeze(-1), odo_anchor - rel[_ar, odo_stance, :2], odo_raw)
    if args.odom_noise > 0:
        w_ = torch.tensor(_odo_rng.normal(size=(N, 2)), device=dev, dtype=torch.float32) * odo_sg.unsqueeze(-1)
        odo_nz[:, 0] += -odo_nz[:, 0] * dt / 2.0 + w_ * math.sqrt(2.0 * dt / 2.0)
        odo_nz[:, 1] += (odo_nz[:, 0] - odo_nz[:, 1]) * dt / 0.2
    odo_xy = torch.where(odo_on.unsqueeze(-1), odo_raw + odo_nz[:, 1], odo_xy)


def dep_walk_back(i, why):
    """walk back to the odometry's tree start (the basket side), carrying the apple; -> S_WALK -> S_CHECK"""
    away_o = odo_xy[i] - start_xy[i]
    bp, _ = pelvis_axes(i, torch.cat([-away_o, torch.zeros(1, device=dev)]))
    ep_info[i]["dep_walkback"] = int(ep_info[i].get("dep_walkback", 0) or 0) + 1
    start_walk(i, float(bp[0]), float(bp[1]), "back", f"back to the tree start: {why} (odometry: moved "
                                                      f"{float(away_o.norm()) * 100:.0f} cm)")


def dep_walk_ok(i):
    """a walk-back is possible: a walker, odometry on, budget left, and the odometry says the robot moved at least
    --dep_walk_min (the walk controller stops within 6 cm of its goal and the walker ignores tiny steps)"""
    return LOCO is not None and args.odom and args.dep_walk > 0 and \
        int(ep_info[i].get("dep_walkback", 0) or 0) < args.dep_walk_max and \
        float((odo_xy[i] - start_xy[i]).norm()) >= args.dep_walk_min


ext_bias = torch.zeros(N, 2, device=dev)


def ext_keep():
    """--ext_hold: keep the base at hold_xy (the tree start, or where a walk ended) from a noisy outside estimate"""
    est = robot.data.root_pos_w[:, :2] + ext_bias + args.ext_noise[1] * torch.randn(N, 2, device=dev)
    yaw = base_yaw_all()
    e = hold_xy - est
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    ex, ey = c * e[:, 0] + s_ * e[:, 1], -s_ * e[:, 0] + c * e[:, 1]
    v = torch.stack([ex, ey], -1) * args.ext_hold
    sp = v.norm(dim=-1, keepdim=True)
    v = torch.where(sp < args.ext_hold_vmin, v / sp.clamp(min=1e-6) * args.ext_hold_vmin, v)
    v = torch.where((e.norm(dim=-1) > args.ext_hold_db).unsqueeze(-1), v, torch.zeros_like(v))
    vmax = torch.tensor(args.loco_hold_v, device=dev)
    v = torch.maximum(torch.minimum(v, vmax), -vmax)
    on = hold_set & (st != S_WALK) & arm_close_mask()
    LOCO.cmd[:, 0] = torch.where(on, v[:, 0], LOCO.cmd[:, 0])
    LOCO.cmd[:, 1] = torch.where(on, v[:, 1], LOCO.cmd[:, 1])
    if args.walk_arm_close:
        off = (st != S_WALK) & ~arm_close_mask()
        LOCO.cmd[:, :2] = torch.where(off.unsqueeze(-1), torch.zeros_like(LOCO.cmd[:, :2]), LOCO.cmd[:, :2])


def arm_close_mask():
    """[N] bool: the arm is tucked or in the carry pose (walker commands allowed); all True without --walk_arm_close"""
    if not args.walk_arm_close:
        return torch.ones(N, dtype=torch.bool, device=dev)
    out = torch.zeros(N, dtype=torch.bool, device=dev)
    for s_ in (S_APPROACH, S_PREGRASP, S_GRASP, S_REGRASP, S_TWIST, S_RTWIST, S_JTWIST, S_ROLL, S_DETACH, S_RETURN,
               S_DEPOSIT, S_FLIP, S_TILT, S_RELEASE, S_TO_DEP):
        out |= st == s_
    out |= (st == S_CARRY_UP) & ~carry_ready
    return ~out


carry_ready = torch.zeros(N, dtype=torch.bool, device=dev)   # (carry_mode close) the arm is in the carry pose


def heading_keep():
    """--hold_heading: outside walks, turn back to the tree's start yaw (IMU); a dead band so the walker stands."""
    yaw = base_yaw_all()
    e = torch.atan2(torch.sin(start_yaw - yaw), torch.cos(start_yaw - yaw))
    wz = (args.hold_heading * e).clamp(-0.4, 0.4)
    wz = torch.where(e.abs() > math.radians(args.hold_heading_db), wz, torch.zeros_like(wz))
    on = odo_on & (st != S_WALK) & arm_close_mask()
    LOCO.cmd[:, 2] = torch.where(on, wz, LOCO.cmd[:, 2])
    if args.walk_arm_close:
        LOCO.cmd[:, 2] = torch.where((st != S_WALK) & ~arm_close_mask(), torch.zeros_like(LOCO.cmd[:, 2]), LOCO.cmd[:, 2])


def fail(i, why):
    """No apple in the hand: open, back to READY by the policy if needed, HOME, then the next try / tree."""
    note(i, f"MISS: {why}")
    ep_info[i].setdefault("fail_state", NAMES[int(st[i])])
    ep_info[i].setdefault("fail_t", round(float(sim_t), 2))
    kp_goal[i] = KP_SOFT
    h_cmd[i] = H_OPEN
    use_policy_hand[i] = False
    learn_arm[i] = False
    sr_flag[i] = True
    holding[i] = False
    pk_on[i] = False
    outcome[i] = why


def finish_fail(i):
    if args.one_try and args.retry_on_tree > 0:
        # (2026-12-24) the apple is still hanging (on the robot: the head camera sees it again once the arm is home):
        # go once more for it, with a fresh detection, while the tree's time budget lasts
        on_tree = bool(T().target_stem.active[i]) and not bool(T().target_stem.broken[i])
        if RI:
            on_tree = take_sight(i)                            # the head camera finds it again from HOME
        ep_info[i].setdefault("try1_outcome", outcome[i][:60])
        if on_tree and tries[i] <= args.retry_on_tree and sim_t < args.max_s - args.retry_min_left_s:
            note(i, f"RETRY {tries[i]}: the apple is still on the tree ({outcome[i][:60]})")
            ep_info[i]["tries"] = tries[i] + 1
            if IK and args.ik_balance and ik_aim(i) == "stop":
                return
            begin_apple(i, new_tree=False)
            return
    if args.one_try:
        note(i, "episode over (miss)")
        go(i, S_DONE)
        return
    on_tree = bool(T().target_stem.active[i]) and not bool(T().target_stem.broken[i])
    if on_tree and tries[i] < args.max_tries:
        begin_apple(i, new_tree=False)
    else:
        note(i, "the fruit is off the tree (or out of tries): a new tree")
        T().new_tree[i] = True
        T().next_request[i] = True
        go(i, S_START)


# ── MuJoCo validation dump (--mj_dump) ──
def _l(x, nd=5):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), nd).tolist()
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (list, tuple)):
        return [_l(v, nd) for v in x]
    return x


MJREC = []                                         # (t, joint targets [N, J], walker cmd [N, 3], root pos, root quat, apple, q)


def mj_event(i, kind, **kw):
    if not args.mj_dump:
        return
    ev = ep_info[i].setdefault("_mj", [])
    ev.append(dict(t=round(float(sim_t), 3), kind=kind, **{k: _l(v) for k, v in kw.items()}))


def _stem_dump(stem, i):
    keys = ["pivot", "pivot0", "l0", "t_rest", "u0", "stem_b", "quat0", "axis", "end_local", "k_pull", "k_lat", "k_bend",
            "k_twist", "c_pull", "c_bend", "c_twist", "f_break", "m_bend_break", "m_twist_break", "rest_force", "active",
            "broken", "pend", "s_ratio", "theta_d"]
    return {k: _l(getattr(stem, k)[i]) for k in keys if hasattr(stem, k)}


def mj_scene(i):
    if not args.mj_dump:
        return
    Tt = T()
    org = env.scene.env_origins[i]
    sc = dict(origin=_l(org), root_pos=_l(robot.data.root_pos_w[i]), root_quat=_l(robot.data.root_quat_w[i]),
              joint_names=list(robot.joint_names), joint_pos=_l(robot.data.joint_pos[i]),
              waist_yaw=_l(w_ep[i]), meas_bias=_l(meas_bias[i]) if isinstance(meas_bias[i], torch.Tensor) else [0.0, 0.0, 0.0],
              apple_radius=_l(env._apple_radius[i]) if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) else 0.04,
              trunk_base=_l(Tt.trunk[i]), trunk_kink=_l(Tt.trunk_kink[i]), trunk_lean=_l(Tt.trunk_lean[i]),
              basket_local=_l(B_LOCAL) if B_LOCAL is not None else None,
              basket=dict(center_xy=list(bk.CENTER_XY), stand_size=list(bk.STAND_SIZE), stand_style=bk.STAND_STYLE,
                          floor_z=bk.FLOOR_Z, rim_z=bk.RIM_Z, inner_r=bk.INNER_RADIUS, depth=bk.DEPTH,
                          floor_t=bk.FLOOR_THICKNESS, slat_n=bk.SLAT_COUNT, slat_w=bk.SLAT_WIDTH, slat_t=bk.SLAT_THICKNESS,
                          ring_h=bk.RING_HEIGHT, table_top=bk.TABLE_TOP, leg_r=bk.TABLE_LEG_R),
              apples=[])
    S_ = getattr(env, "_sway", None)
    if S_ is not None:
        sc["sway"] = dict(scale=_l(S_.scale[i]), H=_l(S_.H[i]), k=_l(S_.k[i]), zeta=_l(S_.zeta[i]),
                          r_low=_l(TKC.SWAY_CFG["r_low"]), r_top=_l(TKC.SWAY_CFG["r_top"]),
                          p_low=_l(S_.p_low[i]), q_top=_l(S_.q_top[i]))
    for k in range(Tt.n):
        o = Tt.objs[k]
        stem = Tt.target_stem if k == 0 else Tt.stems[k]
        try:
            _m = float(o.root_physx_view.get_masses()[i].sum())
        except Exception:
            _m = 0.15
        sc["apples"].append(dict(entity=k, pos=_l(o.data.root_pos_w[i]), quat=_l(o.data.root_quat_w[i]), mass=round(_m, 4),
                                 parked=bool(parked[i, k]) if k > 0 else False, stem=_stem_dump(stem, i)))
    ep_info[i]["_mj_scene"] = sc
    ep_info[i]["_mj"] = []


def mj_goal(i, g):
    if not args.mj_dump:
        return
    name, tgt, nrm, fin, fon, via, adv = g
    tp_, tq_, sh_ = frames()
    mj_event(i, "goal", name=name, target=tgt, normal=nrm, finger=fin, finger_on=fon, via=via, adv=adv,
             torso_pos=tp_[i], torso_quat=tq_[i], root_pos=robot.data.root_pos_w[i], root_quat=robot.data.root_quat_w[i],
             apple=apple.data.root_pos_w[i], aim=aim_point(i), waist=w_cmd[i])


# ── video ──
video = None
if args.video:
    centre = env.scene.env_origins.mean(0).cpu().numpy()
    spread = float(env.scene.env_origins[:, 1].max() - env.scene.env_origins[:, 1].min())
    eye = args.cam_eye or (-2.2 - 0.3 * spread, -3.0 - 0.9 * spread, 2.4 + 0.45 * spread)
    look = args.cam_lookat or (0.4, -0.3, 0.6)
    if args.cam_env is not None:                         # frame one env of the grid: eye / lookat relative to ITS origin
        centre = env.scene.env_origins[args.cam_env].cpu().numpy()
    env.viewport_camera_controller.update_view_location(
        eye=tuple(float(c + e) for c, e in zip(centre, eye)), lookat=tuple(float(c + l) for c, l in zip(centre, look)))
    import imageio
    os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
    video = imageio.get_writer(args.video, fps=args.video_fps, codec="libx264", quality=8, macro_block_size=8)
    video_every = max(1, round(1.0 / (args.video_fps * dt)))



# ── the joint-angle sphere fit and the regrasp ──
HAND_PTS = None
if SYNC:
    _hp = np.load(os.path.join(REPO, "envs", "assets", "hand_collision_points.npz"))
    _FIT_LINKS = {"thumb": ["right_hand_thumb_1_link", "right_hand_thumb_2_link"],
                  "index": ["right_hand_index_0_link", "right_hand_index_1_link"],
                  "middle": ["right_hand_middle_0_link", "right_hand_middle_1_link"],
                  "palm": ["right_hand_palm_link"]}
    HAND_PTS = {ln: (robot.data.body_names.index(ln), torch.tensor(_hp[ln][::2], device=dev))
                for lns in _FIT_LINKS.values() for ln in lns}
_FINGER_J = {"thumb": ("thumb_1", "thumb_2"), "index": ("index_0", "index_1"), "middle": ("middle_0", "middle_1")}
_G1 = torch.linspace(-1.0, 1.0, 11, device=dev)
_GRID = torch.stack(torch.meshgrid(_G1, _G1, _G1, indexing="ij"), -1).reshape(-1, 3)


def _sphere_fit(i, blocked, r, prior, c0):
    """The apple centre (world) from the hand pose alone: a sphere of radius r that each BLOCKED finger touches
    (its nearest link surface on the sphere), no link enters, near the camera's estimate `prior` (weak pull);
    coarse-to-fine grid search around c0."""
    P = {ln: robot.data.body_pos_w[i, b] + quat_apply(robot.data.body_quat_w[i, b].expand(len(pt), 4), pt)
         for ln, (b, pt) in HAND_PTS.items()}
    best, span = c0.clone(), 0.04
    for _ in range(4):
        C = best + _GRID * span
        cost = 0.01 * ((C - prior) ** 2).sum(-1)
        for f, lns in _FIT_LINKS.items():
            dl = torch.stack([torch.cdist(C, P[ln]).min(-1).values - r for ln in lns])
            cost = cost + (torch.relu(-dl) ** 2).sum(0)
            if f != "palm" and blocked[f]:
                cost = cost + dl.min(0).values ** 2
        k = int(cost.argmin())
        best, span = C[k].clone(), span * 0.3
    return best, float(cost[k])


def grasp_fit(i):
    """After a close: which fingers are blocked (encoders: lagging their command, not at a joint limit) and the
    sphere fit -> dict (e = fitted centre - pocket, world; sim-truth error for the log)."""
    qh = robot.data.joint_pos[i, hand._joint_ids]
    lag = (h_cmd[i] - qh) * _dir
    lim = robot.data.soft_joint_pos_limits[i, hand._joint_ids]
    at_lim = ((qh - lim[:, 0]).abs() < 0.03) | ((lim[:, 1] - qh).abs() < 0.03)
    blocked = {f: any(float(lag[_WJ[n]]) > args.block_lag and not bool(at_lim[_WJ[n]]) for n in js)
               for f, js in _FINGER_J.items()}
    pk = pocket_now()[0][i]
    prior = apple_goal[i] if apple_goal[i] is not None else pk
    if RI and apple_goal[i] is not None:
        prior = prior + sight_shift(i, plan=True)
    r = rhat[i] if rhat[i] is not None else 0.04
    c, cost = _sphere_fit(i, blocked, r, prior, pk)
    if os.environ.get("FIT_DEBUG"):
        tru_ = apple.data.root_pos_w[i]
        for nm_, cc in (("fit", c), ("truth", tru_), ("prior", prior)):
            ds = {}
            for f, lns in _FIT_LINKS.items():
                for ln in lns:
                    b_, pt = HAND_PTS[ln]
                    Pw = robot.data.body_pos_w[i, b_] + quat_apply(robot.data.body_quat_w[i, b_].expand(len(pt), 4), pt)
                    ds[ln.replace("right_hand_", "").replace("_link", "")] = round((float((Pw - cc).norm(dim=-1).min()) - r) * 1000, 1)
            print(f"[fitdbg] {nm_}: r {r * 1000:.1f} true r {float(env._apple_radius[i]) * 1000:.1f} mm; link surface - sphere (mm) {ds}", flush=True)
    e = c - pk
    pq = robot.data.body_quat_w[i:i + 1, palm_id]
    tru = apple.data.root_pos_w[i]
    e_palm_t = quat_apply_inverse(pq, e.view(1, 3))[0]
    corr_palm = (e_palm_t - torch.tensor(args.regrasp_target, device=dev)) * torch.tensor(args.regrasp_axes, device=dev)
    out = dict(c=c, e=e, e_norm=float(e.norm()), e_palm=e_palm_t.cpu().numpy(),
               corr=quat_apply(pq, corr_palm.view(1, 3))[0], corr_palm=corr_palm.cpu().numpy(),
               corr_norm=float(corr_palm.norm()),
               blocked=blocked, free_any=not all(blocked.values()),
               blocked_s="".join(f[0].upper() if b else f[0] for f, b in blocked.items()),
               lag=[float(lag[_WJ[n]]) for f in _FINGER_J for n in _FINGER_J[f]], cost=cost,
               err_true=float((c - tru).norm()), true_off=float((tru - pk).norm()))
    out["close"] = rg_n[i] + 1
    last_fit[i] = out
    return out


def start_regrasp(i, dec):
    """The fingers open a little (a finger that closed on air: to the cup, it is curled past the fruit), then
    regrasp_step moves the pocket onto the fitted centre."""
    dec["regrasp"] = True
    rg_n[i] += 1
    holding[i] = False
    pk_on[i] = False
    qh = robot.data.joint_pos[i, hand._joint_ids].clone()
    h1 = qh.clone()
    for f, js in _FINGER_J.items():
        for n in js:
            k = _WJ[n]
            h1[k] = H_CUP[k] if not dec["blocked"][f] else qh[k] - args.regrasp_open * _dir[k]
            if float((h1[k] - H_OPEN[k]) * _dir[k]) < 0:
                h1[k] = H_OPEN[k]
    e = dec["corr"]
    if float(e.norm()) > args.regrasp_max_m:
        e = e * (args.regrasp_max_m / float(e.norm()))
    rg[i] = dict(phase="open", h0=h_cmd[i].clone(), h1=h1, palm_t=robot.data.body_pos_w[i, palm_id] + e,
                 palm_q=robot.data.body_quat_w[i, palm_id].clone())
    note(i, f"REGRASP {rg_n[i]}: {'a finger closed on air' if dec['free_any'] else 'off centre'} "
            f"({dec['blocked_s']}), move the hand {np.round(dec['corr_palm'] * 100, 1).tolist()} cm (palm frame)")
    go(i, S_REGRASP)


def start_seat(i):
    """--seat_in: before the first close, the hand in its cup, the palm advances along its normal up to --seat_in m and
    stops as soon as the palm pads read (the reach leaves the palm 0-4 cm from the fruit)."""
    seated_try[i] = True
    pq = robot.data.body_quat_w[i:i + 1, palm_id]
    nrm_ = quat_apply(pq, torch.tensor([[0.0, 1.0, 0.0]], device=dev))[0]
    rg[i] = dict(phase="open", h0=h_cmd[i].clone(), h1=H_CUP.clone(), push=True, y0=true_off_palm(i),
                 palm_t=robot.data.body_pos_w[i, palm_id] + args.seat_in * nrm_, palm_q=pq[0].clone())
    note(i, f"SEAT: the palm up to {args.seat_in * 100:.1f} cm along its normal until its pads read")
    go(i, S_REGRASP)


def start_push(i, palm_n):
    """PUSH-IN: the touching fingers loosen, the palm goes --push_in along its normal (into the apple)."""
    push_n[i] += 1
    holding[i] = False
    pk_on[i] = False
    qh = robot.data.joint_pos[i, hand._joint_ids].clone()
    h1 = qh.clone()
    for n, k in _WJ.items():
        h1[k] = qh[k] - args.regrasp_open * _dir[k]
        if float((h1[k] - H_OPEN[k]) * _dir[k]) < 0:
            h1[k] = H_OPEN[k]
    pq = robot.data.body_quat_w[i:i + 1, palm_id]
    nrm_ = quat_apply(pq, torch.tensor([[0.0, 1.0, 0.0]], device=dev))[0]
    rg[i] = dict(phase="open", h0=h_cmd[i].clone(), h1=h1, push=True, y0=true_off_palm(i),
                 palm_t=robot.data.body_pos_w[i, palm_id] + args.push_in * nrm_,
                 palm_q=robot.data.body_quat_w[i, palm_id].clone())
    note(i, f"PUSH-IN: palm pads {palm_n:.1f} N (not seated): loosen, palm {args.push_in * 100:.1f} cm along its normal")
    go(i, S_REGRASP)


class RobotMoves:
    """scripts/robot_moves_server.py in the robot python: the robot's twist plan, joint-path timing, body cover."""
    PY = os.path.expanduser("~/miniconda3/envs/g1_dex3_sim2real/bin/python")

    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([self.PY, os.path.join(REPO, "scripts", "robot_moves_server.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        hello = json.loads(self.p.stdout.readline())
        assert hello.get("ready"), hello
        self.dt = float(hello["dt"])
        _ro = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
        self.arm_idx = [arm_names.index(f"right_{n}_joint") for n in _ro]            # robot order <- sim order
        _dx = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
        self.hand_idx = [hand_names.index(f"right_hand_{n}_joint") for n in _dx]

    def ask(self, **m):
        self.p.stdin.write(json.dumps(m) + "\n")
        out = json.loads(self.p.stdout.readline())
        if "error" in out:
            raise RuntimeError(f"robot_moves_server: {out['error']}")
        return out

    def to_robot(self, q):
        return [float(q[k]) for k in self.arm_idx]

    def to_sim(self, qr):
        q = torch.zeros(len(arm_names), device=dev)
        for j, k in enumerate(self.arm_idx):
            q[k] = float(qr[j])
        return q

    def ctx(self, i):
        hq = robot.data.joint_pos[i, hand._joint_ids]
        return dict(waist=[float(robot.data.joint_pos[i, wj]), 0.0, 0.0], hand=[float(hq[k]) for k in self.hand_idx])

    def path_ok(self, i, q0, q1):
        tr = self.ask(op="traj", points=[self.to_robot(q0), self.to_robot(q1)], vmax=args.move_vmax)["traj"]
        if len(tr) < 2:                              # a zero-length step: the server's path check needs 2 points
            tr = [self.to_robot(q0), self.to_robot(q1)]
        return self.ask(op="check", traj=tr, **self.ctx(i))


RM = None


def robot_moves():
    global RM
    if RM is None:
        RM = RobotMoves()
    return RM


def move_time(q0, q1, t_min=0.5, vmax=None):
    """quintic move time: peak joint speed (1.875 D / T) <= vmax and peak acceleration (5.77 D / T^2) <= 8 rad/s^2"""
    D = float((q1 - q0).abs().max())
    return max(t_min, 1.875 * D / (vmax or args.move_vmax), math.sqrt(5.774 * D / 8.0))


def checked_step(i, q1):
    """a Jacobian target q1 from q_cmd: the robot's body cover along the straight joint path; halved twice, then
    None (skip)."""
    if not args.body_check:
        return q1, None
    q0 = q_cmd[i].clone()
    for k in range(3):
        c = robot_moves().path_ok(i, q0, q1)
        if c["ok"]:
            return q1, (k, c["worst"])
        note(i, f"  body check: the Jacobian step {'collides' if k == 0 else 'still collides'} (body cover worst "
                f"{c['worst'] * 100:+.1f} cm): {'halved' if k < 2 else 'skipped'}")
        q1 = q0 + 0.5 * (q1 - q0)
    ep_info[i]["body_skips"] = ep_info[i].get("body_skips", 0) + 1
    return None, None


def start_rtwist(i):
    """the ROBOT's twist (robot_moves_server: ToyHarvest.twist's plan) -> S_RTWIST, or straight to the pull"""
    RMv = robot_moves()
    q0 = q_cmd[i].clone()
    r = RMv.ask(op="twist", q0=RMv.to_robot(q0), **RMv.ctx(i))
    if r["pts"] is None:
        note(i, f"TWIST skipped ({r['why']}): DETACH {where(i)}")
        ep_info[i]["twist_deg"] = 0
        start_detach(i)
        go(i, S_DETACH)
        return
    q0r = RMv.to_robot(q0)
    Tw = HC["twist"]
    out = RMv.ask(op="traj", points=[q0r] + r["pts"], vmax=float(Tw.get("speed_rad_s", 0.8)))["traj"]
    back = RMv.ask(op="traj", points=[r["pts"][-1]] + list(reversed(r["pts"][:-1])) + [q0r],
                   vmax=float(Tw.get("speed_rad_s", 0.8)))["traj"]
    rt[i] = dict(out=torch.stack([RMv.to_sim(q) for q in out]), back=torch.stack([RMv.to_sim(q) for q in back]),
                 hold=float(Tw.get("hold_s", 0.2)), dt=RMv.dt, deg=r["deg"], q0=q0, broke=None)
    ep_info[i]["twist_deg"] = r["deg"]
    _P = torch.stack([RMv.to_sim(q) for q in [q0r] + r["pts"]])
    ep_info[i]["twist_s"] = round(len(out) * RMv.dt, 2)
    ep_info[i]["twist_joint_rad"] = round(float((_P[1:] - _P[:-1]).abs().sum(0).max()), 2)
    note(i, f"TWIST {r['deg']:+.0f} deg about the palm normal (the robot's plan; body cover worst "
            f"{r.get('worst', float('nan')) * 100:+.1f} cm), {len(out) * RMv.dt:.1f} s + hold + back {where(i)}")
    go(i, S_RTWIST)


rt = [None] * N


def rg_palm(i):
    """the regrasp's palm target; --robot_info: it moves with the torso (encoders only)"""
    R_ = rg[i]
    return R_["palm_t"] + (frames()[0][i] - R_["tp0"]) if RI else R_["palm_t"]


def regrasp_step(i):
    """ONE damped-least-squares Jacobian step of the arm toward the regrasp palm target (orientation kept), on the
    commanded targets (harvest.DifferentialIK.step); the other envs' rows are not used."""
    pos = robot.data.body_pos_w[:, palm_id].clone()
    quat = robot.data.body_quat_w[:, palm_id].clone()
    pos[i], quat[i] = rg_palm(i), rg[i]["palm_q"]
    return ik.step(pos, quat, base=q_cmd, max_dq=0.15)[i].clone()


GREEN, ORANGE, BLUE = (60, 255, 60), (255, 150, 0), (80, 160, 255)


def _ring(img, u, v, r, txt=None, col_=GREEN, cross=False, below=False):
    """a ring + centre dot (or an X) with a dark outline at pixel (u, v), drawn on top of everything"""
    import cv2
    c = (int(round(u)), int(round(v)))
    if not (-r <= c[0] < img.shape[1] + r and -r <= c[1] < img.shape[0] + r):
        return
    for col, th in (((0, 0, 0), 4), (col_, 2)):
        if cross:
            cv2.line(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), col, th, cv2.LINE_AA)
            cv2.line(img, (c[0] - r, c[1] + r), (c[0] + r, c[1] - r), col, th, cv2.LINE_AA)
        else:
            cv2.circle(img, c, r, col, th, cv2.LINE_AA)
            cv2.circle(img, c, max(2, r // 5), col, -1 if th == 2 else th, cv2.LINE_AA)
    if txt:
        org = (c[0] + r + 4, c[1] + (r + 14 if below else 5))
        for col, th in (((0, 0, 0), 4), (col_, 1)):
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th, cv2.LINE_AA)


def _headcam_project(p_w):
    """world point -> (u, v) in the head camera's 424x240 image by the camera model the tracker uses
    (visible_reach.camera_pose_w: torso_link pose x the calibrated A, t), or None behind it"""
    from envs.mdp.visible_reach import camera_pose_w
    pos, R = camera_pose_w(env, CAMERA_D435I)
    pc = (p_w - pos[OV]) @ R[OV]
    if float(pc[2]) < 0.02:
        return None
    c = CAMERA_D435I
    return float(c["cx"] + c["fx"] * pc[0] / pc[2]), float(c["cy"] - c["fy"] * pc[1] / pc[2])


# ── --cam_move: the camera follows the robot and cuts between shots, smoothly (2nd-order filter, orbit by the back) ──
CAM_F = None                 # filtered [az deg, el deg, dist, lx, ly, lz] and its first stage
CAM_SHOT = [None, 0.0]


def _cam_target(i):
    """the shot for env i's state -> (az deg, el deg, dist m, lookat [3] world), az in [0, 360) about the look point"""
    s = int(st[i])
    b = robot.data.root_pos_w[i].clone()
    b[2] = 0.0
    close_states = (S_PREGRASP, S_GRASP, S_REGRASP, S_TWIST, S_RTWIST, S_JTWIST, S_ROLL, S_DETACH)
    near = s == S_APPROACH and float(fruit_to_pocket()[i]) < args.cam_close_near
    if s in close_states or near:
        shot = "close"
        look = apple.data.root_pos_w[i].clone()
        look[2] -= 0.03
        eye_rel = torch.tensor(args.cam_close, device=dev)
    elif s in (S_START, S_ESCAPE, S_WALK):
        shot = "walk"
        look = b + torch.tensor(args.cam_walk_look, device=dev)
        eye_rel = torch.tensor(args.cam_walk_eye, device=dev) - torch.tensor(args.cam_walk_look, device=dev)
    else:
        shot = "wide"
        look = b + torch.tensor(args.cam_wide_look, device=dev)
        eye_rel = torch.tensor(args.cam_wide_eye, device=dev) - torch.tensor(args.cam_wide_look, device=dev)
    d = float(eye_rel.norm())
    az = math.degrees(math.atan2(float(eye_rel[1]), float(eye_rel[0]))) % 360.0
    el = math.degrees(math.asin(float(eye_rel[2]) / d))
    return shot, torch.tensor([az, el, d, float(look[0]), float(look[1]), float(look[2])], device=dev)


def cam_director(h):
    global CAM_F
    i = args.cam_env if args.cam_env is not None else 0
    shot, tgt = _cam_target(i)
    if CAM_F is None:
        CAM_F = [tgt.clone(), tgt.clone()]
    if shot != CAM_SHOT[0]:
        CAM_SHOT[0], CAM_SHOT[1] = shot, sim_t
    a = 1.0 - math.exp(-h / args.cam_tau)
    CAM_F[0] = CAM_F[0] + a * (tgt - CAM_F[0])
    CAM_F[1] = CAM_F[1] + a * (CAM_F[0] - CAM_F[1])
    az, el, d = math.radians(float(CAM_F[1][0])), math.radians(float(CAM_F[1][1])), float(CAM_F[1][2])
    look = CAM_F[1][3:6]
    eye = look + torch.tensor([d * math.cos(el) * math.cos(az), d * math.cos(el) * math.sin(az), d * math.sin(el)], device=dev)
    env.viewport_camera_controller.update_view_location(eye=tuple(float(v) for v in eye), lookat=tuple(float(v) for v in look))


def _viewport_project(p_w):
    """world point -> pixel (u, v) in the rendered viewport frame, or None behind the camera"""
    from pxr import Usd, UsdGeom, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(env.viewport_camera_controller.cfg.cam_prim_path)
    cam = UsdGeom.Camera(prim)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pc = m.GetInverse().Transform(Gf.Vec3d(*[float(x) for x in p_w]))
    if pc[2] >= -1e-3:
        return None
    W, H = args.video_res
    s_ = float(cam.GetFocalLengthAttr().Get()) / (0.5 * float(cam.GetHorizontalApertureAttr().Get())) * 0.5 * W
    return W / 2 + s_ * pc[0] / -pc[2], H / 2 - s_ * pc[1] / -pc[2]


_RAMP = [(251, 226, 205), (244, 197, 158), (236, 167, 109), (229, 135, 57), (191, 106, 37), (149, 79, 24), (107, 54, 13)]
_RAMP = [(c[2], c[1], c[0]) for c in _RAMP]      # tactile_force_gui's ramp (#cde2fb .. #0d366b), as RGB


def _ramp_rgb(v):
    v = min(max(v, 0.0), 1.0) * (len(_RAMP) - 1)
    k = min(int(v), len(_RAMP) - 2)
    f = v - k
    return tuple(int(round(a + (b - a) * f)) for a, b in zip(_RAMP[k], _RAMP[k + 1]))


def _tactile_panel(img, W_=440, H_=450, full_n=15.0):
    """Top right: the 9 pads as the grasp reads them (pad_forces: pad face only, the real-pad dead band, gain, noise,
    dead taxels), on the hand schematic of scripts/tactile_monitor.py (top-down, data x 0..1.05, y 0.05..1.0)."""
    import cv2
    from scripts import tactile_layout as TL
    x0, y0 = img.shape[1] - W_ - 20, 20
    pan = np.full((H_, W_, 3), (252, 252, 251), np.uint8)
    hh = H_ - 110
    X = lambda x: int(x * W_ / 1.05)
    Y = lambda y: int((1.0 - y) * hh / 0.95)
    ol, fill = (150, 148, 140), (244, 243, 239)
    for (bx, by, bw, bh) in ((0.32, 0.28, 0.34, 0.28), (0.25, 0.55, 0.11, 0.40), (0.48, 0.55, 0.11, 0.44)):
        cv2.rectangle(pan, (X(bx), Y(by + bh)), (X(bx + bw), Y(by)), fill, -1)
        cv2.rectangle(pan, (X(bx), Y(by + bh)), (X(bx + bw), Y(by)), ol, 2, cv2.LINE_AA)
    cv2.ellipse(pan, (X(0.77), Y(0.28)), (X(0.17), int(0.075 * hh / 0.95)), 35, 0, 360, fill, -1)
    cv2.ellipse(pan, (X(0.77), Y(0.28)), (X(0.17), int(0.075 * hh / 0.95)), 35, 0, 360, ol, 2, cv2.LINE_AA)
    f9 = pad_forces()[OV].cpu().numpy()
    R_ = getattr(env, "_tactile_realism", None)
    alive = R_["alive"][OV].cpu().numpy() if R_ is not None else np.ones(9)
    for k, tx in enumerate(TL.TAXELS):
        c = (X(tx.xy[0]), Y(tx.xy[1]))
        dead = alive[k] < 0.5
        col = (195, 194, 183) if dead else _ramp_rgb(f9[k] / full_n)
        cv2.circle(pan, c, 22, col, -1, cv2.LINE_AA)
        cv2.circle(pan, c, 22, (60, 60, 60), 1, cv2.LINE_AA)
        txt = "dead" if dead else f"{f9[k]:.1f}"
        tc = (255, 255, 255) if (not dead and f9[k] / full_n > 0.45) else (20, 20, 20)
        cv2.putText(pan, txt, (c[0] - 17, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tc, 1, cv2.LINE_AA)
    cv2.putText(pan, "pads (N), as the grasp reads them", (8, hh + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(pan, "palm: 3 pads on one sim link", (8, hh + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    F = last_fit[OV]
    if F is not None:
        bl, lag = F["blocked"], F["lag"]
        put = lambda txt, k: cv2.putText(pan, txt, (8, hh + 50 + 19 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1,
                                         cv2.LINE_AA)
        put(f"close {F['close']} (joints): " + "  ".join(
            f"{f} {'ON' if bl[f] else 'AIR'} {max(lag[2 * j], lag[2 * j + 1]):.2f}"
            for j, f in enumerate(("thumb", "index", "middle"))), 0)
        put(f"fit: centre - pocket {F['e_norm'] * 100:.1f} cm (sim truth {F['true_off'] * 100:.1f}, err "
            f"{F['err_true'] * 1000:.0f} mm)", 1)
        if F.get("corr_norm") is not None:
            put(f"correction x/z {np.round(F['corr_palm'][[0, 2]] * 100, 1).tolist()} cm"
                + ("  -> REGRASP" if F.get("regrasp") else ""), 2)
    cv2.rectangle(pan, (0, 0), (W_ - 1, H_ - 1), (255, 204, 0), 3)
    img[y0:y0 + H_, x0:x0 + W_] = pan


def _annot_lines():
    """(title, lines): what drives each part of the robot in env OV's current state"""
    s = int(st[OV])
    walking = s == S_WALK
    cmd = LOCO.cmd[OV, :3].abs().max().item() if LOCO is not None else 0.0
    if LOCO is None:
        legs = "fixed base"
    elif walking:
        legs = "Unitree walker (RL): walk-in step"
    elif cmd > 1e-4:
        legs = ("Unitree walker (RL): station keeping (outside camera) + IMU heading" if args.ext_hold > 0
                else "Unitree walker (RL): IMU heading hold")
    else:
        legs = "Unitree walker (RL): standing (arm out: no walking)"
    pol = "v6.5 arm-pose policy (RL)"
    arm = {S_APPROACH: f"{pol}: staging -> apple", S_RETURN: f"{pol}: back out with the apple", S_DEPOSIT: f"{pol}: over the basket, palm down",
           S_RTWIST: "robot's twist plan (scripted, body-checked)", S_TWIST: "twist (scripted)", S_DETACH: "pull: own approach path backwards",
           S_REGRASP: "regrasp: small Jacobian step", S_TO_DEP: "carry: scripted joint path (READY -> VIA -> DEPOSIT)",
           S_TO_READY: "scripted joint path to READY", S_CHECK: "holding at READY (brake, settle)",
           S_GRASP: "holding still", S_PREGRASP: "holding still", S_RELEASE: "holding still",
           S_FAILHOME: "scripted joint path home", S_DEP_HOME: "scripted joint path home",
           S_CARRY_UP: f"{pol}: carry pose by the body, palm {args.carry_angle:.0f} deg (lateral)",
           S_SETTLE: f"{pol}: carry pose, palm {args.carry_angle:.0f} deg (settle)"}.get(s, "scripted joint path")
    if s == S_DEPOSIT and args.carry_up and args.carry_angle < 179.0:
        arm = f"{pol}: to the basket, palm turning down"
    hand = {S_PREGRASP: "cup", S_GRASP: "SYNC close: tactile touch + preload", S_REGRASP: "open, re-close",
            S_RELEASE: "open (release)"}.get(s, "closed: holding the apple"
                                             if S_RTWIST == s or S_DETACH <= s <= S_DEPOSIT or s in (S_CARRY_UP, S_SETTLE) else "open")
    waist = "scripted turn to the deposit yaw" if s in (S_TO_DEP, S_WAIST_DEP, S_CARRY_UP) else "held at the aim map's yaw"
    dec = ["aim map (world model): waist yaw + approach direction, noisy trunk bearing"]
    if GRIP is not None:
        dec.append(f"grip model (world model): regrasp if P(hold) < {args.grip_q:g}")
    return ([f"phase: {NAMES[s]}", f"legs:  {legs}", f"arm:   {arm}", f"hand:  {hand}", f"waist: {waist}"] + [f"decide: {x}" for x in dec]
            + (["tree:  swaying staked trunk, collidable peduncles"] if PED_N else []))


def _annot_panel(img):
    import cv2
    lines = _annot_lines()
    x0, y0, lh = 24, img.shape[0] - 26 - 30 * len(lines), 30
    w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)[0][0] for ln in lines) + 24
    sub = img[y0 - 30:y0 + lh * len(lines) - 4, x0 - 12:x0 - 12 + w]
    img[y0 - 30:y0 + lh * len(lines) - 4, x0 - 12:x0 - 12 + w] = (sub * 0.35).astype(img.dtype)
    for k, ln in enumerate(lines):
        col = (255, 220, 120) if k == 0 else ((150, 220, 255) if ln.startswith("decide") else (255, 255, 255))
        cv2.putText(img, ln, (x0, y0 + lh * k - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2 if k == 0 else 1, cv2.LINE_AA)


def overlay(frame):
    """--video_overlay: the pocket on the scene view, the head camera inset (bottom right), the caption"""
    import cv2
    img = np.ascontiguousarray(np.array(frame)[..., :3])
    pk_t = pocket_now()[0][OV]
    g_t = apple_goal[OV]
    if g_t is not None:
        uv = _viewport_project(g_t.cpu().numpy())
        if uv is not None:
            _ring(img, uv[0], uv[1], 9, "goal", ORANGE, cross=True, below=True)
    uv = _viewport_project(pk_t.cpu().numpy())
    if uv is not None:
        _ring(img, uv[0], uv[1], 11, "pocket")
    if dep_goal[OV] is not None and int(st[OV]) in (S_DEPOSIT, S_RELEASE):
        uv = _viewport_project(dep_goal[OV].cpu().numpy())
        if uv is not None:
            _ring(img, uv[0], uv[1], 12, "deposit goal", (60, 220, 60), cross=True, below=True)
    if last_fit[OV] is not None and int(st[OV]) in (S_GRASP, S_REGRASP):
        uv = _viewport_project(last_fit[OV]["c"].cpu().numpy())
        if uv is not None:
            _ring(img, uv[0], uv[1], 7, "fit", BLUE)
    cam_s = env.scene["head_camera_image"]
    rgb = cam_s.data.output.get("rgb")
    if rgb is not None:
        cimg = np.ascontiguousarray(rgb[OV, ..., :3].cpu().numpy().astype(np.uint8))
        if g_t is not None:
            uv = _headcam_project(g_t)
            if uv is not None:
                _ring(cimg, uv[0], uv[1], 5, None, ORANGE, cross=True)
        uv = _headcam_project(pk_t)
        if uv is not None:
            _ring(cimg, uv[0], uv[1], 6)
        if os.environ.get("OVERLAY_DEBUG"):
            # the sensor's own pose (ROS optical frame) for the same pocket, and the true apple centre (model)
            pc = quat_apply_inverse(cam_s.data.quat_w_ros[OV:OV + 1], (pk_t - cam_s.data.pos_w[OV]).view(1, 3))[0]
            if float(pc[2]) > 0.02:
                K = cam_s.data.intrinsic_matrices[OV]
                _ring(cimg, float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2]), 6, None, BLUE)
            uv = _headcam_project(apple.data.root_pos_w[OV])
            if uv is not None:
                _ring(cimg, uv[0], uv[1], 3, None, (255, 255, 255))
        sc = args.video_cam_scale
        cimg = cv2.resize(cimg, (int(cimg.shape[1] * sc), int(cimg.shape[0] * sc)), interpolation=cv2.INTER_LINEAR)
        h, w = cimg.shape[:2]
        b, m = 4, 16
        y0, x0 = img.shape[0] - h - b - m, img.shape[1] - w - b - m
        if y0 > 0 and x0 > 0:
            img[y0 - b:y0 + h + b, x0 - b:x0 + w + b] = (255, 204, 0)
            img[y0:y0 + h, x0:x0 + w] = cimg
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(img, "head camera (D435i, 424x240)", (x0, y0 - b - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            col, th + 1, cv2.LINE_AA)
    if PADS:
        _tactile_panel(img)
    if args.video_annot:
        _annot_panel(img)
    r_mm = float(env._apple_radius[OV]) * 1000
    cap = f"apple radius {r_mm:.0f} mm ({'small' if r_mm < 39 else 'big'})   {NAMES[int(st[OV])]}"
    if deposited[OV]:
        cap += "   DEPOSITED"
    elif outcome[OV]:
        cap += f"   {outcome[OV]}"
    elif S_RETURN <= int(st[OV]) <= S_DONE:
        cap += "   PULLED: the apple is in the hand"
    lines = [cap]
    q_ = ep_info[OV].get("aim_q")
    if q_ is not None:
        lines.append(f"P(reach) from the aim map: {q_:.2f}   (waist {ep_info[OV].get('aim_yaw_deg', 0):+.0f} deg)")
    if not math.isnan(reach_err_v):
        lines.append(f"reach end: pocket to goal {reach_err_v * 100:.1f} cm")
    if rg_n[OV]:
        lines.append(f"regrasps: {rg_n[OV]}")
    for k, ln in enumerate(lines):
        for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(img, ln, (24, 48 + 44 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.0 if k == 0 else 0.85, col, th,
                        cv2.LINE_AA)
    return img


torch.manual_seed(args.seed)
obs, _ = env.reset()
if args.trunk_sway and os.environ.get("SWAY_PROBE"):
    # swaying trunk: rest 1 s, then 10 N sideways (+y) on the top link 0.3 m above the kink for 1.5 s, release 1.5 s
    from isaaclab.utils.math import quat_apply as _qa
    _T = T(); S_ = env._sway; art_ = env.scene[TKC.SWAY_NAME]
    ent = [env.scene[at.apple_entity(k)] for k in range(_T.n)]
    p0 = torch.stack([o.data.root_pos_w.clone() for o in ent], 1)
    zax = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
    ax_top = _qa(art_.data.body_link_quat_w[:, S_.i_top], zax)
    u_ = torch.cat([T().trunk_lean, torch.ones(N, 1, device=dev)], -1); u_ = u_ / u_.norm(dim=-1, keepdim=True)
    print("[sway probe] top axis vs lean: dot", [round(float(x), 4) for x in (ax_top * u_).sum(-1)[:4]],
          " link z - kink", [round(float(x), 3) for x in (art_.data.body_link_pos_w[:4, S_.i_top, 2] - S_.kink_w[:4])], flush=True)
    off = torch.tensor([0.0, 0.0, 0.3], device=dev).expand(N, 3)
    pr0 = S_.p_top + _qa(S_.q_top, off)
    nsub = int(round(4.0 / env.physics_dt))
    for k in range(nsub):
        tt = k * env.physics_dt
        if 1.0 <= tt < 2.5:
            pt_, qt_ = art_.data.body_link_pos_w[:, S_.i_top], art_.data.body_link_quat_w[:, S_.i_top]
            arm_ = _qa(qt_, off)
            F_ = torch.tensor([0.0, 10.0, 0.0], device=dev).expand(N, 3)
            art_.instantaneous_wrench_composer.add_forces_and_torques(
                forces=F_.unsqueeze(1).contiguous(), torques=torch.cross(arm_, F_, dim=-1).unsqueeze(1).contiguous(),
                body_ids=torch.tensor([S_.i_top], device=dev), is_global=True)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        if k % int(round(0.25 / env.physics_dt)) == 0 or k == nsub - 1:
            pt_, qt_ = art_.data.body_link_pos_w[:, S_.i_top], art_.data.body_link_quat_w[:, S_.i_top]
            dpr = ((pt_ + _qa(qt_, off)) - pr0) * 100
            pc = torch.stack([o.data.root_pos_w for o in ent], 1)
            disp = ((pc - p0) * 100)
            ts = _T.target_stem
            for i in range(min(N, 2)):
                print(f"[sway probe] t={tt:4.2f} env {i} trunk@kink+0.3 moved (cm) {np.round(dpr[i].cpu().numpy(), 2).tolist()} "
                      f"target apple moved {np.round(disp[i, 0].cpu().numpy(), 2).tolist()} pivot-apple "
                      f"{100 * float((ts.pivot[i] - pc[i, 0]).norm()):.2f} cm tension {float(ts.pull[i]):.2f} broken {bool(ts.broken[i])}",
                      flush=True)
    os._exit(0)
if args.hang and os.environ.get("HANG_PROBE"):
    # hanging fruit at rest: 3 s of physics with the robot idle, then a 2 N sideways push on the target for 0.3 s
    _T = T()
    ent = [env.scene[at.apple_entity(k)] for k in range(_T.n)]
    p0 = torch.stack([o.data.root_pos_w.clone() for o in ent], 1)
    nsub = int(round(3.6 / env.physics_dt))
    for k in range(nsub):
        tt = k * env.physics_dt
        if 3.0 <= tt < 3.3:
            ent[0].instantaneous_wrench_composer.add_forces_and_torques(
                forces=torch.tensor([[[0.0, 2.0, 0.0]]], device=dev).expand(N, 1, 3).contiguous(),
                torques=torch.zeros(N, 1, 3, device=dev), is_global=True)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        if k % int(round(0.5 / env.physics_dt)) == 0 or k == nsub - 1:
            pc = torch.stack([o.data.root_pos_w for o in ent], 1)
            disp = ((pc - p0).norm(dim=-1) * 100).cpu().numpy()
            ts = _T.target_stem
            fa = TKC.link_forces(env)[:, TKC.APPLE_COL].cpu().numpy() if TRUNK else np.zeros(N)
            for i in range(min(N, 3)):
                print(f"[hang probe] t={tt:4.2f} env {i} fruit moved (cm) {np.round(disp[i], 2).tolist()} target: "
                      f"tension {float(ts.pull[i]):.2f} N bend {float(ts.bend_deg[i]):.1f} deg broken "
                      f"{bool(ts.broken[i])} trunk on target {fa[i]:.2f} N", flush=True)
    os._exit(0)
if TRUNK and os.environ.get("TRUNK_PROBE"):
    # check of the trunk colliders + sensors: where they are vs the tree, then the upper capsule swept through
    # each env's palm (kinematic, so it shoves the hand): the sensor must read the palm / finger links
    from isaaclab.utils.math import quat_apply as _qa
    _T = T()
    for i in range(N):
        o = env.scene.env_origins[i]
        for nm in (TKC.LOW_NAME, TKC.TOP_NAME):
            ob = env.scene[nm]
            ax = _qa(ob.data.root_quat_w[i:i + 1], torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0]
            print(f"[trunk probe] env {i} {nm}: centre {np.round((ob.data.root_pos_w[i] - o).cpu().numpy(), 3).tolist()} "
                  f"axis {np.round(ax.cpu().numpy(), 3).tolist()} r {ob.cfg.spawn.radius}", flush=True)
        ap_ = torch.stack([env.scene[at.apple_entity(k)].data.root_pos_w[i] for k in range(_T.n)]).unsqueeze(0)
        dd = TKC.trunk_distance(env, ap_.expand(N, -1, -1))[i] - env._apple_radius[i]
        print(f"[trunk probe] env {i} base {np.round(_T.trunk[i].cpu().numpy(), 3).tolist()} kink {float(_T.trunk_kink[i]):.2f}"
              f" apples' gap to the bark (cm): {np.round(dd.cpu().numpy() * 100, 1).tolist()}", flush=True)
    top = env.scene[TKC.TOP_NAME]
    pose0 = top.data.root_state_w[:, :7].clone()
    palm_w = robot.data.body_pos_w[:, palm_id].clone()
    fmax = torch.zeros(N, len(TKC.FILTERS))
    for k in range(40):                                   # 4 cm sweep across the palm, 2 cm before -> 2 cm past
        pz = pose0.clone()
        pz[:, :3] = palm_w + torch.tensor([0.0, -0.02 + 0.001 * k, 0.0], device=dev) - torch.tensor([0, 0, 0.0], device=dev)
        pz[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
        top.write_root_pose_to_sim(pz)
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        fmax = torch.maximum(fmax, TKC.link_forces(env).cpu())
    for i in range(N):
        hit = {TKC.FILTERS[j].replace("right_", "").replace("_link", ""): round(float(fmax[i, j]), 1)
               for j in range(len(TKC.FILTERS)) if float(fmax[i, j]) > 0.05}
        print(f"[trunk probe] env {i} sweep through the palm, peak N per link: {hit}", flush=True)
    os._exit(0)
if PADS and args.pad_realism:
    from envs.mdp.probe_grasp import reset_tactile_realism
    with torch.random.fork_rng(devices=[torch.device(dev)] if torch.device(dev).type == "cuda" else []):
        torch.manual_seed(args.seed * 7919 + 1)
        reset_tactile_realism(env, torch.arange(N, device=dev))
ff_pad = torch.zeros(N, 3, device=dev)
press_g = torch.zeros(N, 3, dtype=torch.bool, device=dev)
w_cmd = env._fixed_waist_yaw.clone()
for _i in range(N):
    choose_apples(_i)
sim_t = 0.0
step = 0
t_all_done = None
wall0 = time.time()
grip_level = torch.full((N,), args.grip_n, device=dev)

if args.calib_pocket:
    # the ideal finger pose: the apple pinned at the pocket, each finger's base closes (its tip fully open) until
    # the base link touches the apple, then its tip closes until the tip link touches (apple-only contact, any face)
    from envs.mdp.contact_geometry import apple_contact_faces as _acf
    from isaaclab.managers import SceneEntityCfg as _SEC2
    _CAL_CFG = _SEC2("contact_forces")
    _CL = [("thumb", "thumb_1", "thumb_2", "right_hand_thumb_1_link", "right_hand_thumb_2_link"),
           ("index", "index_0", "index_1", "right_hand_index_0_link", "right_hand_index_1_link"),
           ("middle", "middle_0", "middle_1", "right_hand_middle_0_link", "right_hand_middle_1_link")]
    _links = [l for c in _CL for l in c[3:]]
    _jk = {n: hand_names.index(f"right_hand_{n}_joint") for c in _CL for n in c[1:3]}
    h_cal = H_OPEN.expand(N, HD).clone()
    h_cal[:, hand_names.index("right_hand_thumb_0_joint")] = H_CUP[hand_names.index("right_hand_thumb_0_joint")]
    ph_cal = torch.zeros(N, 3, dtype=torch.long, device=dev)          # 0 base closes, 1 tip closes, 2 done
    q_star = torch.full((N, 6), float("nan"), device=dev)
    f_star = torch.zeros(N, 6, device=dev)
    cos_star = torch.zeros(N, 6, device=dev)
    q_cmd = HOME.expand(N, AD).clone()
    quat0 = apple.data.root_quat_w.clone()

    def _pin():
        pk = pocket_now()[0]
        apple.write_root_pose_to_sim(torch.cat([pk, quat0], -1))
        apple.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))

    vcal = 0.3 * dt
    for k in range(int(12.0 / dt)):
        a = torch.zeros(N, AD + HD, device=dev)
        a[:, :AD] = (q_cmd - arm._anchor) / arm._scale
        a[:, AD:] = (h_cal - hand._grasp_offset) / hand._scale
        _pin()
        park_apples()
        step_env(a)
        if k < int(1.0 / dt):
            continue                                                  # settle open
        qh = robot.data.joint_pos[:, hand._joint_ids]
        f, c = _acf(env, _CAL_CFG, _links)
        fn = f.norm(dim=-1)                                           # [N, 6] thumb_b, thumb_t, index_b, ...
        for g, (_, b, tp, _, _) in enumerate(_CL):
            kb, kt = _jk[b], _jk[tp]
            for ph, kk, li in ((0, kb, 2 * g), (1, kt, 2 * g + 1)):
                on = ph_cal[:, g] == ph
                hit = on & ((fn[:, li] > 0.5) | ((h_cal[:, kk] - _goal[kk]) * _dir[kk] >= 0))
                q_star[:, li] = torch.where(hit, qh[:, kk], q_star[:, li])
                f_star[:, li] = torch.where(hit, fn[:, li], f_star[:, li])
                cos_star[:, li] = torch.where(hit, c[:, li], cos_star[:, li])
                h_cal[:, kk] = torch.where(on & ~hit, h_cal[:, kk] + vcal * _dir[kk], h_cal[:, kk])
                ph_cal[:, g] = torch.where(hit, ph_cal[:, g] + 1, ph_cal[:, g])
        if bool((ph_cal == 2).all()):
            break
    rad = env._apple_radius.clone()
    pal = (apple.data.root_pos_w - pocket_now()[0]).norm(dim=-1)
    order = ["thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
    np.savez(args.calib_pocket, radius=rad.cpu().numpy(), q=q_star.cpu().numpy(), f=f_star.cpu().numpy(),
             cos=cos_star.cpu().numpy(), joints=np.array(order), open=H_OPEN.cpu().numpy(), cup=H_CUP.cpu().numpy(),
             goal=_goal.cpu().numpy(), hand_names=np.array(hand_names), pin_err=pal.cpu().numpy())
    for i in range(min(N, 12)):
        print(f"[calib] r {float(rad[i]) * 1000:.1f} mm q {np.round(q_star[i].cpu().numpy(), 3).tolist()} "
              f"f {np.round(f_star[i].cpu().numpy(), 1).tolist()} cos {np.round(cos_star[i].cpu().numpy(), 2).tolist()} "
              f"pin {float(pal[i]) * 1000:.1f} mm", flush=True)
    print(f"[calib] steps {k}, done {int((ph_cal == 2).all(1).sum())}/{N}, saved {args.calib_pocket}", flush=True)
    os._exit(0)

while app.is_running():
    with torch.inference_mode():
        # inputs for this step
        env._target_grip_level = grip_level.clone()
        phase_ok = env._grasp_phase_active.clone()
        env._stem_released[:] = sr_flag                    # True: the whole arm follows the commands
        if RI:
            goals_update()
        d, ang, _, _ = ap.errors(env, POCKET)

        # B, once (waist 0 is not where the robots stand: computed from the shoulder rotated back)
        if B_LOCAL is None and bool(phase_ok.all()):
            tp, tq, sh = frames()
            w = robot.data.joint_pos[0, wj]
            # rotate the shoulder about the waist axis (vertical through the pelvis) back to waist 0
            c, s_ = math.cos(-float(w)), math.sin(-float(w))
            piv = robot.data.body_pos_w[0, robot.data.body_names.index("pelvis")]
            rel = sh[0] - piv
            sh0 = piv + torch.tensor([c * rel[0] - s_ * rel[1], s_ * rel[0] + c * rel[1], rel[2]], device=dev)
            # torso frame at waist 0 = pelvis frame (fixed base, identity rotation): torso x/y/z = world
            B_LOCAL = sh0 + torch.tensor(BASKET["from_shoulder_m"], device=dev) - env.scene.env_origins[0]
            print(f"[harvest sim] basket point (env-local) {np.round(B_LOCAL.cpu().numpy(), 3).tolist()}", flush=True)
            if args.probe:
                for yd in (0.0, -15.0):
                    w_cmd[0] = math.radians(yd)
                    robot.set_joint_position_target(w_cmd.view(N, 1), joint_ids=[wj])
                    for _ in range(60):
                        step_env(torch.zeros(N, AD + HD, device=dev))
                    drop, _, _, short = basket_drop(0)
                    print(f"[probe] waist {yd:+.0f}: drop (env-local) "
                          f"{np.round((drop - env.scene.env_origins[0]).cpu().numpy(), 3).tolist()}, {short * 100:.1f} cm short",
                          flush=True)
                os._exit(0)

        # policy-leg arm targets for every env in a leg
        in_leg = torch.tensor([s in (S_APPROACH, S_RETURN, S_DEPOSIT, S_BACK, S_ROLL, S_CARRY_UP, S_SETTLE) and not (ik_on[k] and s in (S_APPROACH, S_RETURN))
                               for k, s in enumerate(st.tolist())], device=dev)
        if bool(in_leg.any()):
            if args.arm_layout == "v7":
                fill_trunk_obs()
            ro = ga._reach_obs(env, arm._reach_arm_cfg, arm._palm_cfg, arm._apple_cfg, arm.cfg.palm_local_offset,
                               prev_raw, layout=REACH_LAYOUT,
                               waist={"pocket_local": POCKET})
            raw = arm_pol(ro)
            desired = torch.clamp(raw * 0.5 + ARM_DEFAULT, CLIP_LO, CLIP_HI)
            vmax, amax = ARM_VMAX * args.speed, ARM_AMAX * args.speed ** 2
            if args.carry_vscale != 1.0:
                slow = torch.tensor([s in (S_RETURN, S_CARRY_UP, S_SETTLE, S_DEPOSIT) for s in st.tolist()], device=dev)
                vs = torch.where(slow, torch.full_like(slow, args.carry_vscale, dtype=torch.float),
                                 torch.ones_like(slow, dtype=torch.float)).unsqueeze(-1)
                vmax, amax = vmax * vs, amax * vs ** 0.5
            if args.carry_vcap > 0:
                cst = torch.tensor([s in (S_CARRY_UP, S_SETTLE, S_DEPOSIT) for s in st.tolist()], device=dev)
                pv_ = robot.data.body_lin_vel_w[:, palm_id].norm(dim=-1)
                vcap_s.copy_(torch.where(cst & (pv_ > args.carry_vcap), vcap_s * 0.85,
                                         torch.clamp(vcap_s * 1.03, max=1.0)).clamp(min=0.15))
                vcap_s.copy_(torch.where(cst, vcap_s, torch.ones_like(vcap_s)))
                vmax = vmax * vcap_s.unsqueeze(-1)
            v = torch.clamp((desired - q_cmd) / dt, -vmax, vmax)
            err = (desired - q_cmd).abs()
            v_stop = -0.5 * amax * dt + torch.sqrt((0.5 * amax * dt) ** 2 + 2.0 * amax * err)
            v = torch.maximum(torch.minimum(v, v_stop), -v_stop)
            v = torch.clamp(v, lim_v - amax * dt, lim_v + amax * dt)
            m = in_leg.unsqueeze(-1)
            q_cmd = torch.where(m, q_cmd + v * dt, q_cmd)
            lim_v = torch.where(m, v, lim_v)
            prev_raw = torch.where(m, raw, prev_raw)

        if args.leg_brake:
            bm = (st == S_CHECK) & ~in_leg & (lim_v.abs().amax(-1) > 1e-6)
            if bool(bm.any()):
                am_ = ARM_AMAX * args.speed ** 2
                nv = torch.sign(lim_v) * torch.clamp(lim_v.abs() - am_ * dt, min=0.0)
                q_cmd = torch.where(bm.unsqueeze(-1), torch.clamp(q_cmd + nv * dt, CLIP_LO, CLIP_HI), q_cmd)
                lim_v = torch.where(bm.unsqueeze(-1), nv, lim_v)

        # twist: IK on the commanded targets
        tw_ids = (st == S_TWIST).nonzero(as_tuple=True)[0].tolist()
        if tw_ids:
            pp, pq = twist_target(tw_ids)
            q0 = torch.stack([tw[i]["q_start"] if i in tw_ids else q_cmd[i] for i in range(N)])
            q_ik = ik.step(pp, pq, base=q_cmd, max_dq=0.03, null_target=q0, null_gain=0.2)
            for i in tw_ids:
                q_cmd[i] = q_ik[i]

        # actions
        a = torch.zeros(N, AD + HD, device=dev)
        if LEARNED:
            # outside its GRASP state the arm action is 0 about a moving anchor (what the grasp policy saw
            # in training: its own small arm offsets), the commanded target the same
            arm._anchor[:] = torch.where(learn_arm.unsqueeze(-1), arm._anchor, q_cmd)
        a[:, :AD] = (q_cmd - arm._anchor) / arm._scale
        h_raw = (h_cmd - hand._grasp_offset) / hand._scale
        gp = use_policy_hand
        if bool(gp.any()):
            g_in = obs[GRASP_OBS]
            if args.october:                              # columns 31:34 = the fruit in the palm frame: the remembered one
                g_in = g_in.clone()
                for i in gp.nonzero(as_tuple=True)[0].tolist():
                    g_in[i, 31:34] += quat_apply_inverse(robot.data.body_quat_w[i:i + 1, palm_id],
                                                         (aim_point(i) - apple.data.root_pos_w[i]).view(1, 3))[0]
            gout = grasp_pol(g_in)
            graw = gout[:, AD:AD + HD]
            h_raw = torch.where(gp.unsqueeze(-1), graw, h_raw)
            grasp_prev = torch.where(gp.unsqueeze(-1), graw, grasp_prev)
            if LEARNED:
                a[:, :AD] = torch.where(learn_arm.unsqueeze(-1), gout[:, :AD], a[:, :AD])
        a[:, AD:] = h_raw
        hand.speed_scale[:] = torch.where(gp, torch.full_like(w_cmd, args.speed), torch.ones_like(w_cmd)).unsqueeze(-1)
        a = torch.where(phase_ok.unsqueeze(-1), a, torch.zeros_like(a))
        robot.set_joint_position_target(w_cmd.view(N, 1), joint_ids=[wj])
        if getattr(arm, "_waist_id", None) is not None:
            arm.waist_override[:] = w_cmd                  # else the arm term holds the waist where it was
        park_apples()
        if args.grip_kp > 0 and bool((kp_now != kp_goal).any()):
            rate = abs(args.grip_kp - KP_SOFT) / 0.3 * dt
            kp_now = kp_now + torch.clamp(kp_goal - kp_now, -rate, rate)
            hj = hand._joint_ids
            nh = robot.data.joint_pos[:, hj].shape[1]
            robot.write_joint_stiffness_to_sim(kp_now.view(N, 1).expand(N, nh).contiguous(), joint_ids=hj)
            robot.write_joint_damping_to_sim((kp_now * KD_SOFT / KP_SOFT).view(N, 1).expand(N, nh).contiguous(), joint_ids=hj)
        if args.diag:
            st_prev = st.clone()
            palm_prev = robot.data.body_pos_w[:, palm_id].clone()

        if LEGPOL and args.loco_hold > 0:
            station_keep()
        if LOCO is not None and args.hold_heading > 0:
            heading_keep()
        if LOCO is not None and args.ext_hold > 0:
            ext_keep()
        obs, _, term, trunc, _ = step_env(a)
        if LOCO is not None:
            odo_update()
        if args.mj_dump:                                # every command this step (applied targets + walker command)
            MJREC.append((float(sim_t), robot.data.joint_pos_target.detach().cpu().numpy().astype(np.float32),
                          (LOCO.cmd[:, :3] if LOCO is not None else torch.zeros(N, 3, device=dev)).cpu().numpy().astype(np.float32),
                          robot.data.root_pos_w.cpu().numpy().astype(np.float32), robot.data.root_quat_w.cpu().numpy().astype(np.float32),
                          apple.data.root_pos_w.cpu().numpy().astype(np.float32), robot.data.joint_pos.cpu().numpy().astype(np.float32)))
        if LOCO is not None:
            _rz = robot.data.root_pos_w[:, 2]
            _tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
            _drift = (robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).norm(dim=-1)
            _q = robot.data.root_quat_w                     # pelvis yaw (wxyz), deg: HAU pelvis turns when the waist is held off 0
            _yaw = torch.rad2deg(torch.atan2(2 * (_q[:, 0] * _q[:, 3] + _q[:, 1] * _q[:, 2]), 1 - 2 * (_q[:, 2] ** 2 + _q[:, 3] ** 2)))
            for i in range(N):
                E_ = ep_info[i]
                E_["loco_yaw_max_deg"] = round(max(E_.get("loco_yaw_max_deg", 0.0), abs(float(_yaw[i]))), 1)
                E_["loco_tilt_max_deg"] = round(max(E_.get("loco_tilt_max_deg", 0.0), float(_tilt[i])), 1)
                E_["loco_drift_max_cm"] = round(max(E_.get("loco_drift_max_cm", 0.0), float(_drift[i]) * 100), 1)
                E_["loco_z_min"] = round(min(E_.get("loco_z_min", 9.0), float(_rz[i])), 3)
                if float(_rz[i]) < 0.55 and not E_.get("fell"):
                    E_["fell"] = 1
                    fail(i, f"the robot FELL (pelvis {float(_rz[i]):.2f} m, tilt {float(_tilt[i]):.0f} deg, state "
                            f"{NAMES[int(st[i])]})")
                    go(i, S_DONE)
        # ── per-tree statistics for the documentation ──
        _qd = robot.data.joint_vel[:, arm_ids]
        _qdd = (_qd - ST_["qd_prev"]) / dt
        _jk = (_qdd - ST_["qdd_prev"]) / dt
        _ok = torch.tensor([int(st[k]) not in (S_START, S_DONE) and not (int(st[k]) == S_ESCAPE and float(t_st[k]) < 3 * dt)
                            for k in range(N)], device=dev) & (ST_["n"] >= 2)
        ST_["qd_max"] = torch.where(_ok, torch.maximum(ST_["qd_max"], _qd.abs().amax(-1)), ST_["qd_max"])
        ST_["qdd_max"] = torch.where(_ok, torch.maximum(ST_["qdd_max"], _qdd.abs().amax(-1)), ST_["qdd_max"])
        ST_["jk_max"] = torch.where(_ok, torch.maximum(ST_["jk_max"], _jk.abs().amax(-1)), ST_["jk_max"])
        ST_["jk_ss"] += torch.where(_ok, (_jk ** 2).mean(-1), torch.zeros_like(ST_["jk_ss"]))
        ST_["jk_n"] += _ok.float()
        ST_["qd_prev"], ST_["qdd_prev"] = _qd.clone(), _qdd.clone()
        ST_["n"] += 1
        try:
            _af = _max_link_apple_force(env, _AF_CFG)
            ST_["f_apple"] = torch.where(_ok, torch.maximum(ST_["f_apple"], _af), ST_["f_apple"])
        except Exception:
            pass
        # force of each finger ON THE APPLE (sum of its links): 0.2 s running mean, its largest value per phase and
        # the phase mean of the hardest finger (Li et al. 2016: bruises at ~11 N per finger, held grips)
        _fa = apple_force_per_link(env, _AF_CFG, [l for g in FF_LINKS for l in g])
        _fa = torch.stack([v.sum(-1) for v in _fa.split([len(g) for g in FF_LINKS], dim=-1)], dim=-1)      # [N, 3]
        FF_BUF = torch.cat([FF_BUF[1:], _fa.unsqueeze(0)])
        _fs = FF_BUF.mean(0).amax(-1)
        for k in range(N):
            sk = int(st[k])
            ph_ = ("grasp" if sk in (S_GRASP, S_REGRASP) else "detach" if sk in (S_TWIST, S_RTWIST, S_JTWIST, S_ROLL, S_DETACH)
                   else "carry" if holding[k] and S_RETURN <= sk <= S_RELEASE and not deposited[k] else None)
            if ph_:
                r_ = FF_ST[k].setdefault(ph_, [0.0, 0.0, 0])
                r_[0] = max(r_[0], float(_fs[k])); r_[1] += float(_fa[k].max()); r_[2] += 1
        _ff = finger_forces().sum(-1)
        if TRUNK:
            _tf = TKC.link_forces(env).cpu()                     # [N, links + apple]
            for k in range(N):
                if not bool(_ok[k]):
                    continue
                sk, D_ = int(st[k]), TK_[k]
                fl = _tf[k, :TKC.APPLE_COL]
                fs = float(fl.sum())
                grp = ("f_reach" if sk in (S_TO_READY, S_APPROACH, S_ESCAPE, S_WALK) else
                       "f_grasp" if sk in (S_PREGRASP, S_GRASP, S_REGRASP) else
                       "f_detach" if sk in (S_TWIST, S_RTWIST, S_JTWIST, S_ROLL, S_DETACH) else "f_transport")
                D_[grp] = max(D_[grp], fs)
                D_["f_max"] = max(D_["f_max"], fs)
                D_["apple_f"] = max(D_["apple_f"], float(_tf[k, TKC.APPLE_COL]))
                touching = [TKC.LINKS[j] for j in range(len(TKC.LINKS)) if float(fl[j]) > TRUNK_TOUCH_N]
                if touching:
                    D_["contact_s"] += dt
                    D_["links"].update(touching)
                    if not D_["first"]:
                        D_["first"] = f"{NAMES[sk]}:{touching[0].replace('right_', '').replace('_link', '')}"
                        note(k, f"TRUNK touched in {NAMES[sk]} by {', '.join(touching)} ({fs:.1f} N)")
                # the hand closing ON the trunk: thumb and index/middle both pressing it while grasping
                if sk in (S_PREGRASP, S_GRASP, S_REGRASP) and \
                        max(float(fl[j]) for j in TKC.THUMB) > TRUNK_TOUCH_N and \
                        max(float(fl[j]) for j in TKC.FINGERS) > TRUNK_TOUCH_N:
                    D_["grip_s"] += dt
                    if not D_["grip"]:
                        D_["grip"] = 1
                        note(k, f"GRASPING THE TRUNK (thumb + fingers on it, {fs:.1f} N)")
        _pk_cl = pocket_now()[0]
        GY_HIST = torch.cat([GY_HIST[:, 1:], robot.data.root_ang_vel_b.norm(dim=-1, keepdim=True)], dim=1)
        for k in range(N):
            sk = int(st[k])
            if sk == S_PREGRASP and G_PRE[k] is None and not ep_info[k].get("cl_done"):
                G_PRE[k] = robot.data.projected_gravity_b[k].clone()
            # close-phase stability (first PREGRASP + GRASP of the tree): base / pocket motion in the world, torso tilt
            E_ = ep_info[k]
            if sk in (S_PREGRASP, S_GRASP) and not E_.get("cl_done"):
                if CL0[k] is None:
                    CL0[k] = (robot.data.root_pos_w[k, :2].clone(), _pk_cl[k].clone(), robot.data.projected_gravity_b[k].clone())
                    E_.update(cl_base_cm=0.0, cl_pocket_cm=0.0, cl_tilt_deg=0.0, cl_gyro=0.0)
                b0, p0_, g0 = CL0[k]
                E_["cl_base_cm"] = round(max(E_["cl_base_cm"], float((robot.data.root_pos_w[k, :2] - b0).norm()) * 100), 2)
                E_["cl_pocket_cm"] = round(max(E_["cl_pocket_cm"], float((_pk_cl[k] - p0_).norm()) * 100), 2)
                _c = float((robot.data.projected_gravity_b[k] * g0).sum().clamp(-1.0, 1.0))
                E_["cl_tilt_deg"] = round(max(E_["cl_tilt_deg"], math.degrees(math.acos(_c))), 2)
                E_["cl_gyro"] = round(max(E_["cl_gyro"], float(robot.data.root_ang_vel_b[k].norm())), 3)
            elif CL0[k] is not None:
                CL0[k] = None
                E_["cl_done"] = 1
            ph_time[k][sk] = ph_time[k].get(sk, 0.0) + dt
            if holding[k] and S_RETURN <= sk <= S_RELEASE and not deposited[k]:
                ST_["grip_min"][k] = min(ST_["grip_min"][k], float(_ff[k]))
        if TRACE is not None:
            for k in TRACE_ENVS:
                TRACE[k].append(np.concatenate([[sim_t, int(st[k])], robot.data.joint_pos[k, arm_ids].cpu().numpy(),
                                                q_cmd[k].cpu().numpy(), _qd[k].cpu().numpy(),
                                                (pad_forces()[k].cpu().numpy() if PADS else np.zeros(9)),
                                                finger_forces()[k].cpu().numpy(),
                                                (robot.data.root_pos_w[k] - env.scene.env_origins[k]).cpu().numpy(),
                                                robot.data.projected_gravity_b[k].cpu().numpy(),
                                                (apple.data.root_pos_w[k] - env.scene.env_origins[k]).cpu().numpy(),
                                                [float(w_cmd[k]) if torch.is_tensor(w_cmd) else 0.0]]).astype(np.float32))
        if ARM_TRACE is not None:
            _i, _t0, _t1 = ARM_TRACE
            if _t0 <= sim_t <= _t1:
                _bp, _bq = robot.data.body_pos_w[_i], robot.data.body_quat_w[_i]
                _a, _b = _bp[_TR_HIP], _bp[_TR_KNEE]
                _dmin, _who = 9.0, ""
                for _ln, (_bid, _pts) in _TR_HAND.items():
                    _w = _bp[_bid] + math_utils.quat_apply(_bq[_bid].expand(len(_pts), 4), _pts)
                    _u = ((_w - _a) @ (_b - _a) / float((_b - _a).dot(_b - _a))).clamp(0, 1)
                    _d = (_w - (_a + _u.unsqueeze(-1) * (_b - _a))).norm(dim=-1).min()
                    if float(_d) < _dmin:
                        _dmin, _who = float(_d), _ln
                print(f"[armtrace] t {sim_t:.2f} st {NAMES[int(st[_i])]} q {np.round(robot.data.joint_pos[_i, arm_ids].cpu().numpy(), 3).tolist()} "
                      f"cmd {np.round(q_cmd[_i].cpu().numpy(), 3).tolist()} qd_max {float(robot.data.joint_vel[_i, arm_ids].abs().max()):.2f} "
                      f"thigh_axis_dist {_dmin * 100:.1f} cm ({_who})", flush=True)
        if LEARNED and bool(learn_arm.any()):
            q_cmd = torch.where(learn_arm.unsqueeze(-1), arm._prev_target, q_cmd)
        step += 1
        sim_t += dt
        t_st += dt
        t_leg += dt
        if video is not None and step % video_every == 0:
            if args.cam_move:
                cam_director(video_every * dt)
            if args.hang:
                at.update_peduncle_visuals(env, [OV])
            frame = env.render()
            if frame is not None:
                video.append_data(overlay(frame) if OVERLAY else frame)

        if args.diag:
            qd = robot.data.joint_vel[:, arm_ids].abs().amax(-1)
            lag = (robot.data.joint_pos[:, arm_ids] - q_cmd).abs().amax(-1)
            werr = (robot.data.joint_pos[:, wj] - w_cmd).abs()
            dp = (robot.data.body_pos_w[:, palm_id] - palm_prev).norm(dim=-1)
            for i in range(N):
                k = int(st_prev[i])
                D = DIAG.setdefault(NAMES[k], dict(qd=0.0, lag=0.0, werr=0.0, segs=[]))
                D["qd"] = max(D["qd"], float(qd[i])); D["lag"] = max(D["lag"], float(lag[i]))
                D["werr"] = max(D["werr"], float(werr[i]))
                if SEG[i] is None or SEG[i][0] != k:
                    if SEG[i] is not None:
                        DIAG[NAMES[SEG[i][0]]]["segs"].append((SEG[i][1], float((palm_prev[i] - SEG[i][2]).norm())))
                    SEG[i] = [k, 0.0, palm_prev[i].clone()]
                SEG[i][1] += float(dp[i])

        # resets (a new tree): wait for the hand-off, then start
        reset = (term | trunc)
        if LOCO is not None and bool(reset.any()):
            LOCO.reset(reset.nonzero(as_tuple=True)[0])
            LOCO.cmd[reset, :3] = 0.0
        for i in reset.nonzero(as_tuple=True)[0].tolist():
            st[i] = S_START
            escaped[i] = False
            t_st[i] = 0.0
            q_cmd[i] = robot.data.joint_pos[i, arm_ids]
            h_cmd[i] = H_REACH
            use_policy_hand[i] = False
            learn_arm[i] = False
            sr_flag[i] = True
            holding[i] = False
            pk_on[i] = False
            kp_goal[i] = KP_SOFT
            w_cmd[i] = env._fixed_waist_yaw[i]
            choose_apples(i)

        if args.diag and step % 5 == 0:
            for i in range(N):
                if int(st[i]) in (S_DETACH, S_RETURN, S_CHECK, S_CARRY_UP, S_SETTLE, S_DEPOSIT, S_TILT):
                    lg = legs[i][leg[i]][0] if int(st[i]) == S_RETURN and legs[i] else "-"
                    print(f"    trace env {i} {sim_t:5.2f} {NAMES[int(st[i])]:7s} {lg:12s} "
                          f"lag {float((robot.data.joint_pos[i, arm_ids] - q_cmd[i]).abs().max()):.2f} "
                          f"qd {float(robot.data.joint_vel[i, arm_ids].abs().max()):.2f} "
                          f"cmdv {float(lim_v[i].abs().max()):.2f} "
                          f"palm v {float(robot.data.body_lin_vel_w[i, palm_id].norm()):.2f} "
                          f"fruit {float(fruit_to_pocket()[i]) * 100:.1f}cm f {np.round(finger_forces()[i].cpu().numpy(), 0).tolist()} "
                          f"stem {'B' if bool(T().target_stem.broken[i]) else 'on'} "
                          f"q {np.round(robot.data.joint_pos[i, arm_ids].cpu().numpy(), 2).tolist()} "
                          f"cmd {np.round(q_cmd[i].cpu().numpy(), 2).tolist()}", flush=True)
        if RI:
            goals_update()
            held_update()
            _pt = quat_apply_inverse(frames()[1], robot.data.body_pos_w[:, palm_id] - frames()[0])
            P.palm_speed = torch.zeros(N, device=dev) if PALM_T is None else (_pt - PALM_T).norm(dim=-1) / dt
            PALM_T = _pt
        ap.track_goal(env, POCKET, **TRACK)
        d, ang, _, _ = ap.errors(env, POCKET)
        pk, nrm, fin = pocket_now()
        ff = finger_forces()
        if WRAP and bool(holding.any()):
            pads = pad_forces()
            ff_pad = pad_groups(pads)
            qh = robot.data.joint_pos[:, hand._joint_ids]
            stp = args.close_speed * dt
            h_new = h_cmd.clone()

            def _touch(j):
                return pads[:, _TX[j]] >= args.wrap_touch_n

            def _stall(j):
                k = _WJ[j]
                return (h_cmd[:, k] - qh[:, k]) * _dir[k] > args.wrap_stall

            def _end(j):
                k = _WJ[j]
                return (h_cmd[:, k] - _goal[k]) * _dir[k] >= 0

            if SYNC:
                # every flexion joint on one common path cup -> pocket pose (smoothstep), touching or not: the three
                # fingers arrive together, a finger that meets the fruit early pushes it toward the pocket (its push
                # capped by the encoder lag below); then each joint not on its pad yet closes on until it touches
                sync_t = torch.where(holding, sync_t + dt, sync_t)
                s_ = (sync_t / args.sync_s).clamp(max=1.0)
                s_ = (s_ * s_ * (3.0 - 2.0 * s_)).unsqueeze(-1)
                in_traj = holding & (sync_t < args.sync_s)
                seek = holding & ~in_traj
                for n, k in _WJ.items():
                    h_new[:, k] = torch.where(in_traj, sync_q0[:, k] + (sync_q1[:, k] - sync_q0[:, k]) * s_[:, 0], h_new[:, k])
                    newly = seek & ~sync_jd[:, k] & (_touch(n) | _stall(n) | _end(n))
                    sync_qt[:, k] = torch.where(newly, qh[:, k], sync_qt[:, k])
                    sync_jd[:, k] |= newly
                    h_new[:, k] = torch.where(seek & ~sync_jd[:, k], h_cmd[:, k] + stp * _dir[k], h_new[:, k])
                for g, (name, b, tp) in enumerate(_WF):
                    both = sync_jd[:, _WJ[b]] & sync_jd[:, _WJ[tp]]
                    wrap_ph[:, g] = torch.where(holding & both, torch.full_like(wrap_ph[:, g], 2), wrap_ph[:, g])
                # every finger on: each joint ramps to its touch angle + the preload, and stays (a fixed squeeze)
                pre = holding & (wrap_ph == 2).all(dim=1)
                for k in _WJ.values():
                    tgt = sync_qt[:, k] + (args.sync_preload + (tip_x if k == _WJ["thumb_2"] else 0.0)) * _dir[k] \
                        + curl_off[:, k] * _dir[k]
                    if k == _WJ["thumb_2"] and args.thumb_tip_min is not None:
                        tgt = torch.where((tgt - args.thumb_tip_min) * _dir[k] < 0, torch.full_like(tgt, args.thumb_tip_min), tgt)
                    h_new[:, k] = torch.where(pre, h_cmd[:, k] + (tgt - h_cmd[:, k]).clamp(-stp, stp), h_new[:, k])
                if args.hold_follow > 0 and bool(pre.any()):
                    lead = (h_cmd - qh) * _dir
                    for _b, _t in (("index_0", "index_1"), ("middle_0", "middle_1")):
                        kb, kt = _WJ[_b], _WJ[_t]
                        still = ((h_cmd[:, kb] - h_new[:, kb]).abs() < 0.012) & ((h_cmd[:, kt] - h_new[:, kt]).abs() < 0.012)
                        idle = pre & still & (lead[:, kb].clamp(min=0) + lead[:, kt].clamp(min=0) < args.hold_follow * args.sync_preload)
                        for k in (kb, kt):
                            adv = idle & ((h_cmd[:, k] - _goal[k]) * _dir[k] < 0)
                            curl_off[:, k] = torch.where(adv, curl_off[:, k] + args.hold_follow_speed * dt, curl_off[:, k])
                if args.curl and bool(curl_on.any()):
                    # CURL-IN: the proximal joints curl on (rate limited) until they stall; the other joints keep
                    # at least their preload lag on the measured angle, so the tips follow the apple inward
                    lead = (h_cmd - qh) * _dir
                    for n, k in _WJ.items():
                        if n in args.curl_joints:
                            stall = curl_on & (lead[:, k] > curl_lead0[:, k] + 0.8 * args.curl_stall)
                            curl_stop[:, k] |= stall | (curl_off[:, k] >= args.curl_max)
                            adv = curl_on & ~curl_stop[:, k]
                            curl_off[:, k] = torch.where(adv, (curl_off[:, k] + args.curl_speed * dt).clamp(max=args.curl_max),
                                                         curl_off[:, k])
                        else:
                            base_c = sync_qt[:, k] * _dir[k] + args.sync_preload + (tip_x if k == _WJ["thumb_2"] else 0.0)
                            need = qh[:, k] * _dir[k] + args.sync_preload - base_c
                            curl_off[:, k] = torch.where(curl_on, torch.maximum(curl_off[:, k], need), curl_off[:, k])
                            ran = (qh[:, k] - curl_q0[:, k]) * _dir[k] > args.curl_tip_max
                            curl_lost |= curl_on & ran
            for g, (name, b, tp) in enumerate(_WF if not SYNC else []):
                kb, kt = _WJ[b], _WJ[tp]
                ph = wrap_ph[:, g]
                p0, p1 = holding & (ph == 0), holding & (ph == 1)
                if name == "thumb":                      # both thumb joints close until a thumb pad touches
                    for k in (kb, kt):
                        h_new[:, k] = torch.where(p0, h_cmd[:, k] + stp * _dir[k], h_new[:, k])
                    d0 = p0 & (_touch(b) | _touch(tp) | _stall(b) | _stall(tp) | _end(b))
                    wrap_ph[:, g] = torch.where(d0, torch.full_like(ph, 2), wrap_ph[:, g])
                    continue
                # phase 0: the base closes, the tip opens toward wrap_tip_open (2x faster, no overshoot); a tip
                # already on the fruit stops opening, its base keeps closing
                h_new[:, kb] = torch.where(p0, h_cmd[:, kb] + stp * _dir[kb], h_new[:, kb])
                tip_t = H_OPEN[kt] + args.wrap_tip_open * _dir[kt]
                d_t = tip_t - h_cmd[:, kt]
                h_new[:, kt] = torch.where(p0 & ~_touch(tp), h_cmd[:, kt] + d_t.clamp(-2 * stp, 2 * stp), h_new[:, kt])
                d0 = p0 & (_touch(b) | _stall(b) | _end(b))
                # phase 1: the tip closes until its distal pad touches
                h_new[:, kt] = torch.where(p1, h_cmd[:, kt] + stp * _dir[kt], h_new[:, kt])
                d1 = p1 & (_touch(tp) | _stall(tp) | _end(tp))
                wrap_ph[:, g] = torch.where(d0, torch.ones_like(ph), torch.where(d1, torch.full_like(ph, 2), wrap_ph[:, g]))
            if os.environ.get("WRAP_DEBUG") and bool(holding[0]) and step % 6 == 0:
                from envs.mdp.contact_geometry import apple_contact_faces as _acf
                _lk = ["right_hand_thumb_1_link", "right_hand_thumb_2_link", "right_hand_middle_0_link",
                       "right_hand_middle_1_link", "right_hand_index_0_link", "right_hand_index_1_link"]
                _f, _c = _acf(env, _PAD_CFG, _lk)
                _pq = robot.data.body_quat_w[0:1, palm_id]
                _rel = quat_apply_inverse(_pq, (apple.data.root_pos_w[0] - robot.data.body_pos_w[0, palm_id]).view(1, 3))[0] - c_local[0]
                print(f"[wrapdbg] t {sim_t:5.2f} apple-pocket palm {np.round(_rel.cpu().numpy() * 100, 1).tolist()} cm "
                      f"tgt {np.round(h_new[0].cpu().numpy(), 2).tolist()}")
                print(f"[wrapdbg] t {sim_t:5.2f} ph {wrap_ph[0].tolist()} raw {np.round(_f[0].norm(dim=-1).cpu().numpy(), 1).tolist()} "
                      f"cos {np.round(_c[0].cpu().numpy(), 2).tolist()} pads {np.round(pads[0, :6].cpu().numpy(), 1).tolist()} "
                      f"q {np.round(qh[0].cpu().numpy(), 2).tolist()}", flush=True)
            # phase 2: each finger keeps its pad force (the picker's settle_and_hold, on the pads)
            lo_f, hi_f = 0.8 * args.hold_n, 1.3 * args.hold_n
            rate = torch.where(ff_pad < lo_f, args.close_speed * dt,
                               torch.where(ff_pad > hi_f, -0.3 * args.close_speed * dt, 0.0))
            rate = rate * (wrap_ph == 2).all(dim=1, keepdim=True).float()   # squeeze only once every finger touches
            if SYNC:
                rate = rate * 0.0                                   # (sync) the fixed preload above instead
            h_new = h_new + (rate @ _gmask) * _dir
            lo_q = torch.minimum(H_OPEN, _goal + _dir * args.squeeze)
            hi_q = torch.maximum(H_OPEN, _goal + _dir * args.squeeze)
            h_new = torch.maximum(torch.minimum(h_new, hi_q), lo_q)
            # compliance cap from the encoders: at most wrap_max_lag past the measured angle, closing side only
            _lag_cap = torch.full_like(h_new, args.wrap_max_lag)
            if SYNC:                                            # the thumb tip may lag as far as its deeper target
                _kt = _WJ["thumb_2"]
                _need = tip_x.clone()
                if args.thumb_tip_min is not None:
                    _need = torch.maximum(_need, torch.where(sync_jd[:, _kt], ((args.thumb_tip_min - sync_qt[:, _kt]) * _dir[_kt]
                                                                               - args.sync_preload).clamp(min=0.0), 0.0))
                _lag_cap[:, _kt] += _need
                if args.curl:                                   # (curl) room for the stall signal over the start lag
                    for _n in args.curl_joints:
                        _lag_cap[:, _WJ[_n]] += args.curl_stall * (curl_off[:, _WJ[_n]] > 0).float()
            lead = (h_new - qh) * _dir
            h_new = torch.where((lead > _lag_cap) & (_gmask.sum(0) > 0), qh + _dir * _lag_cap, h_new)
            h_cmd = torch.where(holding.unsqueeze(-1), h_new, h_cmd)
            # a finger pressing at the cap (a joint >= 90% of the max lag behind) has its squeeze
            press_g = ((((h_cmd - qh) * _dir >= 0.9 * _lag_cap) & (_gmask.sum(0) > 0)).float() @ _gmask.T) > 0
        elif bool(holding.any()):
            if PADS:
                ff = ff_pad = pad_groups(pad_forces())             # the group close on the realistic pads
            lo_f, hi_f = 0.8 * args.hold_n, 1.3 * args.hold_n
            rate = torch.where(ff < lo_f, args.close_speed * dt,
                               torch.where(ff > hi_f, -0.3 * args.close_speed * dt, 0.0))      # [N, 3] per group
            lo_q = torch.minimum(H_OPEN, _goal + _dir * args.squeeze)
            hi_q = torch.maximum(H_OPEN, _goal + _dir * args.squeeze)
            h_new = torch.maximum(torch.minimum(h_cmd + (rate @ _gmask) * _dir, hi_q), lo_q)
            h_cmd = torch.where(holding.unsqueeze(-1), h_new, h_cmd)

        if PICKER and bool(pk_on.any()):                       # the picker's close: position ramp at close_speed
            h_cmd = torch.where(pk_on.unsqueeze(-1), h_cmd + (H_PK_CLOSE - h_cmd).clamp(-PK_SPEED * dt, PK_SPEED * dt), h_cmd)
        _ap = st == S_APPROACH
        _dp = (apple.data.root_pos_w - appr_a0).norm(dim=-1)
        ready_push = torch.where(st == S_TO_READY, torch.maximum(ready_push, (apple.data.root_pos_w - ready_a0).norm(dim=-1)),
                                 ready_push)
        appr_push = torch.where(_ap, torch.maximum(appr_push, _dp), appr_push)
        _l0 = _ap & torch.tensor([leg[k] == 0 and legs[k] is not None and len(legs[k]) > 1 for k in range(N)], device=dev)
        appr_push0 = torch.where(_l0, torch.maximum(appr_push0, _dp), appr_push0)
        for k in (_ap & (_dp > 0.01) & ~appr_hit).nonzero(as_tuple=True)[0].tolist():
            appr_hit[k] = True                                  # the first push > 1 cm: where the hand was
            _tq = robot.data.body_quat_w[k:k + 1, torso_id]
            _pk = pocket_now()[0][k]
            note(k, f"  first push > 1 cm: leg {leg[k]} t {float(t_leg[k]):.2f}s, pocket from the apple (torso, cm) "
                    f"{np.round((quat_apply_inverse(_tq, (_pk - apple.data.root_pos_w[k]).view(1, 3))[0] * 100).cpu().numpy(), 1).tolist()}, "
                    f"pocket to its goal {float((_pk - P.target[k]).norm()) * 100:.1f} cm")
        carrying = (st == S_TO_HOME) | (st == S_WAIST_DEP) | (st == S_TO_DEP) | (st == S_DEPOSIT) | (st == S_CARRY_UP) | (st == S_SETTLE)
        _cv = robot.data.body_lin_vel_w[:, palm_id].norm(dim=-1)
        for i in (carrying | (st == S_RETURN)).nonzero(as_tuple=True)[0].tolist():
            CV_[i].append(float(_cv[i]))
            ep_info[i]["carry_v_max"] = round(max(CV_[i]), 3)
            ep_info[i]["carry_v_p90"] = round(float(np.percentile(CV_[i], 90)), 3)
            CVS_[i].setdefault(NAMES[int(st[i])], []).append(float(_cv[i]))
        for i in (carrying & (not args.october) & ((lost_t >= 0.25) if RI else (fruit_to_pocket() > LEAVE))).nonzero(as_tuple=True)[0].tolist():
            fail(i, f"dropped on the way to the basket ({NAMES[int(st[i])]})")
            start_chain(i, [HOME])
            go(i, S_DEP_HOME)
        if args.stem_law == "li2016":
            _brk = T().target_stem.broken & T().target_stem.active
            for i in _brk.nonzero(as_tuple=True)[0].tolist():
                if int(st[i]) in (S_TO_READY, S_APPROACH, S_PREGRASP, S_WALK) and not ep_info[i].get("knocked"):
                    _ts = T().target_stem                    # off the tree before the close started: a miss, no retry
                    ep_info[i]["knocked"] = 1
                    note(i, f"KNOCKED OFF in {NAMES[int(st[i])]}: stem angle {float(_ts.theta_break[i]):.0f} deg, tension "
                            f"{float(_ts.pull_break[i]):.1f} N (s {float(_ts.s_ratio[i]):.2f}, bend limit {float(_ts.theta_d[i]):.0f} deg)")
                    fail(i, "knocked off the tree in the approach")
                    if LOCO is not None:
                        LOCO.cmd[i, :3] = 0.0
                    go(i, S_DONE)
        for i in range(N):
            s = int(st[i])
            t = float(t_st[i])
            if s == S_START:
                if args.orchard_backdrop and t < 1.5 * dt:
                    place_orchard(i)
                if bool(env._grasp_phase_active[i]) and t >= 0.5:
                    q_cmd[i] = arm._prev_target[i].clone() if hasattr(arm, "_prev_target") else robot.data.joint_pos[i, arm_ids]
                    if args.arm_start == "limp" and not escaped[i]:
                        start_escape(i)
                    else:
                        begin_apple(i, new_tree=True)
            elif s == S_ESCAPE:
                E_ = esc_stat[i]
                E_["lag"] = max(E_["lag"], float((robot.data.joint_pos[i, arm_ids] - q_cmd[i]).abs().max()))
                E_["qd"] = max(E_["qd"], float(robot.data.joint_vel[i, arm_ids].abs().max()))
                if chain_step(i):
                    escaped[i] = True
                    note(i, f"  escape done ({t:.1f} s): max tracking lag {E_['lag']:.3f} rad, max joint speed {E_['qd']:.2f} rad/s")
                    begin_apple(i, new_tree=True)
                    ep_info[i].update(esc_name=E_["name"], esc_lag=round(E_["lag"], 3), esc_qd=round(E_["qd"], 2), esc_s=round(t, 1))
            elif s in (S_TO_READY, S_TO_HOME, S_TO_DEP, S_DEP_HOME, S_FAILHOME):
                w_ok = True
                if s == S_TO_DEP and w_move[i] is not None and len(w_move[i]) == 4:
                    w0, w1, Tw, tw0 = w_move[i]
                    tw0 += dt
                    w_move[i] = (w0, w1, Tw, tw0)
                    w_cmd[i] = w0 + (w1 - w0) * float(hv.smoothstep(torch.tensor(min(tw0 / Tw, 1.0))))
                    w_ok = tw0 >= Tw + 0.3
                if s == S_TO_READY and aim_w[i] is not None:
                    w0, w1, Tw, tw0 = aim_w[i]
                    tw0 += dt
                    aim_w[i] = (w0, w1, Tw, tw0)
                    w_cmd[i] = w0 + (w1 - w0) * float(hv.smoothstep(torch.tensor(min(tw0 / Tw, 1.0))))
                    w_ok = tw0 >= Tw + 0.3
                    if w_ok:
                        aim_w[i] = None
                if (seg[i] < len(chain[i]) and chain_step(i)) or (seg[i] >= len(chain[i]) and w_ok):
                    if not w_ok:
                        continue
                    if s == S_TO_READY and IK and args.ik_balance and ik_re[i] != tries[i]:
                        ik_re[i] = tries[i]
                        why_ = ik_refine(i)
                        if why_:
                            fail(i, f"IK {why_}")
                            start_chain(i, [VIA, HOME])
                            go(i, S_FAILHOME)
                            continue
                    if s == S_TO_READY and IK:
                        ik_start_approach(i)
                        note(i, "APPROACH: the picker's IK joint path, READY -> standoff -> apple")
                        _vt0[i] = _vt_counts(i)
                        appr_a0[i] = apple.data.root_pos_w[i].clone()
                        appr_push[i] = 0.0
                        appr_push0[i] = 0.0
                        appr_hit[i] = False
                        go(i, S_APPROACH)
                    elif s == S_TO_READY:
                        plan, back = make_plan(i)
                        legs_back = back
                        start_legs(i, plan)
                        tw[i] = dict(back=legs_back)
                        note(i, "APPROACH: arm-pose policy, staging -> apple")
                        _vt0[i] = _vt_counts(i)                       # camera tracking counters at the approach start
                        appr_a0[i] = apple.data.root_pos_w[i].clone()
                        appr_push[i] = 0.0
                        appr_push0[i] = 0.0
                        appr_hit[i] = False
                        go(i, S_APPROACH)
                    elif s == S_TO_HOME:
                        tgt = dep_waist(i)[0]
                        start_waist(i, tgt)
                        note(i, f"DEPOSIT: the waist to {math.degrees(tgt):+.0f} deg")
                        go(i, S_WAIST_DEP)
                    elif s == S_TO_DEP and held_now(i) and dep_walk_ok(i) and dep_waist(i)[1] > args.dep_walk:
                        dep_walk_back(i, f"before the drop the basket is {dep_waist(i)[1] * 100:.0f} cm out of reach")
                    elif s == S_TO_DEP:
                        drop, n_, f_, short = basket_drop(i)
                        dep_goal[i] = drop.clone()
                        start_legs(i, [("basket", drop, n_, f_, True, False, False)])
                        dep_back = (pk[i].clone(), nrm[i].clone(), fin[i].clone())
                        tw[i] = dict(dep_back=dep_back)
                        note(i, f"DEPOSIT: arm-pose policy over the basket, palm down ({short * 100:.1f} cm short)")
                        go(i, S_DEPOSIT)
                    elif s == S_DEP_HOME:
                        start_waist(i, float(w_ep[i]))
                        go(i, S_WAIST_BACK)
                    elif s == S_FAILHOME:
                        finish_fail(i)
            elif s == S_APPROACH:
                path[i].append((q_cmd[i].clone(), pk[i].clone()))
                if ik_on[i]:
                    ev = None
                    if seg[i] < len(chain[i]):
                        if chain_step(i):
                            ik_done_t[i] = float(sim_t)
                    else:
                        # arrival like the robot's arm daemon (gravity-compensated joint tracking): the sim's PD sags
                        # 0.03-0.09 rad under gravity, so an outer loop moves the target until the joints are on the plan
                        q_goal_ = chain[i][-1][1]
                        e_ = q_goal_ - robot.data.joint_pos[i, arm_ids]
                        q_cmd[i] = q_goal_ + torch.clamp(q_cmd[i] - q_goal_ + args.ik_gc_gain * e_, -0.2, 0.2)
                        lag_ = float(e_.abs().max())
                        if lag_ < 0.02 or float(sim_t) - ik_done_t[i] >= args.ik_settle_s:
                            ev = "reached"
                            ep_info[i].setdefault("ik_lag", round(lag_, 3))
                            if args.ik_balance:           # the picker's kinematics against the sim's wrist, torso frame
                                _kt, _kw = (robot.data.body_names.index(n) for n in ("torso_link", "right_wrist_yaw_link"))
                                _rm = robot_moves()
                                _fk = _rm.ask(op="fk", q=_rm.to_robot(robot.data.joint_pos[i, arm_ids]))["p"]
                                _sw = quat_apply_inverse(robot.data.body_quat_w[i, _kt].view(1, 4),
                                                         (robot.data.body_pos_w[i, _kw] - robot.data.body_pos_w[i, _kt]).view(1, 3))[0]
                                _d = [float(_sw[k]) + (-0.010 if k == 2 else 0.0) - float(_fk[k]) for k in range(3)]
                                note(i, f"  FK check: sim wrist - picker wrist {[round(100 * v, 2) for v in _d]} cm")
                            note(i, f"  IK descent done, tracking lag {lag_:.3f} rad after {float(sim_t) - ik_done_t[i]:.2f} s settle")
                elif args.track and legs[i][leg[i]][0].startswith("apple"):
                    a_now = aim_point(i)                       # the goal follows the detections
                    P.target[i] = a_now + args.goal_deep * P.normal[i]
                    apple_goal[i] = a_now
                if not ik_on[i]:
                    ev = legs_step(i, d, ang)
                if ev is not None and not ik_on[i] and args.reaim and not reaimed[i] and bool(T().target_stem.active[i]) \
                        and not bool(T().target_stem.broken[i]) and float(fruit_to_pocket()[i]) > 0.025:
                    # the camera sees where the apple is NOW (pushed / the reach stopped short): one more policy leg
                    reaimed[i] = True
                    a_now = aim_point(i)
                    note(i, f"RE-AIM: the apple is {float(fruit_to_pocket()[i]) * 100:.1f} cm from the pocket ({ev})")
                    g = legs[i][-1]
                    start_legs(i, [("apple again", a_now + args.goal_deep * g[2], g[2], g[3], False, False, False)])
                    t_leg[i] = WAYPOINT_TIMEOUT - REAIM_S
                    apple_goal[i] = a_now.clone()
                    ev = None
                if ev is not None:
                    if _vt0[i] is not None:                    # head-camera frames over this approach (CSV columns)
                        c1 = _vt_counts(i)
                        ep_info[i].update({f"appr_{k}": int(round(c1[k] - _vt0[i][k])) for k in c1})
                        note(i, f"  approach push: max {float(appr_push[i]) * 100:.1f} cm (to the staging point "
                                f"{float(appr_push0[i]) * 100:.1f}), end "
                                f"{float((apple.data.root_pos_w[i] - appr_a0[i]).norm()) * 100:.1f} cm, a0 "
                                f"{np.round((appr_a0[i] - env.scene.env_origins[i]).cpu().numpy(), 3).tolist()} now "
                                f"{np.round((apple.data.root_pos_w[i] - env.scene.env_origins[i]).cpu().numpy(), 3).tolist()}")
                        ep_info[i].update(appr_push_cm=round(float(appr_push[i]) * 100, 2),
                                          appr_push_stage_cm=round(float(appr_push0[i]) * 100, 2),
                                          appr_end_cm=round(float((apple.data.root_pos_w[i] - appr_a0[i]).norm()) * 100, 2))
                        _vt0[i] = None
                    err = float((pk[i] - apple_goal[i]).norm())
                    if RI:                                     # the CSV: against where the fruit was seen; the gate: the belief
                        ep_info[i].setdefault("reach_err_cm", round(float((pk[i] - SIGHT_W[i]).norm()) * 100, 2))
                        err = float((pk[i] - apple_goal[i] - sight_shift(i, plan=True)).norm())
                        ep_info[i].setdefault("reach_err_belief_cm", round(err * 100, 2))
                    ep_info[i].setdefault("reach_err_cm", round(err * 100, 2))
                    if i == OV:
                        reach_err_v = err
                    back = tw[i]["back"]
                    tw[i] = dict(back=back)
                    if err > GRASP_MAX_ERR and not ik_on[i]:
                        fail(i, f"the hand ended {err * 100:.1f} cm from the apple goal ({ev})")
                        start_legs(i, back)
                        go(i, S_RETURN)
                    else:
                        mv = apple.data.root_pos_w[i] - apple_goal[i]
                        u_ = P.normal[i]
                        side = torch.linalg.cross(UP, u_)
                        side = side / side.norm().clamp(min=1e-6)
                        note(i, f"  apple moved since the plan: along the approach {float((mv * u_).sum()) * 100:+.1f} cm, "
                                f"side {float((mv * side).sum()) * 100:+.1f}, up {float(mv[2]) * 100:+.1f}; "
                                f"pocket-goal {np.round(((pk[i] - apple_goal[i]) * 100).cpu().numpy(), 1).tolist()} cm")
                        note(i, f"apple goal {ev}, {err * 100:.1f} cm: PREGRASP {where(i)}")
                        h_cmd[i] = H_CUP
                        go(i, S_PREGRASP)
            elif s == S_PREGRASP:
                _cg_first = (args.close_delay_rand is not None or CGATE is not None) and "cg_delay_s" not in ep_info[i]
                _cup_s = 0.1 if (LEARNED and args.reach_hand == "cup") else float(REACH_HAND.get("cup_s", 1.0))
                if _cg_first and t < dt * 1.5 and args.close_delay_rand is not None:
                    CG_DELAY[i] = float(np.random.default_rng((args.seed, i, 7)).uniform(*args.close_delay_rand))
                if _cg_first and CGATE is not None:     # the gate decides the wait: close when the model is confident
                    _w = max(0.0, float(t) - _cup_s)
                    _go = t >= _cup_s and (_w >= args.close_gate_max or cg_prob(cg_feats(i, t, _w)) >= CGATE["thr"])
                else:
                    _go = t >= _cup_s + (CG_DELAY[i] if _cg_first else 0.0)
                if _go:
                    if _cg_first:                       # close-gate features: what the robot itself measures right now
                        _f = cg_feats(i, t, max(0.0, float(t) - _cup_s) if CGATE is not None else CG_DELAY[i])
                        ep_info[i].update({k: round(v, 4) for k, v in _f.items()})
                        if CGATE is not None:
                            ep_info[i]["cg_p"] = round(cg_prob(_f), 4)
                    note(i, f"GRASP ({args.grasp}) after the cup {where(i)}")
                    grip_since[i] = float("nan")
                    held_since[i] = float("nan")
                    sc_stopped[i] = False
                    t_closed[i] = float("nan")
                    if args.grasp == "policy":
                        use_policy_hand[i] = True
                        grasp_prev[i] = 0.0
                    if LEARNED:
                        learn_arm[i] = bool(args.learned_arm)
                        sr_flag[i] = False                      # the fruit-in-pocket input is live until the grip
                        arm._anchor[i] = q_cmd[i]
                    go(i, S_GRASP)
            elif s == S_GRASP:
                done = False
                if args.grasp == "policy":
                    lvl = obs[GRASP_OBS][i, 26:29]
                    hold_s = 0.5 if LEARNED else args.grasp_hold_s
                    if float(lvl.sum()) > args.grip_stop_n and not LEARNED:
                        h_cmd[i] = robot.data.joint_pos[i, hand._joint_ids]
                        use_policy_hand[i] = False
                        note(i, f"grasp policy: pad force {float(lvl.sum()):.1f} N > {args.grip_stop_n:g}: fingers stop")
                        done = True
                    else:
                        grip = int((lvl > 0.5).sum()) >= 2
                        if grip:
                            if math.isnan(float(grip_since[i])):
                                grip_since[i] = t
                        else:
                            grip_since[i] = float("nan")
                        gripped = not math.isnan(float(grip_since[i])) and t - float(grip_since[i]) >= 0.3
                        if gripped and math.isnan(float(held_since[i])):
                            held_since[i] = t
                        if not gripped:
                            held_since[i] = float("nan")
                        if not math.isnan(float(held_since[i])) and t - float(held_since[i]) >= hold_s:
                            note(i, f"grasp policy: GRIP held (levels {np.round(lvl.cpu().numpy(), 1).tolist()} N)")
                            done = True
                        elif math.isnan(float(held_since[i])) and t >= args.grasp_s:
                            note(i, f"grasp policy: NO GRIP in {args.grasp_s:g} s (levels {np.round(lvl.cpu().numpy(), 1).tolist()} N)")
                            done = True
                    if done and LEARNED:
                        learn_arm[i] = False                    # the arm back to the script; the policy keeps the fingers
                        sr_flag[i] = True
                        if args.learned_hold == "freeze_after_grasp":
                            h_cmd[i] = hand._processed_actions[i].clone()
                            use_policy_hand[i] = False
                    elif done and use_policy_hand[i]:
                        # the fingers stay at their last command (the hand term's current target)
                        h_cmd[i] = hand._processed_actions[i].clone()
                        use_policy_hand[i] = False
                elif PICKER:
                    if not bool(pk_on[i]):
                        pk_on[i] = True
                        pk_t0[i] = t
                        note(i, f"PICKER CLOSE: to hand_close_target at {PK_SPEED} rad/s, hold {PK_HOLD_S} s {where(i)}")
                    elif t - pk_t0[i] >= PK_HOLD_S:
                        done = True
                else:
                    if args.seat_in > 0 and not bool(holding[i]) and not seated_try[i] and not rg_keep[i] \
                            and float(pad_forces()[i, 6:9].sum()) <= args.curl_palm_n:
                        start_seat(i)
                        continue
                    if not bool(holding[i]):
                        keep = rg_keep[i]
                        rg_keep[i] = False
                        if not keep:
                            h_cmd[i] = H_CUP
                        holding[i] = True                       # the fingers close / regulate (above)
                        if WRAP:
                            wrap_ph[i] = 0
                        if SYNC:
                            if RI:
                                r_est(i)
                            if rhat[i] is None:
                                _rng = np.random.default_rng((args.seed, i, step))
                                rhat[i] = float(env._apple_radius[i]) + float(_rng.uniform(-args.sync_r_noise, args.sync_r_noise))
                            r_hat = rhat[i]
                            sync_t[i] = 0.0
                            sync_jd[i] = False
                            sync_qt[i] = 0.0
                            curl_on[i] = False
                            curl_off[i] = 0.0
                            curl_stop[i] = False
                            curl_lost[i] = False
                            cphase[i] = None
                            sync_q0[i] = h_cmd[i].clone()
                            q1 = pocket_pose(r_hat)
                            for _k in _WJ.values():
                                q1[_k] = q1[_k] + args.sync_over * _dir[_k]
                            tip_x[i] = args.thumb_tip_extra if (args.thumb_tip_small_r <= 0 or r_hat < args.thumb_tip_small_r) else 0.0
                            q1[_WJ["thumb_2"]] += float(tip_x[i]) * _dir[_WJ["thumb_2"]]
                            sync_q1[i] = q1
                            ep_info[i]["apple_r_mm"] = round(float(env._apple_radius[i]) * 1000, 1)
                    full = torch.stack([(((h_cmd[i] - _goal) * _dir >= 0) | (_gmask[g] == 0)).all() for g in range(3)])
                    if WRAP:
                        sc_stopped[i] |= (wrap_ph[i] == 2) & ((ff_pad[i] >= 0.8 * args.hold_n) | full | press_g[i] | SYNC)
                    else:
                        sc_stopped[i] |= (ff[i] >= 0.8 * args.hold_n) | full
                    if bool(sc_stopped[i].all()) and math.isnan(float(t_closed[i])):
                        t_closed[i] = t
                    if cphase[i] is not None:
                        C_ = cphase[i]
                        if C_["phase"] == "curl":
                            palm_n = float(pads[i, 6:9].sum())
                            prox = [_WJ[n] for n in args.curl_joints]
                            why = ("palm pads" if palm_n > args.curl_palm_n else "tip ran free" if bool(curl_lost[i])
                                   else "all stalled/max" if bool(curl_stop[i, prox].all()) else
                                   "time" if t - C_["t0"] > args.curl_max / args.curl_speed + 1.0 else None)
                            if why is not None:
                                curl_on[i] = False
                                C_.update(phase="hold", t1=t, why=why, palm_n=palm_n)
                        elif t - C_["t1"] >= 0.3:
                            o1 = true_off_palm(i)
                            qh_ = robot.data.joint_pos[i, hand._joint_ids]
                            dq = {n: round(float((qh_[k] - curl_q0[i, k]) * _dir[k]), 3) for n, k in _WJ.items()}
                            stl = "".join(n[0].upper() if bool(curl_stop[i, _WJ[n]]) and float(curl_off[i, _WJ[n]]) < args.curl_max - 1e-3
                                          else n[0] for n in args.curl_joints)
                            ep_info[i].update(curl_why=C_["why"], curl_palm_n=round(C_["palm_n"], 2),
                                              curl_y0_cm=round(float(C_["o0"][1]) * 100, 2), curl_y1_cm=round(float(o1[1]) * 100, 2),
                                              curl_x0_cm=round(float(C_["o0"][0]) * 100, 2), curl_x1_cm=round(float(o1[0]) * 100, 2),
                                              curl_z1_cm=round(float(o1[2]) * 100, 2), curl_stalled=stl,
                                              curl_dq=" ".join(f"{n}:{v:+.2f}" for n, v in dq.items()))
                            note(i, f"CURL-IN over ({C_['why']}, palm pads {C_['palm_n']:.1f} N, stalled {stl}): sim truth "
                                    f"centre - pocket palm frame {np.round(C_['o0'] * 100, 1).tolist()} -> "
                                    f"{np.round(o1 * 100, 1).tolist()} cm; joint travel {dq} {where(i)}")
                            cphase[i] = None
                            ep_info[i]["regrasps"] = rg_n[i]
                            weaken_target(i)
                            done = True
                    elif not math.isnan(float(t_closed[i])) and t - float(t_closed[i]) >= CLOSE_HOLD_S:
                        note(i, f"scripted close done {where(i)}" + (
                            f"; pads thumb/index/middle {np.round(ff_pad[i].cpu().numpy(), 1).tolist()} N, phases "
                            f"{wrap_ph[i].tolist()}, q {np.round(robot.data.joint_pos[i, hand._joint_ids].cpu().numpy(), 2).tolist()}"
                            if WRAP else ""))
                        if WRAP:
                            _qf = robot.data.joint_pos[i, hand._joint_ids]
                            ep_info[i].update(close_q_t1=round(float(_qf[_WJ["thumb_1"]]), 3),
                                              close_q_t2=round(float(_qf[_WJ["thumb_2"]]), 3),
                                              close_q_i1=round(float(_qf[_WJ["index_1"]]), 3),
                                              close_pad_t1=round(float(pads[i, _TX["thumb_1"]]), 2),
                                              close_pad_t2=round(float(pads[i, _TX["thumb_2"]]), 2),
                                              close_off_cm=round(float(fruit_to_pocket()[i]) * 100, 2))
                        dec = grasp_fit(i) if (SYNC and HAND_PTS is not None) else None
                        if dec is not None:
                            k_ = "fit0" if rg_n[i] == 0 else f"fit{rg_n[i]}"
                            ep_info[i].update({f"{k_}_err_mm": round(dec["err_true"] * 1000, 1),
                                               f"{k_}_off_cm": round(dec["e_norm"] * 100, 2),
                                               f"{k_}_true_off_cm": round(dec["true_off"] * 100, 2),
                                               f"{k_}_blocked": dec["blocked_s"]})
                            note(i, f"FIT (joint angles): blocked {dec['blocked_s']}, centre - pocket "
                                    f"{np.round(dec['e_palm'] * 100, 1).tolist()} cm palm frame (|{dec['e_norm'] * 100:.1f}|), "
                                    f"lag {np.round(dec['lag'], 2).tolist()}; sim truth: centre - pocket "
                                    f"{dec['true_off'] * 100:.1f} cm, fit error {dec['err_true'] * 1000:.1f} mm")
                        _gp = None
                        if GRIP is not None and dec is not None:
                            _gp = grip_p(i, dec, rg_n[i])
                            ep_info[i][f"grip_p{min(rg_n[i], 2)}"] = round(_gp, 3)
                            note(i, f"GRIP model: P(hold to the basket) {_gp:.2f} (gate {args.grip_q:g}, regrasps so far {rg_n[i]})")
                        _fit_rg = dec is not None and rg_n[i] < args.regrasp and (dec["free_any"] or dec["corr_norm"] > args.regrasp_tol)
                        _keep = args.keep_hold > 0 and dec is not None and all(dec["blocked"].values()) and \
                            float(pad_groups(pads)[i].min()) > args.keep_hold
                        if args.keep_two and args.keep_hold > 0 and dec is not None and not _keep:
                            _pg = pad_groups(pads)[i]
                            _keep = dec["blocked"]["thumb"] and float(_pg[0]) > args.keep_hold and dec["corr_norm"] < 0.03 and any(
                                dec["blocked"][f_] and float(_pg[k_]) > args.keep_hold for k_, f_ in ((1, "index"), (2, "middle"))) and in_hand(i)
                        if args.no_reopen and dec is not None:
                            _keep = in_hand(i) and dec["blocked"]["thumb"] and (dec["blocked"]["index"] or dec["blocked"]["middle"])
                        if _keep and _fit_rg:
                            note(i, f"  the fingers hold it (pads {np.round(pad_groups(pads)[i].cpu().numpy(), 1).tolist()} N): "
                                    "the hand stays closed")
                        ep_info[i]["kept"] = int(_keep)
                        _fit_rg = _fit_rg and not _keep
                        _grip_rg = _gp is not None and _gp < args.grip_q and rg_n[i] < args.regrasp + args.grip_extra
                        if dec is not None and (any(dec["blocked"].values()) if RI else in_hand(i)) and (_fit_rg or _grip_rg):
                            if _grip_rg and not _fit_rg:
                                ep_info[i]["grip_regrasp"] = 1
                                note(i, "  the grip model asks for a regrasp")
                            start_regrasp(i, dec)
                        elif args.push_in > 0 and not _keep and SYNC and push_n[i] < 1 and in_hand(i) \
                                and float(pads[i, 6:9].sum()) <= args.curl_palm_n:
                            start_push(i, float(pads[i, 6:9].sum()))
                        elif args.curl and SYNC and in_hand(i):
                            qh_ = robot.data.joint_pos[i, hand._joint_ids]
                            curl_q0[i] = qh_
                            curl_lead0[i] = (h_cmd[i] - qh_) * _dir
                            curl_stop[i] = False
                            curl_lost[i] = False
                            curl_on[i] = True
                            cphase[i] = dict(phase="curl", t0=t, o0=true_off_palm(i))
                            note(i, f"CURL-IN: proximal {args.curl_joints} curl on, start lag "
                                    f"{np.round(curl_lead0[i].cpu().numpy(), 2).tolist()}")
                        else:
                            ep_info[i]["regrasps"] = rg_n[i]
                            weaken_target(i)
                            done = True
                if done:
                    if args.grasp == "policy":
                        weaken_target(i)
                    if not in_hand(i) and not args.october:
                        fail(i, "nothing between the fingers after the close")
                        start_legs(i, tw[i]["back"])
                        go(i, S_RETURN)
                    elif PICKER:
                        note(i, f"PICKER LIFT: retrace the descent, fruit {float(fruit_to_pocket()[i]) * 100:.1f} cm from the pocket")
                        go(i, S_RETURN)
                    else:
                        back = tw[i]["back"]
                        if args.grip_kp > 0:
                            kp_goal[i] = args.grip_kp
                        if args.pull_straight:
                            start_detach(i)
                            note(i, f"PULL straight back {where(i)}")
                            go(i, S_DETACH)
                        elif args.pull_arc > 0:
                            if not start_arc(i):
                                start_detach(i)
                            go(i, S_DETACH)
                        elif args.robot_twist:
                            start_rtwist(i)
                        elif TWIST["deg"] > 0:
                            start_twist(i)
                            tw[i]["back"] = back
                            note(i, f"TWIST {TWIST['deg']:.0f} deg about the palm normal")
                            go(i, S_TWIST)
                        elif args.roll_down:
                            start_roll(i)
                            note(i, f"ROLL: fingers {roll[i]['deg0']:.0f} deg from down -> down (arm-pose policy) {where(i)}")
                            go(i, S_JTWIST if "dq" in roll[i] else S_ROLL)
                        else:
                            start_detach(i)
                            note(i, f"DETACH {where(i)}")
                            go(i, S_DETACH)
            elif s == S_WALK:
                K_ = wk[i]
                if K_.get("arm") and chain_step(i):
                    K_["arm"] = False
                if K_["t_end"] is None:
                    e_w = K_["goal"] - base_xy(i)
                    e_p, _ = pelvis_axes(i, torch.cat([e_w, torch.zeros(1, device=dev)]))
                    e2 = e_p[:2]
                    en = float(e2.norm())
                    vmax = torch.tensor(args.walk_v, device=dev)
                    # speed toward the goal: proportional, at least 0.08 m/s while > 2 cm off (the policy needs a
                    # real command to step), axis limits; acceleration limited (no jerk in the command)
                    # (2026-12-18 probe, scripts/loco_probe.py: the policy ignores commands under ~0.1 m/s, coasts
                    # after a stop and marches in place near the goal: 6-10 cm is what it gets to)
                    vd = e2 * 1.5
                    if float(vd.norm()) < args.walk_vmin:
                        vd = e2 / max(en, 1e-6) * args.walk_vmin
                    vd = torch.maximum(torch.minimum(vd, vmax), -vmax)
                    spd = float(robot.data.root_lin_vel_w[i, :2].norm())
                    if RI:                                     # from the odometry over the last 0.2 s
                        K_.setdefault("xyh", []).append(base_xy(i))
                        spd = float((K_["xyh"][-1] - K_["xyh"][-11]).norm()) / (10 * dt) if len(K_["xyh"]) > 10 else 1.0
                    if en <= 0.06:
                        vd = torch.zeros(2, device=dev)
                        K_["t_in"] = K_["t_in"] if K_["t_in"] is not None else t
                    else:
                        K_["t_in"] = None
                    acc = 1.0 * dt
                    K_["v"] = K_["v"] + (vd - K_["v"]).clamp(-acc, acc)
                    LOCO.cmd[i, 0], LOCO.cmd[i, 1] = K_["v"][0], K_["v"][1]
                    LOCO.cmd[i, 2] = 0.0
                    if LEGPOL and args.walk_yaw_gain > 0:     # the leg policy turns while side-stepping: hold the heading
                        _, yaw_ = pelvis_axes(i, torch.zeros(3, device=dev))
                        ey = math.atan2(math.sin(K_["yaw0"] - yaw_), math.cos(K_["yaw0"] - yaw_))
                        LOCO.cmd[i, 2] = max(-0.6, min(0.6, args.walk_yaw_gain * ey))
                    if os.environ.get("WALK_DEBUG") and abs(t / 0.5 - round(t / 0.5)) < 0.5 * dt / 0.5:
                        note(i, f"    walk t {t:.1f} cmd {np.round(LOCO.cmd[i].cpu().numpy(), 2).tolist()} err {en * 100:.1f} cm "
                                f"base {np.round((robot.data.root_pos_w[i] - env.scene.env_origins[i]).cpu().numpy(), 3).tolist()} "
                                f"v {np.round(robot.data.root_lin_vel_w[i].cpu().numpy(), 2).tolist()}")
                        if t < 0.6:
                            note(i, "    walk q " + str({n: round(float(robot.data.joint_pos[i, k]), 3) for k, n in enumerate(robot.joint_names)
                                                    if not any(x in n for x in ("hip", "knee", "ankle", "hand"))}))
                    if (K_["t_in"] is not None and t - K_["t_in"] > 0.5 and spd < 0.05) or t > 6.0:
                        K_["t_end"] = t
                        hold_xy[i] = robot.data.root_pos_w[i, :2].clone()     # (loco_hold) keep where the step ended
                        hold_yaw[i] = float(K_["yaw0"])
                        LOCO.cmd[i, :3] = 0.0
                        K_["v"] = torch.zeros(2, device=dev)
                elif t >= K_["t_end"] + args.walk_settle_s:
                    moved = base_xy(i) - K_["p0"]
                    mv_p, _ = pelvis_axes(i, torch.cat([moved, torch.zeros(1, device=dev)]))
                    err = math.hypot(float(mv_p[0]) - K_["dxy"][0], float(mv_p[1]) - K_["dxy"][1])
                    k_ = f"walk{walk_n[i]}" if K_["then"] == "apple" else "walkback"
                    ep_info[i][f"{k_}_err_cm"] = round(err * 100, 1)
                    note(i, f"  walk over: moved ({float(mv_p[0]) * 100:+.1f}, {float(mv_p[1]) * 100:+.1f}) cm for "
                            f"({K_['dxy'][0] * 100:+.0f}, {K_['dxy'][1] * 100:+.0f}): error {err * 100:.1f} cm {where(i)}")
                    if K_["then"] == "apple":
                        if RI:
                            take_sight(i)
                        w_ep[i] = env._fixed_waist_yaw[i]
                        if do_aim(i) == "stop":
                            pass
                        elif needs_walk(i) and start_walk_to_apple(i):
                            pass
                        else:
                            note(i, f"  re-detected from HOME after the walk: Q {float(ep_info[i].get('aim_q', 0)):.2f}")
                            start_reach(i)
                    else:
                        wk[i] = "back_done"
                        go(i, S_CHECK)
            elif s == S_RTWIST:
                W_ = rt[i]
                n_out, n_back = len(W_["out"]), len(W_["back"])
                T1 = n_out * W_["dt"]
                T2 = T1 + W_["hold"]
                if t < T1:
                    q_cmd[i] = W_["out"][min(int(t / W_["dt"]), n_out - 1)]
                elif t < T2:
                    q_cmd[i] = W_["out"][-1]
                else:
                    q_cmd[i] = W_["back"][min(int((t - T2) / W_["dt"]), n_back - 1)]
                if W_["broke"] is None and bool(T().target_stem.broken[i]):
                    W_["broke"] = round(float(t), 2)
                    ep_info[i]["twist_broke_s"] = W_["broke"]
                    note(i, f"  stem BROKE in the twist ({t:.1f} s in) {where(i)}")
                if not RI and not in_hand(i):                 # the robot decides after the pull, not during the twist
                    fail(i, "the apple slipped out during the twist")
                    start_legs(i, tw[i]["back"])
                    go(i, S_RETURN)
                elif t >= T2 + n_back * W_["dt"] + 0.1:
                    q_cmd[i] = W_["q0"]
                    note(i, f"  twist over: DETACH {where(i)}")
                    start_detach(i)
                    go(i, S_DETACH)
            elif s == S_REGRASP:
                R_ = rg[i]
                R_.setdefault("tp0", frames()[0][i].clone())
                if R_["phase"] == "open":
                    f_ = float(hv.smoothstep(torch.tensor(min(t / 0.3, 1.0))))
                    h_cmd[i] = R_["h0"] + (R_["h1"] - R_["h0"]) * f_
                    if t >= 0.4:
                        q1_, _ = checked_step(i, regrasp_step(i))
                        if q1_ is None:
                            q1_ = q_cmd[i].clone()
                        R_.update(phase="move", it=0, t0=t, q0=q_cmd[i].clone(), q1=q1_,
                                  T=move_time(q_cmd[i], q1_, args.regrasp_move_s), stop=None)
                elif R_["phase"] == "move":
                    _seated = False
                    if R_["stop"] is None:
                        u_ = min((t - R_["t0"]) / R_["T"], 1.0)
                        f_ = float(hv.smoothstep(torch.tensor(u_)))
                        if R_.get("push") and u_ < 1.0 and float(pad_forces()[i, 6:9].sum()) > args.curl_palm_n:
                            # the palm pads read: a smooth stop (0.12 s; speed -> 0 with zero end acceleration,
                            # g(x) = x - x^3 + x^4 / 2 -- no velocity jump, the path runs on fdot * tau / 2)
                            fd_ = 30.0 * u_ * u_ * (1.0 - u_) ** 2 / R_["T"]
                            R_["stop"] = (t, f_, fd_, 0.12)
                    if R_["stop"] is not None:
                        ts_, fs_, fd_, tau_ = R_["stop"]
                        x_ = min((t - ts_) / tau_, 1.0)
                        f_ = fs_ + fd_ * tau_ * (x_ - x_ ** 3 + 0.5 * x_ ** 4)
                        _seated = x_ >= 1.0
                        if _seated:
                            R_["it"] = 9
                    q_cmd[i] = R_["q0"] + (R_["q1"] - R_["q0"]) * f_
                    if _seated or (R_["stop"] is None and t - R_["t0"] >= R_["T"] + 0.25):
                        err_ = float((rg_palm(i) - robot.data.body_pos_w[i, palm_id]).norm())
                        q1_ = None
                        if err_ > 0.003 and R_["it"] < 2 and not _seated:
                            q1_, _ = checked_step(i, regrasp_step(i))
                        if q1_ is not None:
                            R_.update(it=R_["it"] + 1, t0=t, q0=q_cmd[i].clone(), q1=q1_,
                                      T=move_time(q_cmd[i], q1_, args.regrasp_move_s), stop=None)
                        else:
                            if R_.get("push"):
                                y1_ = true_off_palm(i)
                                ep_info[i].update(push_seated=int(bool(_seated)), push_y0_cm=round(float(R_["y0"][1]) * 100, 2),
                                                  push_y1_cm=round(float(y1_[1]) * 100, 2))
                                note(i, f"PUSH-IN over ({'palm pads read' if _seated else 'full length'}, {err_ * 1000:.1f} mm "
                                        f"to the target): sim truth centre - pocket {np.round(R_['y0'] * 100, 1).tolist()} -> "
                                        f"{np.round(y1_ * 100, 1).tolist()} cm; close again {where(i)}")
                            else:
                                note(i, f"REGRASP {rg_n[i]}: the pocket moved, {err_ * 1000:.1f} mm left after "
                                        f"{R_['it'] + 1} Jacobian step(s); close again {where(i)}")
                            rg_keep[i] = True
                            grip_since[i] = float("nan")
                            held_since[i] = float("nan")
                            sc_stopped[i] = False
                            t_closed[i] = float("nan")
                            go(i, S_GRASP)
            elif s == S_JTWIST:
                r = roll[i]
                q_cmd[i, r["k"]] = r["q0"] + r["dq"] * float(hv.smoothstep(torch.tensor(min(t / r["T"], 1.0))))
                if r["broke"] is None and bool(T().target_stem.broken[i]):
                    r["broke"] = "twist"
                    turned = math.degrees(abs(float(robot.data.joint_pos[i, arm_ids][r["k"]]) - r["q0"]))
                    ep_info[i].update(roll_broke="twist", roll_broke_deg=round(turned, 1),
                                      roll_broke_s=round(float(sim_t) - r["t0"], 2))
                    note(i, f"  stem BROKE in the twist after {turned:.0f} deg of wrist roll {where(i)}")
                if not in_hand(i):
                    fail(i, "the apple slipped out during the detach (twist)")
                    start_legs(i, tw[i]["back"])
                    go(i, S_RETURN)
                elif t >= r["T"] + 0.2:
                    ep_info[i].update(roll_deg1=round(finger_from_down(i)[0], 1), roll_s=round(float(sim_t) - r["t0"], 2))
                    note(i, f"  twist over ({math.degrees(r['dq']):+.0f} deg of wrist roll): fingers {finger_from_down(i)[0]:.0f} deg "
                            f"from down: back + PULL {where(i)}")
                    start_legs(i, [r["pull"]])
                    go(i, S_ROLL)
            elif s == S_ROLL:
                r = roll[i]
                k0 = leg[i]
                if r["broke"] is None and bool(T().target_stem.broken[i]):
                    r["broke"] = legs[i][k0][0]
                    ep_info[i].update(roll_broke=r["broke"], roll_broke_deg=round(finger_from_down(i)[0], 1),
                                      roll_broke_s=round(float(sim_t) - r["t0"], 2))
                    note(i, f"  stem BROKE in the {r['broke']}, fingers {finger_from_down(i)[0]:.0f} deg from down {where(i)}")
                ev = legs_step(i, d, ang)
                if ev is None and leg[i] != k0:
                    ep_info[i].update(roll_deg1=round(finger_from_down(i)[0], 1), roll_s=round(float(sim_t) - r["t0"], 2))
                    note(i, f"  roll over after {float(sim_t) - r['t0']:.1f} s: fingers {finger_from_down(i)[0]:.0f} deg from "
                            f"down ({'arrived' if bool(r.get('arr')) else 'goal budget / moved on'}): PULL {where(i)}")
                    jq = robot.data.joint_pos[i, arm_ids]
                    note(i, f"    roll joints q {np.round(jq.cpu().numpy(), 2).tolist()} room to the clip lo "
                            f"{np.round((q_cmd[i] - CLIP_LO.view(-1)[-AD:]).cpu().numpy(), 2).tolist()} hi "
                            f"{np.round((CLIP_HI.view(-1)[-AD:] - q_cmd[i]).cpu().numpy(), 2).tolist()} d {float(d[i]) * 100:.1f} cm "
                            f"ang {math.degrees(float(ang[i])):.0f} deg")
                r["arr"] = bool(P.arrived[i])
                held = in_hand(i)
                if not held and ev is None:
                    fail(i, f"the apple slipped out during the detach ({legs[i][leg[i]][0] if legs[i] else 'ik return'})")
                    ev = "lost"
                if ev is not None:
                    note(i, f"  roll + pull end ({ev}), fingers {finger_from_down(i)[0]:.0f} deg from down {where(i)}")
                    ep_info[i].update(roll_deg2=round(finger_from_down(i)[0], 1))
                    broke = bool(T().target_stem.broken[i])
                    held = in_hand(i)
                    if not outcome[i]:
                        if not broke and held:
                            fail(i, "the stem held: the hand lets go")
                        elif not held:
                            fail(i, "the apple slipped out during the detach (end)")
                        else:
                            note(i, "detached, in the hand: RETURN")
                    start_legs(i, tw[i]["back"])
                    go(i, S_RETURN)
            elif s == S_TWIST:
                w = tw[i]
                if t >= 2 * w["T"] + w["hold"] + 0.1:
                    start_detach(i)
                    note(i, f"DETACH after the twist {where(i)}")
                    go(i, S_DETACH)
            elif s == S_DETACH:
                if not isinstance(detach_path[i], dict) and abs(t - 0.5 * detach_path[i][2]) < 0.5 * dt:
                    note(i, f"  detach half way {where(i)}")
                if detach_step(i):
                    if isinstance(detach_path[i], dict) and "arc" not in detach_path[i]:
                        _D = detach_path[i]
                        _mv = robot.data.body_pos_w[i, palm_id] - _D["p0"]
                        note(i, f"  pull: palm moved {float(_mv.norm()) * 100:.1f} cm, {float((_mv * _D['d']).sum()) * 100:.1f} "
                                f"along the planned direction (planned {_D['L'] * 100:.0f})")
                    note(i, f"  detach end {where(i)}")
                    ep_info[i]["grip_detach_N"] = round(float(finger_forces()[i].sum()), 2)
                    broke = bool(T().target_stem.broken[i])
                    if RI:                                     # the pull went through (encoders: the palm moved in the torso frame)
                        _pl = float((palm_torso(i) - pull_p0[i]).norm())
                        broke = True                       # the robot has no peduncle sensor: held after the pull = picked
                        ep_info[i]["pull_cm"] = round(100 * _pl, 1)
                    held = in_hand(i) or bool(args.october)     # October: only logged here, the camera decides at READY
                    if not broke and held:
                        fail(i, "the stem held: the hand lets go")
                    elif not held:
                        fail(i, "the apple slipped out during the detach")
                    else:
                        note(i, "detached, in the hand: RETURN")
                        outcome[i] = ""
                        if LEARNED and args.learned_hold == "freeze_after_detach" and bool(use_policy_hand[i]):
                            h_cmd[i] = hand._processed_actions[i].clone()
                            use_policy_hand[i] = False
                    start_legs(i, tw[i]["back"])
                    go(i, S_RETURN)
            elif s == S_RETURN:
                ev = ("reached" if chain_step(i) else None) if ik_on[i] else legs_step(i, d, ang)
                if ev is not None:
                    go(i, S_CHECK)
            elif s == S_CHECK:
                if t >= 0.5 and (not args.leg_brake or t >= 1.5
                                 or (float(robot.data.joint_vel[i, arm_ids].abs().max()) < 0.15 and float(lim_v[i].abs().max()) < 1e-6)):
                    held = (not outcome[i]) and (cam_holds(i) if args.october else in_hand(i))
                    away = base_xy(i) - home_xy[i]
                    if held and LOCO is not None and walk_n[i] > 0 and wk[i] != "back_done" and float(away.norm()) > 0.03:
                        bp, _ = pelvis_axes(i, torch.cat([-away, torch.zeros(1, device=dev)]))
                        start_walk(i, float(bp[0]), float(bp[1]), "back", "back to the basket side")
                    elif held and dep_walk_ok(i) and dep_waist(i)[1] > args.dep_walk:
                        dep_walk_back(i, f"the basket is {dep_waist(i)[1] * 100:.0f} cm out of reach")
                    elif held and args.walk_arm_close and args.ext_hold > 0 and bool(hold_set[i]) and t < 6.0 \
                            and float((hold_xy[i] - robot.data.root_pos_w[i, :2] - ext_bias[i]).norm()) > args.ext_hold_db + 0.01:
                        pass                                 # station keeping first, the arm tucked at READY; then the arm goes out
                    elif held:
                        _dw, _ds = dep_waist(i)
                        ep_info[i]["odo_err_cm"] = round(float((robot.data.root_pos_w[i, :2] - odo_xy[i]).norm()) * 100, 1)
                        ep_info[i]["yaw_drift_deg"] = round(math.degrees(float(torch.atan2(torch.sin(base_yaw_all()[i] - start_yaw[i]),
                                                                                         torch.cos(base_yaw_all()[i] - start_yaw[i])))), 1)
                        ep_info[i]["dep_waist_deg"] = round(math.degrees(_dw), 1)
                        ep_info[i]["dep_short_cm"] = round(_ds * 100, 1)
                        if args.full_cycle:
                            note(i, "at READY: apple in the hand -> HOME")
                            start_chain(i, [VIA, HOME])
                            go(i, S_TO_HOME)
                        else:
                            tgt = _dw
                            start_waist(i, tgt)
                            w_move[i] = (*w_move[i], 0.0)
                            if args.carry_up:
                                pk_, n_, f_ = pocket_now()
                                up_ = quat_apply(frames()[1][i:i + 1], UP.view(1, 3))[0]
                                f2 = f_[i] - (f_[i] * up_).sum() * up_
                                f2 = f2 / f2.norm().clamp(min=1e-6)
                                if args.carry_mode == "close":
                                    cg = carry_goal(i)
                                    start_legs(i, [("carry_up", cg[0], cg[1], cg[2], True, False, False)])
                                else:
                                    start_legs(i, [("carry_up", pk_[i].clone(), up_, f2, True, False, False)])
                                carry_ready[i] = False
                                tw[i] = dict(up=True)
                                note(i, f"at READY: apple in the hand -> " + (f"CARRY POSE palm {args.carry_angle:.0f} deg" if args.carry_mode == "close"
                                                                   else "PALM UP where the hand is") + f", the waist to {math.degrees(tgt):+.0f} deg")
                                go(i, S_CARRY_UP)
                            else:
                                note(i, f"at READY: apple in the hand -> deposit start, the waist to {math.degrees(tgt):+.0f} deg")
                                start_chain(i, [READY, VIA, DEPS], speed=args.carry_speed)
                                go(i, S_TO_DEP)
                    else:
                        if not outcome[i]:
                            fail(i, "nothing in the hand after the pull")
                        start_chain(i, [VIA, HOME] if args.full_cycle else [READY, VIA, HOME])
                        go(i, S_FAILHOME)
            elif s == S_WAIST_DEP:
                if waist_step(i):
                    start_chain(i, [DEPS])
                    go(i, S_TO_DEP)
            elif s == S_DEPOSIT:
                ev = legs_step(i, d, ang)
                if ev is None and float(d[i]) < 0.03 and float(t_leg[i]) > 0.5:
                    ev = "within 3 cm"
                if ev is not None and float(d[i]) > BASKET["accept_m"] and held_now(i) and not dep_walk_ok(i) \
                        and int(tw[i].get("dep_retry", 0)) < args.dep_retry:
                    tw[i]["dep_retry"] = int(tw[i].get("dep_retry", 0)) + 1
                    ep_info[i]["dep_retry"] = tw[i]["dep_retry"]
                    g_ = legs[i][leg[i]]
                    drop, n_, f_, short = basket_drop(i)
                    dep_goal[i] = drop.clone()
                    note(i, f"over the basket ({ev}) but {float(d[i]) * 100:.1f} cm from the drop point: no release, "
                            f"drop point recomputed ({short * 100:.1f} cm short), try {tw[i]['dep_retry']}")
                    start_legs(i, [("basket", drop, g_[2], f_, True, False, False)])
                    ev = None
                if ev is not None and float(d[i]) > BASKET["accept_m"] and held_now(i) and dep_walk_ok(i):
                    note(i, f"over the basket ({ev}) but {float(d[i]) * 100:.1f} cm from the drop point: no release")
                    dep_walk_back(i, "the drop point was not reached")
                    ev = None
                if ev is not None and st[i] == S_DEPOSIT and tw[i].get("up") and args.release_mode == "tilt":
                    tq_, p_after, nz_ = tilt_plan(i)
                    e_ = p_after - dep_goal[i]
                    e_[2] = 0.0
                    if not tw[i].get("tilt_fixed") and float(e_.norm()) > 0.03:
                        tw[i]["tilt_fixed"] = True
                        g_ = legs[i][leg[i]]
                        note(i, f"  the tilt would put the apple {float(e_.norm()) * 100:.1f} cm off the drop point: "
                                f"palm-up goal moved by {np.round((-e_ * 100).cpu().numpy(), 1).tolist()} cm")
                        start_legs(i, [("basket", dep_goal[i] - e_, g_[2], g_[3], True, False, False)])
                    else:
                        note(i, f"over the basket palm up ({ev}, {float(d[i]) * 100:.1f} cm): TILT by the wrist roll "
                                f"{float(tq_[J_WR] - q_cmd[i, J_WR]):+.2f} rad (normal.up -> {nz_:+.2f})")
                        chain[i], seg[i] = [(q_cmd[i].clone(), tq_, args.tilt_s)], 0
                        lim_v[i] = 0.0
                        go(i, S_TILT)
                    ev = None
                if ev is not None and st[i] == S_DEPOSIT and tw[i].get("up") and args.flip_mode == "policy":
                    g_ = legs[i][leg[i]]
                    note(i, f"over the basket palm up ({ev}, {float(d[i]) * 100:.1f} cm): PALM DOWN by the arm-pose policy at the drop point")
                    start_legs(i, [("basket", dep_goal[i].clone(), -g_[2], g_[3], True, False, False)])
                    tw[i]["up"] = False
                    tw[i]["flip_policy"] = True
                    ev = None
                if ev is not None and st[i] == S_DEPOSIT and tw[i].get("up") and not tw[i].get("flip_fixed"):
                    tgt_q, nz1, nz2 = flip_plan(i)
                    e_ = flip_plan.pocket_after - dep_goal[i]
                    e_[2] = 0.0
                    tw[i]["flip_fixed"] = True
                    if float(e_.norm()) > 0.04:
                        g_ = legs[i][leg[i]]
                        tgt2 = dep_goal[i] - e_
                        note(i, f"  the palm-down turn would put the apple {float(e_.norm()) * 100:.1f} cm off the drop point: "
                                f"palm-up goal moved by {np.round((-e_ * 100).cpu().numpy(), 1).tolist()} cm")
                        start_legs(i, [("basket", tgt2, g_[2], g_[3], True, False, False)])
                        ev = None
                if ev is not None and st[i] == S_DEPOSIT and tw[i].get("up"):
                    tgt_q, nz1, nz2 = flip_plan(i)
                    note(i, f"over the basket palm up ({ev}, {float(d[i]) * 100:.1f} cm): PALM DOWN by the wrist roll "
                            f"{float(tgt_q[J_WR] - q_cmd[i, J_WR]):+.2f} rad (normal.up {nz1:+.2f})"
                            + (f" + shoulder yaw {float(tgt_q[J_SY] - q_cmd[i, J_SY]):+.2f} rad (normal.up {nz2:+.2f})"
                               if abs(float(tgt_q[J_SY] - q_cmd[i, J_SY])) > 1e-3 else ""))
                    chain[i], seg[i] = [(q_cmd[i].clone(), tgt_q, args.flip_s)], 0
                    lim_v[i] = 0.0
                    go(i, S_FLIP)
                elif ev is not None and st[i] == S_DEPOSIT:
                    if tw[i].get("flip_policy"):
                        ep_info[i]["flip_nz"] = round(float(pocket_now()[1][i, 2]), 2)
                    start_release(i, f"over the basket ({ev}, {float(d[i]) * 100:.1f} cm): RELEASE")
            elif s == S_SETTLE:
                cg = carry_goal(i)
                P.target[i], P.normal[i], P.finger[i] = cg[0], cg[1], cg[2]
                legs_step(i, d, ang)
                if args.ext_hold > 0:
                    err_ = float((hold_xy[i] - robot.data.root_pos_w[i, :2] - ext_bias[i]).norm())
                    settled_ = err_ < args.ext_hold_db + 0.01 and t > 1.0
                else:
                    settled_ = t > 1.0
                if settled_ or t > 6.0:
                    short_ = basket_drop(i)[3]
                    if held_now(i) and dep_walk_ok(i) and short_ > max(args.dep_walk, args.dep_ok):
                        dep_walk_back(i, f"in the carry pose the basket is {short_ * 100:.0f} cm out of reach")
                    else:
                        drop, n_, f_, short = basket_drop(i)
                        dep_goal[i] = drop.clone()
                        lat_ = args.carry_angle < 179.0
                        start_legs(i, [("basket", drop, n_ if lat_ else -n_, f_, True, False, False)])
                        carry_ready[i] = False
                        tw[i] = dict(up=not lat_, dep_back=(cg[0].clone(), cg[1].clone(), cg[2].clone()))
                        note(i, f"  settled ({t:.1f} s): DEPOSIT {'palm turning DOWN on the way' if lat_ else 'palm up'}, "
                                f"the arm out ({short * 100:.1f} cm short), the walker stands")
                        go(i, S_DEPOSIT)
            elif s == S_TILT:
                done_ = chain_step(i) if seg[i] < len(chain[i]) else True
                nz_ = float(pocket_now()[1][i, 2])
                if done_ or abs(nz_) < 0.3:
                    ep_info[i]["flip_nz"] = round(nz_, 2)
                    start_release(i, f"palm tilted (normal.up {nz_:+.2f}): RELEASE")
            elif s == S_FLIP:
                if seg[i] < len(chain[i]):
                    if chain_step(i):
                        seg[i] = len(chain[i])
                        tw[i]["flip_end"] = 0.0          # chain_step restarted the state timer
                else:
                    n_now = pocket_now()[1][i]
                    if float(n_now[2]) < args.flip_nz or t - tw[i]["flip_end"] > 1.5:
                        ep_info[i]["flip_nz"] = round(float(n_now[2]), 2)
                        start_release(i, f"palm down (normal.up {float(n_now[2]):+.2f}, {t - tw[i]['flip_end']:.2f} s after "
                                         f"the command): RELEASE")
            elif s == S_CARRY_UP:
                w0, w1, Tw, tw0 = w_move[i]
                tw0 += dt
                w_move[i] = (w0, w1, Tw, tw0)
                w_cmd[i] = w0 + (w1 - w0) * float(hv.smoothstep(torch.tensor(min(tw0 / Tw, 1.0))))
                if args.carry_mode == "close":
                    cg = carry_goal(i)
                    P.target[i], P.normal[i], P.finger[i] = cg[0], cg[1], cg[2]
                ev = legs_step(i, d, ang)
                if ev is not None and not tw[i].get("up_done"):
                    tw[i]["up_done"] = True
                    carry_ready[i] = True
                    ep_info[i]["carry_up_nz"] = round(float(pocket_now()[1][i, 2]), 2)
                    note(i, f"  palm up ({ev}): palm normal.up {float(pocket_now()[1][i, 2]):+.2f}")
                if tw[i].get("up_done") and tw0 >= Tw + 0.3 and args.carry_mode == "close":
                    note(i, "  in the carry pose, the waist turned: SETTLE")
                    go(i, S_SETTLE)
                elif tw[i].get("up_done") and tw0 >= Tw + 0.3:
                    if held_now(i) and dep_walk_ok(i) and dep_waist(i)[1] > args.dep_walk:
                        dep_walk_back(i, f"palm up, the basket is {dep_waist(i)[1] * 100:.0f} cm out of reach")
                    else:
                        drop, n_, f_, short = basket_drop(i)
                        dep_goal[i] = drop.clone()
                        start_legs(i, [("basket", drop, -n_, f_, True, False, False)])
                        tw[i] = dict(up=True, dep_back=(pocket_now()[0][i].clone(), pocket_now()[1][i].clone(),
                                                       pocket_now()[2][i].clone()))
                        note(i, f"DEPOSIT: arm-pose policy over the basket, PALM UP ({short * 100:.1f} cm short)")
                        go(i, S_DEPOSIT)
            elif s == S_RELEASE:
                if abs(t / 0.4 - round(t / 0.4)) < 0.5 * dt / 0.4:
                    rel = apple.data.root_pos_w[i] - env.scene.env_origins[i]
                    note(i, f"  release t={t:.1f}: apple {np.round(rel.cpu().numpy(), 2).tolist()} "
                            f"v {float(apple.data.root_lin_vel_w[i].norm()):.2f} m/s, "
                            f"{float(fruit_to_pocket()[i]) * 100:.0f} cm from the pocket")
                f = float(hv.smoothstep(torch.tensor(min(t / args.open_s, 1.0))))
                h_cmd[i] = tw[i]["h_closed"] + (H_OPEN - tw[i]["h_closed"]) * f
                rad_ = env._apple_radius[i:i + 1] if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) \
                    else torch.full((1,), 0.04, device=dev)
                settled = (t >= args.open_s + 0.3 and float(apple.data.root_lin_vel_w[i].norm()) < 0.1 and
                           bool(bk.apple_in_basket(apple.data.root_pos_w[i:i + 1] - env.scene.env_origins[i:i + 1], rad_)[0]))
                if t >= args.open_s + RELEASE_S or settled:
                    rad = env._apple_radius[i:i + 1] if isinstance(getattr(env, "_apple_radius", None), torch.Tensor) \
                        else torch.full((1,), 0.04, device=dev)
                    inb = bool(bk.apple_in_basket(apple.data.root_pos_w[i:i + 1] - env.scene.env_origins[i:i + 1], rad)[0])
                    rel = apple.data.root_pos_w[i] - env.scene.env_origins[i]
                    note(i, ("IN THE BASKET" if inb else "released, but NOT in the basket") +
                         f" (apple env-local {np.round(rel.cpu().numpy(), 2).tolist()}, "
                         f"{float(fruit_to_pocket()[i]) * 100:.0f} cm from the pocket)")
                    if inb and not deposited[i]:
                        deposited[i] = True
                        n_deposits += 1
                        ep_info[i]["land_cm"] = round(float((rel[:2] - torch.tensor(bk.CENTER_XY, device=dev)).norm()) * 100, 2)
                        ep_info[i]["t_deposited"] = round(float(sim_t), 2)
                    if not args.full_cycle:
                        note(i, "episode over" + (" (DEPOSITED)" if inb else " (missed the basket)"))
                        go(i, S_DONE)
                        continue
                    db = tw[i]["dep_back"]
                    start_legs(i, [("deposit start", db[0], db[1], db[2], True, False, False)])
                    go(i, S_BACK)
            elif s == S_BACK:
                if legs_step(i, d, ang) is not None:
                    start_chain(i, [HOME])
                    go(i, S_DEP_HOME)
            elif s == S_WAIST_BACK:
                if waist_step(i):
                    if deposited[i]:
                        note(i, "DONE")
                        go(i, S_DONE)
                    else:
                        finish_fail(i)

        if step % 250 == 0:
            from collections import Counter
            cnt = Counter(NAMES[int(x)] for x in st)
            rtf = 250 * dt / max(time.time() - wall0, 1e-6)
            wall0 = time.time()
            print(f"t={sim_t:6.1f}s  x{rtf:.2f} real time  deposited {n_deposits}/{N}  {dict(cnt)}", flush=True)

        if args.stop_after_pull and t_all_done is None and all(
                bool(outcome[i]) or int(st[i]) in (S_RETURN, S_CHECK, S_TO_HOME, S_DONE) or deposited[i] for i in range(N)):
            t_all_done = sim_t
            print(f"[harvest sim] every env past the pull at {sim_t:.1f} s (--stop_after_pull)", flush=True)
        if (args.one_try or all(deposited)) and bool((st == S_DONE).all()) and t_all_done is None:
            t_all_done = sim_t
            print(f"[harvest sim] every env done at {sim_t:.1f} s, deposited {n_deposits}/{N}", flush=True)
        if args.video and args.cam_env is not None and t_all_done is None and int(st[args.cam_env]) == S_DONE:
            t_all_done = sim_t                   # (2026-12-26 user) the filmed tree is over: --tail_s more, then stop
            print(f"[harvest sim] the filmed env {args.cam_env} is done at {sim_t:.1f} s: stopping after {args.tail_s:.0f} s", flush=True)
        if (t_all_done is not None and sim_t - t_all_done >= args.tail_s) or sim_t >= args.max_s:
            break

if video is not None:
    video.close()
    print(f"[harvest sim] video: {args.video} ({args.video_fps} fps, simulated time, {sim_t:.1f} s)", flush=True)
print(f"[harvest sim] deposited {n_deposits}/{N}; tries per env {tries}", flush=True)
for i in range(N):
    print(f"  env {i}: " + ("deposited" if deposited[i] else f"NOT deposited ({NAMES[int(st[i])]})") +
          f", {tries[i]} tries this tree", flush=True)
if TRUNK:
    _tch = [i for i in range(N) if TK_[i]["first"]]
    print(f"[harvest sim] trunk: touched in {len(_tch)}/{N} envs, grasped (thumb+fingers) in "
          f"{sum(TK_[i]['grip'] for i in range(N))}/{N}; first touch: "
          + json.dumps(dict(_Counter_tk(TK_[i]['first'].split(':')[0] for i in _tch))), flush=True)
    for i in _tch:
        D_ = TK_[i]
        print(f"  env {i}: first {D_['first']}, max {D_['f_max']:.1f} N (reach {D_['f_reach']:.1f} / grasp "
              f"{D_['f_grasp']:.1f} / detach {D_['f_detach']:.1f} / transport {D_['f_transport']:.1f}), "
              f"{D_['contact_s']:.2f} s, grip {D_['grip']}, " + ("deposited" if deposited[i] else "NOT deposited"),
              flush=True)
from collections import Counter as _Counter
print("[harvest sim] outcomes: " + json.dumps(dict(_Counter("deposited" if deposited[i] else (outcome[i] or NAMES[int(st[i])])
                                                           for i in range(N)))), flush=True)
if args.csv:
    import csv
    new_file = not os.path.exists(args.csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    keys = ["seed", "env", "yaw_deg", "x_sh", "y_sh", "z_sh", "dist_sh", "seen", "aim_dist", "esc_name", "esc_lag", "esc_qd", "esc_s", "aim_yaw_deg", "aim_heading_deg", "trunk_beta_deg", "trunk_known", "control", "arm_layout", "grasp_style", "ik_el", "ik_az", "ik_n", "ik_ms", "ik_moved_cm", "ik_body_cm", "ik_lag",
            "aim_tilt_deg", "aim_q", "roll_deg0", "roll_deg1", "roll_s", "roll_broke", "roll_broke_deg",
            "roll_broke_s", "roll_deg2", "roll_room_deg", "roll_axis_dot", "deposited", "outcome",
            "appr_frames", "appr_det", "appr_occl", "appr_out", "appr_push_cm", "appr_push_stage_cm", "appr_end_cm", "ready_push_cm",
            "apple_r_mm", "close_q_t1", "close_q_t2", "close_q_i1", "close_pad_t1", "close_pad_t2", "close_off_cm",
            "regrasps", "walks", "walk1_cm", "walk1_err_cm", "walk2_cm", "walk2_err_cm", "walkback_err_cm", "fell", "cl_base_cm", "cl_pocket_cm", "cl_tilt_deg", "cl_gyro", "cg_delay_s", "cg_t_pre", "cg_tilt_deg", "cg_dtilt_deg", "cg_gyro_now", "cg_gyro_max", "cg_gyro_mean", "cg_armvel", "cg_waist_deg", "cg_p", "tries", "try1_outcome", "loco_tilt_max_deg", "loco_drift_max_cm", "loco_yaw_max_deg", "loco_z_min", "twist_deg", "twist_s", "twist_joint_rad", "twist_broke_s", "body_skips", "push_seated", "push_y0_cm", "push_y1_cm", "curl_why", "curl_palm_n", "curl_y0_cm", "curl_y1_cm",
            "curl_x0_cm", "curl_x1_cm", "curl_z1_cm", "curl_stalled", "curl_dq",
            "fail_state", "fail_t", "reach_err_cm", "grip_detach_N", "grip_min_transport_N", "land_cm", "t_deposited",
            "t_escape", "t_walk", "t_reach", "t_grasp", "t_twist", "t_detach", "t_transport", "t_active",
            "arm_qd_max", "arm_qdd_max", "arm_jerk_max", "arm_jerk_rms", "apple_force_max_N", "damage_thr_N",
            "neighbours_knocked", "walk_s", "trunk_r_top_mm", "trunk_f_reach", "trunk_f_grasp", "trunk_f_detach",
            "trunk_f_transport", "trunk_f_max", "trunk_contact_s", "trunk_first", "trunk_grip", "trunk_grip_s",
            "trunk_apple_f", "trunk_links", "hang", "stem_break_cause", "stem_peak_pull_N", "stem_peak_bend_Nm",
            "stem_peak_twist_Nm", "trunk_sway_k", "trunk_sway_k_kink", "trunk_deflect_cm", "trunk_scale", "trunk_zeta", "pull_dir", "odo_err_cm", "yaw_drift_deg", "dep_waist_deg", "dep_short_cm", "dep_walkback", "carry_up_nz", "flip_nz", "dep_retry", "carry_v_p90", "carry_v_max", "grip_p0", "grip_p1", "grip_p2", "grip_regrasp", "trunk_known", "trunk_beta_deg", "ped_peak_f", "ped_apple_f", "carry_v_states"] + [f"fit{k}_{c}" for k in range(3) for c in ("err_mm", "off_cm", "true_off_cm", "blocked")]
    keys += ["robot_info", "kept", "arc_deg", "arc_yaw", "reach_err_belief_cm", "pull_cm", "stem_law", "knocked", "stem_s", "stem_theta_d", "stem_peak_theta_deg", "stem_break_theta_deg", "stem_break_pull_N"]
    keys += [f"ff_{p_}_{m_}_N" for p_ in ("grasp", "detach", "carry") for m_ in ("max", "mean")]
    if not new_file:
        with open(args.csv, newline="") as fh0:
            _hdr = next(csv.reader(fh0), None)
        if _hdr:
            keys = _hdr                                   # an existing CSV keeps its own columns (appended seeds line up)
    with open(args.csv, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        if new_file:
            wr.writeheader()
        PH = {"t_escape": (S_ESCAPE,), "t_walk": (S_WALK,), "t_reach": (S_TO_READY, S_APPROACH),
              "t_grasp": (S_PREGRASP, S_GRASP, S_REGRASP), "t_twist": (S_TWIST, S_RTWIST, S_JTWIST, S_ROLL),
              "t_detach": (S_DETACH,), "t_transport": (S_RETURN, S_CHECK, S_TO_HOME, S_WAIST_DEP, S_TO_DEP, S_DEPOSIT, S_RELEASE, S_CARRY_UP, S_FLIP, S_SETTLE, S_TILT)}
        for i in range(N):
            for kk, ss in PH.items():
                ep_info[i][kk] = round(sum(ph_time[i].get(x, 0.0) for x in ss), 2)
            ep_info[i]["walk_s"] = ep_info[i]["t_walk"]
            ep_info[i]["t_active"] = round(sum(v for x, v in ph_time[i].items() if x not in (S_START, S_DONE)), 2)
            ep_info[i].update(arm_qd_max=round(float(ST_["qd_max"][i]), 3), arm_qdd_max=round(float(ST_["qdd_max"][i]), 2),
                              arm_jerk_max=round(float(ST_["jk_max"][i]), 1),
                              arm_jerk_rms=round(math.sqrt(float(ST_["jk_ss"][i]) / max(float(ST_["jk_n"][i]), 1.0)), 2),
                              apple_force_max_N=round(float(ST_["f_apple"][i]), 2),
                              damage_thr_N=round(float(getattr(env, "_fruit_damage_force", torch.full((N,), float("nan")))[i]), 2),
                              grip_min_transport_N=(round(ST_["grip_min"][i], 2) if math.isfinite(ST_["grip_min"][i]) else ""),
                              neighbours_knocked=int((T().status[i] == 3).sum()))
            ep_info[i]["trunk_r_top_mm"] = round(TRUNK_R_TOP * 1000, 1)
            if args.trunk_sway and getattr(env, "_sway", None) is not None:
                ep_info[i].update(trunk_sway_k=round(float(env._sway.k[i, 0]), 1),
                                  trunk_sway_k_kink=round(float(env._sway.k[i, 1]), 1),
                                  trunk_zeta=round(float(env._sway.zeta[i]), 3),
                                  trunk_scale=round(float(env._sway.scale[i]), 3),
                                  trunk_deflect_cm=round(100 * float(env._sway.peak_deflect[i]), 2))
            ep_info[i]["pull_dir"] = args.pull_dir
            ep_info[i]["carry_v_states"] = " ".join(f"{k}:{np.percentile(v_, 90):.2f}" for k, v_ in CVS_[i].items())
            if PED_N:
                ep_info[i]["ped_peak_f"] = round(float(env._peduncles.peak_f[i]), 2)
                ep_info[i]["ped_apple_f"] = round(float(env._peduncles.f_apple[i]), 2)
            _ts = T().target_stem
            ep_info[i].update(hang=int(args.hang), stem_break_cause=["", "pull", "bend", "twist"][int(_ts.break_cause[i])],
                              stem_peak_pull_N=round(float(_ts.peak_pull[i]), 2),
                              stem_peak_bend_Nm=round(float(_ts.peak_bend[i]), 3),
                              stem_peak_twist_Nm=round(float(_ts.peak_twist[i]), 3))
            ep_info[i]["stem_law"] = args.stem_law
            ep_info[i]["robot_info"] = args.robot_info + args.reach_odom
            if args.hang:
                ep_info[i].update(stem_peak_theta_deg=round(float(_ts.peak_theta[i]), 1),
                                  stem_break_theta_deg=round(float(_ts.theta_break[i]), 1), stem_break_pull_N=round(float(_ts.pull_break[i]), 2))
            if args.stem_law == "li2016":
                ep_info[i].update(knocked=int(ep_info[i].get("knocked", 0)), stem_s=round(float(_ts.s_ratio[i]), 3),
                                  stem_theta_d=round(float(_ts.theta_d[i]), 1))
            for p_, r_ in FF_ST[i].items():
                ep_info[i].update({f"ff_{p_}_max_N": round(r_[0], 2), f"ff_{p_}_mean_N": round(r_[1] / max(r_[2], 1), 2)})
            if TRUNK:
                D_ = TK_[i]
                ep_info[i].update({f"trunk_{k_}": round(D_[k_], 2) for k_ in
                                   ("f_reach", "f_grasp", "f_detach", "f_transport", "f_max", "contact_s", "grip_s",
                                    "apple_f")})
                ep_info[i].update(trunk_first=D_["first"], trunk_grip=D_["grip"],
                                  trunk_links=" ".join(sorted(n.replace("right_", "").replace("_link", "")
                                                              for n in D_["links"])))
            wr.writerow({**ep_info[i], "deposited": int(deposited[i]),
                         "outcome": "deposited" if deposited[i] else (outcome[i] or NAMES[int(st[i])])})
if args.mj_dump:
    import json as _json
    os.makedirs(os.path.dirname(os.path.abspath(args.mj_dump)), exist_ok=True)
    with open(args.mj_dump, "a") as fh:
        for i in range(N):
            if "_mj_scene" not in ep_info[i]:
                continue
            fh.write(_json.dumps(dict(seed=args.seed, env=i, deposited=int(deposited[i]),
                                      outcome="deposited" if deposited[i] else (outcome[i] or NAMES[int(st[i])]),
                                      scene=ep_info[i]["_mj_scene"], events=ep_info[i].get("_mj", []),
                                      info={k: v for k, v in ep_info[i].items() if not k.startswith("_")})) + "\n")
    if MJREC:
        _np = os.path.splitext(args.mj_dump)[0] + f"_seed{args.seed}.npz"
        np.savez_compressed(_np, t=np.array([r[0] for r in MJREC], np.float32), tgt=np.stack([r[1] for r in MJREC]),
                            cmd=np.stack([r[2] for r in MJREC]), root=np.stack([r[3] for r in MJREC]),
                            root_q=np.stack([r[4] for r in MJREC]), apple=np.stack([r[5] for r in MJREC]),
                            q=np.stack([r[6] for r in MJREC]), joint_names=np.array(robot.joint_names),
                            stiffness=robot.data.joint_stiffness[0].cpu().numpy(), damping=robot.data.joint_damping[0].cpu().numpy(),
                            effort=robot.data.joint_effort_limits[0].cpu().numpy() if hasattr(robot.data, "joint_effort_limits") else np.zeros(1),
                            armature=robot.data.joint_armature[0].cpu().numpy() if hasattr(robot.data, "joint_armature") else np.zeros(1),
                            origins=env.scene.env_origins.cpu().numpy(), physics_dt=env.physics_dt, dt=dt,
                            arm_names=np.array(arm_names), arm_default=ARM_DEFAULT.reshape(-1, AD)[0].cpu().numpy(),
                            obs_arm_names=np.array([robot.joint_names[j] for j in arm._reach_arm_cfg.joint_ids]),
                            obs_arm_default=robot.data.default_joint_pos[0, arm._reach_arm_cfg.joint_ids].cpu().numpy(),
                            clip_lo=CLIP_LO.cpu().numpy(), clip_hi=CLIP_HI.cpu().numpy(), vmax=ARM_VMAX, amax=ARM_AMAX,
                            speed=args.speed, pocket=np.array(POCKET, np.float32), arm_policy=str(args.arm_policy),
                            reach_layout=str(REACH_LAYOUT), belief_goal=int(args.belief_goal),
                            hand_names=np.array(hand_names), h_cup=H_CUP.cpu().numpy(), h_open=H_OPEN.cpu().numpy(),
                            h_dir=_dir.cpu().numpy(), h_goal=_goal.cpu().numpy(), close_mode=str(args.close_mode),
                            sync_s=args.sync_s, sync_over=args.sync_over, sync_preload=args.sync_preload,
                            sync_r_noise=args.sync_r_noise, thumb_tip_extra=args.thumb_tip_extra,
                            thumb_tip_small_r=args.thumb_tip_small_r, wrap_touch_n=args.wrap_touch_n,
                            wrap_stall=args.wrap_stall, wrap_max_lag=args.wrap_max_lag, close_speed=args.close_speed,
                            pocket_pose=np.array([POCKET_POSE[n] for n in ("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]))
        print(f"[harvest sim] MuJoCo command record -> {_np}", flush=True)
    print(f"[harvest sim] MuJoCo dump -> {args.mj_dump}", flush=True)
if args.diag:
    print(f"[diag] waist term in the arm action: {getattr(arm, '_waist_id', None) is not None}")
    print(f"{'state':12s} {'max|qd|':>8s} {'max lag':>8s} {'waist err':>9s}  palm path/disp per segment (cm)")
    for k in NAMES:
        if k in DIAG:
            D = DIAG[k]
            segs = " ".join(f"{a*100:.0f}/{b*100:.0f}" for a, b in D["segs"][:8])
            print(f"{k:12s} {D['qd']:8.2f} {D['lag']:8.3f} {math.degrees(D['werr']):9.1f}  {segs}")
if TRACE is not None:
    os.makedirs(args.trace_dir, exist_ok=True)
    cols = (["t", "state"] + [f"q{j}" for j in range(7)] + [f"qcmd{j}" for j in range(7)] + [f"qd{j}" for j in range(7)]
            + [f"pad{j}" for j in range(9)] + ["f_thumb", "f_index", "f_middle", "base_x", "base_y", "base_z",
                                                "g_x", "g_y", "g_z", "apple_x", "apple_y", "apple_z", "waist"])
    for k in TRACE_ENVS:
        np.savez_compressed(os.path.join(args.trace_dir, f"seed{args.seed}_env{k}.npz"), data=np.stack(TRACE[k]),
                            cols=np.array(cols), names=np.array(NAMES), deposited=int(deposited[k]), arm_joints=np.array(list(arm._joint_names)),
                            outcome=str(outcome[k]), log=np.array(log[k]))
    print(f"[harvest sim] traces -> {args.trace_dir}", flush=True)
sys.stdout.flush()
os._exit(0)
