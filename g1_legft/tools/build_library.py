"""Harvest-trace library for HarvestDisturbanceCommand: bench traces (play_harvest_robot.py --trace_dir) ->
g1_legft/assets/harvest_traces.npz with, per 50 Hz sample, the right-arm q_cmd (RIGHT_ARM_JOINTS order), the waist
yaw target, the bench state and whether an apple is held (state RETURN..RELEASE with finger force on it).

  python g1_legft/tools/build_library.py logs/legft_traces/trace/*.npz [logs/v7_work/mjreplay/trace/*.npz]
"""
import sys

import numpy as np

RIGHT_ARM_JOINTS = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
                    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
S_DETACH, S_RELEASE = 6, 13
OUT = "g1_legft/assets/harvest_traces.npz"


def main(paths):
    Q, W, S, Hd, starts, lengths, first = [], [], [], [], [], [], []
    n0 = 0
    dt = None
    for p in sorted(paths):
        z = np.load(p, allow_pickle=True)
        D, c = z["data"], {str(k): i for i, k in enumerate(z["cols"])}
        if "arm_joints" in z.files:
            names = [str(x) for x in z["arm_joints"]]
            order = [names.index(j) for j in RIGHT_ARM_JOINTS]
        else:
            order = list(range(7))                      # older traces: assumed RIGHT_ARM_JOINTS order
        q = D[:, [c[f"qcmd{j}"] for j in range(7)]][:, order]
        st = D[:, c["state"]].astype(np.int16)
        f = D[:, c["f_thumb"]] + D[:, c["f_index"]] + D[:, c["f_middle"]]
        hold = (st >= S_DETACH) & (st <= S_RELEASE) & (f > 0.5)
        d = float(np.median(np.diff(D[:, 0])))
        dt = d if dt is None else dt
        assert abs(d - dt) < 1e-6, (p, d, dt)
        Q.append(q.astype(np.float32)); W.append(D[:, c["waist"]].astype(np.float32)); S.append(st); Hd.append(hold)
        starts.append(n0); lengths.append(len(D)); first.append(q[0]); n0 += len(D)
    Q = np.concatenate(Q)
    lo, hi = np.percentile(Q, 1, axis=0), np.percentile(Q, 99, axis=0)
    rest = np.median(np.stack(first), axis=0)
    np.savez_compressed(OUT, q=Q, w=np.concatenate(W), state=np.concatenate(S), holding=np.concatenate(Hd),
                        starts=np.array(starts), lengths=np.array(lengths), dt=dt, q_lo=lo.astype(np.float32),
                        q_hi=hi.astype(np.float32), q_rest=rest.astype(np.float32), joints=np.array(RIGHT_ARM_JOINTS),
                        sources=np.array(sorted(paths)))
    W_ = np.concatenate(W)
    print(f"{OUT}: {len(starts)} traces, {n0 * dt / 60:.1f} min, dt {dt}; waist {np.degrees(W_.min()):.0f}..{np.degrees(W_.max()):.0f} deg; "
          f"holding {np.concatenate(Hd).mean() * 100:.0f}% of samples")
    print("q box lo", np.round(lo, 2), "\n      hi", np.round(hi, 2), "\n  rest", np.round(rest, 2))


if __name__ == "__main__":
    main(sys.argv[1:])
