# System overview: G1 apple picker, sim2real stack

`SYSTEM_OVERVIEW_sim2real_2026_12_12.pdf` (current) explains how `~/g1_fruits_picker/apple_picker/g1_launch.sh` and the
sim2real stack work: what runs on the laptop, the Jetson and the Unitree firmware; the control chain from the policy down
to the motor drivers; every sensor and where each policy input comes from; DDS topics; concurrency; state machines; safety
stops; and a ranked list of problems and optimisations. All diagrams are plain text.

Section 0 separates what ran on the real robot (last session 2026-10-21 17:10-17:15: dual-3 daemon on v20 md5 95a864ae,
onboard runner, onboard vision, harvest and follow toys, sim2real commit 3227fc5) from what was built after it and only
tested in simulation (AppleArmPose-v5, aim map, AppleGraspArmPose-v2/v3, v5 I/O in `sim2real/`, not wired in;
AppleArmPose-v6 camera-aware reach, 2026-12-14, report in `docs/reach_v6/`).

`SYSTEM_OVERVIEW_sim2real_2026_10_17.*` is the first version, kept for reference.

The `.html` files are the sources. To rebuild a PDF:

```bash
python3 -m venv /tmp/wp && /tmp/wp/bin/pip install weasyprint
/tmp/wp/bin/python -c "import weasyprint as w; w.HTML('SYSTEM_OVERVIEW_sim2real_2026_12_12.html').write_pdf('SYSTEM_OVERVIEW_sim2real_2026_12_12.pdf')"
```
