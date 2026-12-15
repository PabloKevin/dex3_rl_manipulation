"""Unit checks of arm_pose_visible.visible_fraction / hemisphere_points on hand-made geometry (no Isaac):
python tests/visible_fraction_check.py"""
import ast
import math
import os

import torch

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs", "mdp", "arm_pose_visible.py")
tree = ast.parse(open(SRC).read())
ns = {"torch": torch, "math": math}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("visible_fraction", "hemisphere_points"):
        exec(compile(ast.Module([node], []), SRC, "exec"), ns)
vf, hemi_pts = ns["visible_fraction"], ns["hemisphere_points"]

H = hemi_pts(12)
assert H.shape == (12, 3) and bool((H[:, 2] > 0).all()) and torch.allclose(H.norm(dim=-1), torch.ones(12), atol=1e-6)
cam = torch.tensor([[0.0, 0.0, 0.0]])
c = torch.tensor([[0.6, 0.0, 0.0]])          # apple 0.6 m in front of the camera along +x
r = torch.tensor([0.04 * 0.95])
none_c, none_r = torch.zeros(1, 1, 3), torch.zeros(1, 1)
cases = []
# 1 nothing in the way
cases.append(("clear", vf(c, r, cam, none_c, none_r, H), 1.0, 1.0))
# 2 a big sphere on the line, halfway: fully blocked
cases.append(("full block", vf(c, r, cam, torch.tensor([[[0.3, 0.0, 0.0]]]), torch.tensor([[0.06]]), H), 0.0, 0.0))
# 3 a sphere beside the line (does not touch any ray)
cases.append(("beside", vf(c, r, cam, torch.tensor([[[0.3, 0.2, 0.0]]]), torch.tensor([[0.05]]), H), 1.0, 1.0))
# 4 a sphere BEHIND the apple (farther from the camera): does not hide it
cases.append(("behind", vf(c, r, cam, torch.tensor([[[0.75, 0.0, 0.0]]]), torch.tensor([[0.06]]), H), 1.0, 1.0))
# 5 a wall covering about half the apple: a big sphere whose surface crosses the line of sight near the apple
#   (centre offset sideways so its edge splits the apple's silhouette)
half = vf(c, r, cam, torch.tensor([[[0.5, 0.0 + 0.5, 0.0]]]), torch.tensor([[0.5]]), H)
cases.append(("about half", half, 0.25, 0.75))
# 6 radius 0 occluder = none
cases.append(("radius 0", vf(c, r, cam, torch.tensor([[[0.3, 0.0, 0.0]]]), torch.tensor([[0.0]]), H), 1.0, 1.0))
# 7 batch of 2 + camera straight above (alt frame branch)
cb = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
cc = torch.tensor([[0.0, 0.0, 0.4], [0.6, 0.0, 0.0]])
oc = torch.tensor([[[0.0, 0.0, 0.7]], [[0.3, 0.2, 0.0]]])
orr = torch.tensor([[0.06], [0.05]])
b = vf(cc, torch.tensor([0.038, 0.038]), cb, oc, orr, H)
cases.append(("batch[0] above, blocked", b[0:1], 0.0, 0.0))
cases.append(("batch[1] clear", b[1:2], 1.0, 1.0))
ok = True
for name, v, lo, hi in cases:
    x = float(v[0]) if v.ndim else float(v)
    good = lo - 1e-6 <= x <= hi + 1e-6
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name:26s} visible {x:.3f}  (expected {lo:.2f}..{hi:.2f})")
print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
