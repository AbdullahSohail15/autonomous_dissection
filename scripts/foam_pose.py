"""Foam pose + size from a stereo pair; draws the foam frame and outline on the left image.
    python3 scripts/foam_pose.py captures/stereo/<stamp>_A.png    (A = left, B = right)"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dissect.stereo import Stereo
from dissect import foam
pa = sys.argv[1]; st = Stereo()
L, R = cv2.imread(pa), cv2.imread(pa[:-6] + "_B.png")
fp = foam.estimate(L, R, st)
Ls, Ws, Hs = fp.size
print(f"foam top: {Ls*1e3:.1f} x {Ws*1e3:.1f} mm, height above bars {Hs*1e3:.1f} mm, plane rms {fp.plane_rms*1e3:.2f} mm, "
      f"{fp.n_top_pts} pts; centre at {np.round(fp.T_cam_foam[:3,3]*1e3,1)} mm (left cam)")
outline = np.array([[sx * Ls / 2, sy * Ws / 2, 0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
bottom = outline - [0, 0, Hs]
vis = L.copy()
for box, col in ((outline, (0, 0, 255)), (bottom, (0, 200, 255))):
    cv2.polylines(vis, [foam.project_foam(box, fp, st).astype(np.int32)], True, col, 3)
o, x, y, z = foam.project_foam(np.array([[0, 0, 0], [.015, 0, 0], [0, .015, 0], [0, 0, .015]]), fp, st).astype(int)
for p, col in ((x, (0, 0, 255)), (y, (0, 255, 0)), (z, (255, 0, 0))): cv2.arrowedLine(vis, tuple(o), tuple(p), col, 4)
# round trip check: project a point, back-project it
uv = foam.project_foam(np.array([[0.01, -0.005, 0]]), fp, st)
print("pixel round trip (mm):", np.round(foam.pixel_to_foam(uv, fp, st)[0] * 1e3, 3))
out = os.path.join(os.path.dirname(pa), "..", "depth", "foam_pose.jpg"); cv2.imwrite(out, cv2.resize(vis, None, fx=0.5, fy=0.5))
print("wrote", os.path.realpath(out))
