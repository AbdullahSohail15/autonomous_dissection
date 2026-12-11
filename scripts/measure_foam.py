"""First metric check: foam top face size and its height above the load-cell bar tops, from one stereo pair.
    python3 scripts/measure_foam.py captures/stereo/<stamp>_A.png"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dissect.stereo import Stereo
pa = sys.argv[1]; st = Stereo()
rl, rr = st.rectify(cv2.imread(pa), cv2.imread(pa[:-6] + "_B.png"))
s = 0.5; g = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s) for x in (rl, rr)]
dmin = int(st.f * st.B / 0.5 * s) // 16 * 16; nd = ((int(st.f * st.B / 0.25 * s) - dmin) // 16 + 1) * 16
d = cv2.resize(st.disparity(*g, min_disp=dmin, num_disp=nd), (rl.shape[1], rl.shape[0]), interpolation=cv2.INTER_NEAREST) / s
P = st.points_rect(d); ok = np.isfinite(d)
hsv = cv2.cvtColor(rl, cv2.COLOR_BGR2HSV)

def fit_plane(X, max_pts=50000):
    """LS plane with outlier trimming. Uses the 3x3 covariance (NOT svd of the Nx3 matrix: full_matrices
    builds an NxN U and exhausted RAM on 2026-12-03, which got the VS Code/tmux scope OOM-killed)."""
    X = X[np.isfinite(X).all(1)]
    if len(X) > max_pts: X = X[np.random.default_rng(0).choice(len(X), max_pts, replace=False)]
    for _ in range(3):
        c = X.mean(0); n = np.linalg.eigh(np.cov((X - c).T))[1][:, 0]; r = (X - c) @ n
        X = X[np.abs(r) < max(3 * np.std(r), 2e-4)]
    return c, n * np.sign(n[2]), np.std((X - c) @ n), X

# foam top: the largest dark blob that is nearest to the camera
dark = ((hsv[..., 2] < 60) & ok).astype(np.uint8)
dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
best = min((i for i in range(1, n) if stats[i, 4] > 20000), key=lambda i: np.nanmedian(P[..., 2][lab == i]))
m = cv2.erode((lab == best).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0     # interior only
c, nrm, rms, X = fit_plane(P[m])
# top-face outline -> 3D: take the blob contour, back-project rays onto the plane
cnt = max(cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
box = cv2.boxPoints(cv2.minAreaRect(cnt))
Kr = st.P1[:3, :3]; rays = (np.linalg.inv(Kr) @ np.c_[box, np.ones(4)].T).T
corners = rays * ((c @ nrm) / (rays @ nrm))[:, None]
e = [np.linalg.norm(corners[i] - corners[(i + 1) % 4]) * 1000 for i in range(4)]
print(f"foam top: depth {c[2]*1000:.1f} mm, plane rms {rms*1000:.2f} mm, tilt {np.degrees(np.arccos(abs(nrm[2]))):.1f} deg from optical axis")
print(f"foam top face (dark region, min-area rectangle): {np.mean(e[0::2]):.1f} x {np.mean(e[1::2]):.1f} mm")
# load-cell bars: bright, unsaturated (silver) pixels; keep those near a common plane below the foam
silver = (hsv[..., 1] < 40) & (hsv[..., 2] > 150) & ok & (P[..., 2] > c[2] + 0.005)
cb, nb, rmsb, Xb = fit_plane(P[silver])
h = (cb - c) @ nrm
print(f"bar tops: plane rms {rmsb*1000:.2f} mm ({len(Xb)} pts), angle to foam plane {np.degrees(np.arccos(abs(nb @ nrm))):.1f} deg")
print(f"foam top above bar tops: {h*1000:.1f} mm  (= foam thickness if the foam rests on the bar tips)")
vis = rl.copy(); cv2.drawContours(vis, [box.astype(int)], -1, (0, 0, 255), 3); vis[silver] = (0, 255, 0)
cv2.imwrite(os.path.join(os.path.dirname(pa), "..", "depth", "foam_measure.jpg"), cv2.resize(vis, None, fx=0.5, fy=0.5))
