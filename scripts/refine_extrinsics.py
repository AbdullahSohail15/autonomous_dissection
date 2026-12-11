"""Rotation-only correction of the stereo extrinsics from natural features in several pairs.

Keeps both intrinsics and T (baseline) from the ChArUco calibration; fits a small rotation dR so that
x_right = (dR R) x_left + T, minimising the epipolar distance (px) of SIFT matches (robust loss).
Writes calib/stereo_refined.yaml (the original calib/stereo.yaml is left as it is).

    python3 scripts/refine_extrinsics.py captures/stereo/*_A.png      # *_A = left (video6), *_B = right
"""
import sys, os, copy, time, yaml, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dissect.stereo import Stereo, CALIB
st_orig = None
st = Stereo(CALIB); sift = cv2.SIFT_create(8000)

def matches(pa, pb):
    L, R = cv2.imread(pa, 0), cv2.imread(pb, 0)
    k1, d1 = sift.detectAndCompute(L, None); k2, d2 = sift.detectAndCompute(R, None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d2, k=2) if x.distance < 0.75 * y.distance]
    p1 = np.float64([k1[x.queryIdx].pt for x in m]); p2 = np.float64([k2[x.trainIdx].pt for x in m])
    n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), st.K1, st.D1).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), st.K2, st.D2).reshape(-1, 2)
    _, inl = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 2.0 / st.K1[0, 0])   # geometric outliers only
    k = inl.ravel() > 0
    return n1[k], n2[k]

def epi_px(rvec, n1, n2):
    R = cv2.Rodrigues(rvec)[0] @ st.R; t = st.T.ravel()
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    h1 = np.c_[n1, np.ones(len(n1))]; h2 = np.c_[n2, np.ones(len(n2))]
    l2 = h1 @ E.T
    return np.sum(h2 * l2, 1) / np.linalg.norm(l2[:, :2], axis=1) * st.K2[0, 0]

pairs = [(a, a[:-6] + "_B.png") for a in sys.argv[1:]]
data = [matches(a, b) for a, b in pairs]
n1 = np.vstack([d[0] for d in data]); n2 = np.vstack([d[1] for d in data])
e0 = np.abs(epi_px(np.zeros(3), n1, n2))
sol = least_squares(lambda r: epi_px(r, n1, n2), np.zeros(3), loss="huber", f_scale=1.0)
e1 = np.abs(epi_px(sol.x, n1, n2))
print(f"{len(pairs)} pairs, {len(n1)} matches")
print(f"epipolar error  before: median {np.median(e0):.2f} px, 90% {np.percentile(e0,90):.2f}")
print(f"                after : median {np.median(e1):.2f} px, 90% {np.percentile(e1,90):.2f}")
print(f"correction dR: {np.degrees(np.linalg.norm(sol.x)):.3f} deg about axis {np.round(sol.x/np.linalg.norm(sol.x),3)} (right-camera frame)")
for (a, _), (m1, m2) in zip(pairs, data):     # per-pair check: is it one consistent correction?
    print(f"   {os.path.basename(a)[:22]}: after median {np.median(np.abs(epi_px(sol.x, m1, m2))):.2f} px")
c = yaml.safe_load(open(CALIB))
c["R"] = (cv2.Rodrigues(sol.x)[0] @ st.R).tolist()
c["refinement"] = dict(method="rotation-only, natural-feature epipolar fit; K, D, T from ChArUco calib",
                       date=time.strftime("%Y-%m-%d %H:%M"), dR_rotvec=sol.x.tolist(),
                       dR_deg=float(np.degrees(np.linalg.norm(sol.x))), n_pairs=len(pairs), n_matches=int(len(n1)),
                       epipolar_median_px_before=float(np.median(e0)), epipolar_median_px_after=float(np.median(e1)),
                       left_device="EMEET usb-0000:80:14.0-12.2 (video6 on 2026-12-03)",
                       right_device="EMEET usb-0000:80:14.0-2 (video0 on 2026-12-03)")
out = os.path.join(os.path.dirname(CALIB), "stereo_refined.yaml")
yaml.safe_dump(c, open(out, "w"), sort_keys=False, default_flow_style=None); print("wrote", out)
