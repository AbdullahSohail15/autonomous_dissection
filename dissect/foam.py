"""Foam pose from one stereo pair, in the ORIGINAL left camera frame (metres).

Foam frame F (as dissect/planner.py): origin at the centre of the top face, z up out of the foam
(towards the camera), x along the long edge of the top face. The top face is the dark (black)
surface: its plane is fitted to the stereo points, and the face outline uses only points ON that
plane, so the black side faces seen at an angle do not widen it. Height = top plane to the
load-cell bar tops (the foam rests on the bar tips).
"""
from dataclasses import dataclass
import numpy as np, cv2
from .stereo import Stereo


def fit_plane(X, max_pts=50000, iters=4):
    """Robust LS plane (3x3 covariance, never an NxN SVD). Returns centroid, unit normal (+z_cam), rms, inliers."""
    X = X[np.isfinite(X).all(1)]
    if len(X) > max_pts:
        X = X[np.random.default_rng(0).choice(len(X), max_pts, replace=False)]
    for _ in range(iters):
        c = X.mean(0); n = np.linalg.eigh(np.cov((X - c).T))[1][:, 0]; r = (X - c) @ n
        X = X[np.abs(r) < max(3 * np.std(r), 2e-4)]
    n = n * np.sign(n[2])
    return c, n, float(np.std((X - c) @ n)), X


@dataclass
class FoamPose:
    T_cam_foam: np.ndarray       # 4x4, left camera <- foam
    size: tuple                  # (L, W, H) [m]
    plane_rms: float             # [m]
    n_top_pts: int
    top_mask: np.ndarray         # rectified-left pixels used for the top face


def depth_rect(st, rl, rr, z_near=0.25, z_far=0.5, scale=0.5):
    g = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale) for x in (rl, rr)]
    dmin = int(st.f * st.B / z_far * scale) // 16 * 16
    nd = ((int(st.f * st.B / z_near * scale) - dmin) // 16 + 1) * 16
    d = st.disparity(*g, min_disp=dmin, num_disp=nd)
    return cv2.resize(d, (rl.shape[1], rl.shape[0]), interpolation=cv2.INTER_NEAREST) / scale


def estimate(left, right, st=None, dark_v=60, mask=None):
    """mask: optional foam mask in the ORIGINAL left image (e.g. SAM 2, scripts/segment_foam.py). Without
    it the top face is the nearest large dark blob (the black top layer)."""
    st = st or Stereo()
    rl, rr = st.rectify(left, right)
    d = depth_rect(st, rl, rr)
    P = st.points_rect(d); ok = np.isfinite(d)
    hsv = cv2.cvtColor(rl, cv2.COLOR_BGR2HSV)
    if mask is not None:
        region = cv2.remap(np.asarray(mask, np.uint8), *st.m1, cv2.INTER_NEAREST) > 0     # -> rectified left
        if region.sum() < 5000:
            raise RuntimeError("foam mask is (almost) empty after rectification")
    else:
        dark = cv2.morphologyEx(((hsv[..., 2] < dark_v) & ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
        blobs = [i for i in range(1, n) if stats[i, 4] > 20000]
        if not blobs:
            raise RuntimeError("no dark foam top found")
        best = min(blobs, key=lambda i: np.nanmedian(P[..., 2][lab == i]))     # nearest large dark blob
        region = lab == best
    interior = cv2.erode(region.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if mask is not None:                       # the mask includes the side faces: the top = the largest flat patch (RANSAC)
        Xi = P[interior & ok]; rng = np.random.default_rng(0)
        Xs = Xi[rng.choice(len(Xi), min(len(Xi), 20000), replace=False)]
        best, cnt = None, 0
        for _ in range(400):
            p0, p1, p2 = Xs[rng.choice(len(Xs), 3, replace=False)]
            nv = np.cross(p1 - p0, p2 - p0); ln = np.linalg.norm(nv)
            if ln < 1e-12: continue
            k = int((np.abs((Xs - p0) @ (nv / ln)) < 0.0015).sum())
            if k > cnt: best, cnt = (p0, nv / ln), k
        p0, nv = best
        Pn = np.nan_to_num(P, nan=9.0)
        interior &= np.abs((Pn - p0) @ nv) < 0.0015
    c, nrm, rms, _ = fit_plane(P[interior & ok])
    # top face = region pixels lying within 1.5 mm of the plane
    on = region & ok & (np.abs((np.nan_to_num(P) - c) @ nrm) < 0.0015)
    X = P[on]
    zf = -nrm                                                   # up = towards the camera
    a = np.cross(zf, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(zf, a)
    uv = np.c_[(X - c) @ a, (X - c) @ b].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(uv)
    # robust extent: trim 0.5 % on each side along the rectangle axes
    e1 = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); e2 = np.array([-e1[1], e1[0]])
    q = uv - [cx, cy]
    ext = [np.percentile(q @ e, 99.5) - np.percentile(q @ e, 0.5) for e in (e1, e2)]
    mid = [0.5 * (np.percentile(q @ e, 99.5) + np.percentile(q @ e, 0.5)) for e in (e1, e2)]
    ctr2 = np.array([cx, cy]) + mid[0] * e1 + mid[1] * e2
    if ext[1] > ext[0]:
        e1, e2, ext = e2, -e1, ext[::-1]
    xf = e1[0] * a + e1[1] * b; yf = np.cross(zf, xf)
    origin = c + ctr2[0] * a + ctr2[1] * b
    # height above the silver load-cell bars
    silver = (hsv[..., 1] < 40) & (hsv[..., 2] > 150) & ok & (np.nan_to_num(P[..., 2]) > c[2] + 0.005)
    cb, _, _, _ = fit_plane(P[silver])
    H = float((cb - origin) @ nrm)
    T_rect = np.eye(4); T_rect[:3, :3] = np.column_stack([xf, yf, zf]); T_rect[:3, 3] = origin
    T_left_rect = np.eye(4); T_left_rect[:3, :3] = st.R1.T            # left <- rectified
    return FoamPose(T_left_rect @ T_rect, (float(ext[0]), float(ext[1]), H), rms, int(on.sum()), on)


def pixel_to_foam(uv, fp, st=None):
    """Original (distorted) left-image pixels -> points on the top plane, foam coords (N x 3, z = 0)."""
    st = st or Stereo()
    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), st.K1, st.D1).reshape(-1, 2)
    rays = np.c_[n, np.ones(len(n))]
    R, t = fp.T_cam_foam[:3, :3], fp.T_cam_foam[:3, 3]
    z = R[:, 2]
    X = rays * ((t @ z) / (rays @ z))[:, None]
    return (X - t) @ R


def project_foam(Xf, fp, st=None):
    """Foam-frame points -> original left-image pixels."""
    st = st or Stereo()
    R, t = fp.T_cam_foam[:3, :3], fp.T_cam_foam[:3, 3]
    Xc = np.asarray(Xf, float) @ R.T + t
    return cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(-1, 2)
