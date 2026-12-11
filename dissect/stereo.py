"""Stereo geometry: load calib/stereo.yaml, rectify, disparity, depth and 3D points (left camera frame, metres)."""
import os, yaml, numpy as np, cv2

CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calib")
CALIB = os.path.join(CALIB_DIR, "stereo.yaml")                 # ChArUco calibration as delivered
CALIB_REFINED = os.path.join(CALIB_DIR, "stereo_refined.yaml") # + rotation correction (use this)

class Stereo:
    def __init__(self, path=CALIB_REFINED, alpha=0):
        c = yaml.safe_load(open(path))
        self.size = tuple(c["image_size"])
        self.K1, self.D1 = np.array(c["left"]["K"]), np.array(c["left"]["D"])
        self.K2, self.D2 = np.array(c["right"]["K"]), np.array(c["right"]["D"])
        self.R, self.T = np.array(c["R"]), np.array(c["T"]).reshape(3, 1)
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi1, self.roi2 = cv2.stereoRectify(
            self.K1, self.D1, self.K2, self.D2, self.size, self.R, self.T, alpha=alpha,
            flags=cv2.CALIB_ZERO_DISPARITY)
        self.m1 = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1, self.size, cv2.CV_16SC2)
        self.m2 = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2, self.size, cv2.CV_16SC2)
        self.f = self.P1[0, 0]; self.B = -self.P2[0, 3] / self.P2[0, 0]

    def rectify(self, left, right):
        return (cv2.remap(left, *self.m1, cv2.INTER_LINEAR), cv2.remap(right, *self.m2, cv2.INTER_LINEAR))

    def disparity(self, rl, rr, min_disp=0, num_disp=512, block=5):
        """Semi-global matching on rectified images -> float disparity in px (NaN where invalid)."""
        sgbm = cv2.StereoSGBM_create(minDisparity=min_disp, numDisparities=num_disp, blockSize=block,
                                     P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, disp12MaxDiff=1,
                                     uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        # SGBM leaves the first min_disp+num_disp columns empty; pad on the left so the whole overlap is matched.
        pad = min_disp + num_disp
        padf = lambda im: cv2.copyMakeBorder(im, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
        d = sgbm.compute(padf(rl), padf(rr))[:, pad:].astype(np.float32) / 16.0
        d[d <= min_disp] = np.nan
        return d

    def points_rect(self, disp):
        """3D points (H x W x 3) in the RECTIFIED left frame."""
        return cv2.reprojectImageTo3D(np.nan_to_num(disp, nan=-1), self.Q)

    def rect_to_left(self, pts):
        """Rectified-left frame -> original left camera frame (R1 rotates left->rectified)."""
        return pts @ self.R1          # x_left = R1^T x_rect  (row vectors)

    def triangulate(self, uv_left, uv_right):
        """Triangulate matching ORIGINAL (distorted) pixels -> Nx3 points in the left camera frame."""
        ul = cv2.undistortPoints(np.asarray(uv_left, np.float64).reshape(-1, 1, 2), self.K1, self.D1)
        ur = cv2.undistortPoints(np.asarray(uv_right, np.float64).reshape(-1, 1, 2), self.K2, self.D2)
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = np.hstack([self.R, self.T])
        X = cv2.triangulatePoints(P1, P2, ul.reshape(-1, 2).T, ur.reshape(-1, 2).T)
        return (X[:3] / X[3]).T


def epipolar_error(st, left, right, n_features=6000):
    """Median distance [px] of SIFT matches from their epipolar lines under the current calibration.
    ~0.5 px when the calibration is valid; several px when the cameras have moved relative to each other."""
    sift = cv2.SIFT_create(n_features)
    g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x for x in (left, right)]
    k1, d1 = sift.detectAndCompute(g[0], None); k2, d2 = sift.detectAndCompute(g[1], None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d2, k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 30:
        return float("nan"), len(m)
    p1 = np.float64([k1[x.queryIdx].pt for x in m]); p2 = np.float64([k2[x.trainIdx].pt for x in m])
    n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), st.K1, st.D1).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), st.K2, st.D2).reshape(-1, 2)
    _, inl = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 2.0 / st.K1[0, 0])
    k = inl.ravel() > 0; n1, n2 = n1[k], n2[k]
    t = st.T.ravel(); E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ st.R
    h1 = np.c_[n1, np.ones(len(n1))]; h2 = np.c_[n2, np.ones(len(n2))]; l2 = h1 @ E.T
    e = np.abs(np.sum(h2 * l2, 1)) / np.linalg.norm(l2[:, :2], axis=1) * st.K2[0, 0]
    return float(np.median(e)), int(len(e))


def match_point(st_full, left, right, uv, uv_right_hint=None, z_near=0.20, z_far=0.70, half=14, min_ncc=0.8,
                min_margin=0.08, hint_window=8):
    """Stereo 3D of ONE clicked left pixel, anywhere in the image (full-image rectification, no dense depth map).

    st_full: a Stereo(alpha=1). The patch around the left pixel is searched along the same row of the rectified
    right image (NCC, sub-pixel). With uv_right_hint (the user's click on the same feature in the RIGHT image) the
    search is limited to +-hint_window px around it, and the hint must lie on the left pixel's epipolar row (within
    hint_window px): this removes wrong matches on repetitive texture and depth edges. Without a hint the best
    score must beat every other candidate by min_margin and matching back must land within 1 px.
    Returns (X in the left camera frame [m], refined right pixel (original image), info str) or (None, None, info)."""
    gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
    gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right
    rl, rr = st_full.rectify(gl, gr)
    p = cv2.undistortPoints(np.array([[uv]], np.float64), st_full.K1, st_full.D1, R=st_full.R1, P=st_full.P1).reshape(2)
    x, y = int(round(p[0])), int(round(p[1]))
    H, W = rl.shape
    if not (2 * half <= x < W - 2 * half and half <= y < H - half):
        return None, None, "too close to the image border"
    f, B = st_full.f, st_full.B
    lo, hi = x - int(f * B / z_near) - 1, x - int(f * B / z_far)
    if uv_right_hint is not None:
        q = cv2.undistortPoints(np.array([[uv_right_hint]], np.float64), st_full.K2, st_full.D2,
                                R=st_full.R2, P=st_full.P2).reshape(2)
        if abs(q[1] - p[1]) > hint_window:
            return None, None, f"the two clicks are {abs(q[1] - p[1]):.0f} px off the same epipolar line: not the same feature?"
        lo, hi = int(q[0]) - hint_window, int(q[0]) + hint_window
    lo, hi = max(half, lo), min(W - half - 1, hi)
    if hi - lo < 3:
        return None, None, "no search range (depth outside 0.2-0.7 m?)"
    tpl = rl[y - half:y + half + 1, x - half:x + half + 1]
    if tpl.std() < 4:
        return None, None, "too little texture around the click"
    strip = rr[y - half:y + half + 1, lo - half:hi + half + 1]
    r = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED).ravel()
    k = int(np.argmax(r)); best = float(r[k])
    if best < min_ncc:
        return None, None, f"weak match (score {best:.2f})"
    if uv_right_hint is None:
        other = np.r_[r[:max(0, k - 3)], r[k + 4:]]
        if len(other) and best - other.max() < min_margin:
            return None, None, f"ambiguous match (score {best:.2f}): click it in the RIGHT image too"
    if (k == 0 or k == len(r) - 1) and uv_right_hint is not None:
        return None, None, "best match at the edge of the search window: click the right image more precisely"
    sub = 0.0
    if 0 < k < len(r) - 1:
        a, b, c = r[k - 1], r[k], r[k + 1]; den = a - 2 * b + c
        sub = 0.5 * (a - c) / den if den != 0 else 0.0
    xr = lo + k + sub
    d = p[0] - xr
    if d <= 0:
        return None, None, "non-positive disparity"
    Z = f * B / d
    Xr = np.array([(p[0] - st_full.P1[0, 2]) * Z / f, (p[1] - st_full.P1[1, 2]) * Z / f, Z])
    X = st_full.R1.T @ Xr
    pr = cv2.projectPoints((X @ st_full.R.T + st_full.T.ravel()).reshape(1, 3), np.zeros(3), np.zeros(3),
                           st_full.K2, st_full.D2)[0].reshape(2)
    return X, pr, f"match score {best:.2f}"
