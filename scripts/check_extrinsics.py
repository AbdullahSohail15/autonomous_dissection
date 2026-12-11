"""Compare the calibrated left->right pose with the pose implied by today's images (both camera assignments)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dissect.stereo import Stereo
st = Stereo(); A, B = cv2.imread(sys.argv[1], 0), cv2.imread(sys.argv[2], 0)
sift = cv2.SIFT_create(8000)
def rotdeg(R): return np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
for name, L, Rimg in [("video6=left", A, B), ("video0=left", B, A)]:
    k1, d1 = sift.detectAndCompute(L, None); k2, d2 = sift.detectAndCompute(Rimg, None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d2, k=2) if x.distance < 0.75 * y.distance]
    p1 = np.float64([k1[x.queryIdx].pt for x in m]); p2 = np.float64([k2[x.trainIdx].pt for x in m])
    n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), st.K1, st.D1).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), st.K2, st.D2).reshape(-1, 2)
    # epipolar error with the CALIBRATED pose, in px (Sampson-like, normalised coords * f)
    tx = np.array([[0, -st.T[2, 0], st.T[1, 0]], [st.T[2, 0], 0, -st.T[0, 0]], [-st.T[1, 0], st.T[0, 0], 0]])
    E = tx @ st.R
    h1 = np.c_[n1, np.ones(len(n1))]; h2 = np.c_[n2, np.ones(len(n2))]
    l2 = h1 @ E.T; err = np.abs(np.sum(h2 * l2, 1)) / np.linalg.norm(l2[:, :2], axis=1) * st.K2[0, 0]
    # pose actually seen today
    Ee, inl = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 1.0 / st.K1[0, 0])
    _, Rm, tm, inl2 = cv2.recoverPose(Ee, n1, n2, np.eye(3), mask=inl)
    inl = inl2.ravel() > 0
    print(f"{name}: {len(m)} matches, {inl.sum()} essential inliers; calibrated-pose epipolar error on those: "
          f"median {np.median(err[inl]):.1f} px")
    print(f"   rotation today vs calib: {rotdeg(Rm @ st.R.T):.2f} deg;  today R angle {rotdeg(Rm):.2f} deg (calib {rotdeg(st.R):.2f}); "
          f"t dir today {np.round(tm.ravel(),3)} vs calib {np.round(st.T.ravel()/np.linalg.norm(st.T),3)}")
