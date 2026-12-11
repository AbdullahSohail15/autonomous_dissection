"""Decide which EMEET is the calibrated LEFT camera: rectify a pair both ways and score the matches.
Correct assignment: rectified matches have ~0 vertical offset and positive disparity (x_left > x_right)."""
import sys, glob, numpy as np, cv2
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from dissect.stereo import Stereo
a, b = sys.argv[1], sys.argv[2]
A, B = cv2.imread(a), cv2.imread(b)
st = Stereo(); sift = cv2.SIFT_create(4000)
for name, L, R in [("A=video6 left", A, B), ("B=video0 left", B, A)]:
    rl, rr = st.rectify(L, R)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY), None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d2, k=2) if x.distance < 0.7 * y.distance]
    p1 = np.float32([k1[x.queryIdx].pt for x in m]); p2 = np.float32([k2[x.trainIdx].pt for x in m])
    dy, dx = p1[:, 1] - p2[:, 1], p1[:, 0] - p2[:, 0]
    good = np.abs(dy) < 3
    print(f"{name}: {len(m)} matches, median |dy| {np.median(np.abs(dy)):.2f} px, "
          f"inliers(|dy|<3) {good.mean()*100:.0f}%, median disparity {np.median(dx[good]) if good.any() else float('nan'):.1f} px")
