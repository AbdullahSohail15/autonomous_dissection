"""Small OpenCV helpers: click points on an image; stereo 3D at a clicked left pixel."""
import numpy as np, cv2


def click_points(img, n, title, scale=0.5, labels=None):
    """Left-click n points (Backspace undoes, Esc aborts). Returns original-image pixel coords (n x 2)."""
    pts = []
    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x / scale, y / scale))
    cv2.namedWindow(title); cv2.setMouseCallback(title, cb)
    while True:
        v = cv2.resize(img, None, fx=scale, fy=scale)
        for i, (x, y) in enumerate(pts):
            cv2.circle(v, (int(x * scale), int(y * scale)), 6, (0, 0, 255), 2)
            cv2.putText(v, (labels or [str(k + 1) for k in range(n)])[i], (int(x * scale) + 8, int(y * scale) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        msg = f"click {n - len(pts)} more" if len(pts) < n else "ENTER to accept"
        cv2.putText(v, msg + "  (Backspace undo, Esc abort)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(title, v); k = cv2.waitKey(30) & 0xFF
        if k == 27: cv2.destroyWindow(title); raise KeyboardInterrupt("aborted")
        if k == 8 and pts: pts.pop()
        if k in (13, 10) and len(pts) == n: cv2.destroyWindow(title); return np.array(pts)


def stereo_point(st, P_rect, uv_left, win=7):
    """3D point (left camera frame) at an original left pixel, from the rectified point cloud (median in a window)."""
    r = cv2.undistortPoints(np.array([[uv_left]], np.float64), st.K1, st.D1, R=st.R1, P=st.P1).reshape(2)
    x, y = int(round(r[0])), int(round(r[1])); h = win // 2
    patch = P_rect[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(1) & (patch[:, 2] > 0) & (patch[:, 2] < 2)]
    if len(patch) < 5:
        return None
    return st.rect_to_left(np.median(patch, axis=0))
