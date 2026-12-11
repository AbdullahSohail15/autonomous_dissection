"""Foam mask with SAM 2 (run with the segmentation venv:  .venv-seg/bin/python scripts/segment_foam.py ...).

Prompt (automatic): stereo depth -> height of every point above the dominant plane (the fixture) -> the
largest compact region 10-60 mm above it (the foam; instrument shafts are higher and thin) -> its
centroid is SAM 2's positive point. --point X Y overrides it with a pixel in the left image.

    .venv-seg/bin/python scripts/segment_foam.py --left L.png --right R.png --out mask.png [--vis vis.jpg]
"""
import argparse, os, sys, time, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect.stereo import Stereo
from dissect.foam import depth_rect, fit_plane

WEIGHTS = os.path.join(ROOT, "models", "sam2.1_b.pt")


def auto_prompt(L, R, st, h_min=0.010, h_max=0.060):
    rl, rr = st.rectify(L, R)
    P = st.points_rect(depth_rect(st, rl, rr)); ok = np.isfinite(P).all(-1) & (P[..., 2] > 0.1) & (P[..., 2] < 1.0)
    # dominant plane by RANSAC on a subsample (3x3 covariance refinement only, never an NxN SVD)
    X = P[ok]; rng = np.random.default_rng(0); X = X[rng.choice(len(X), min(len(X), 60000), replace=False)]
    best = None
    for _ in range(300):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9: continue
        n /= np.linalg.norm(n); inl = np.abs((X - a) @ n) < 0.002
        if best is None or inl.sum() > best.sum(): best = inl
    c0, n0, _, _ = fit_plane(X[best])                        # normal points away from the camera (+z)
    h = np.where(ok, -((np.nan_to_num(P) - c0) @ n0), np.nan)  # height above the plane, towards the camera
    band = ((h > h_min) & (h < h_max)).astype(np.uint8)
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(band)
    best_i, best_score = None, 0
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        fill = area / float(w * hh)                            # compact blobs (a block), not thin shafts
        if area > 20000 and fill > 0.5 and area * fill > best_score:
            best_i, best_score = i, area * fill
    if best_i is None:
        raise RuntimeError("no raised compact object found for the SAM prompt")
    # centroid in rectified-left pixels -> original left pixels
    cx, cy = cen[best_i]
    ray = np.linalg.inv(st.P1[:3, :3]) @ np.array([cx, cy, 1.0])
    ray = st.R1.T @ ray
    uv = cv2.projectPoints(ray.reshape(1, 3), np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(2)
    hb = h[lab == best_i]
    return uv, float(np.nanmedian(hb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True); ap.add_argument("--right", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--vis")
    ap.add_argument("--point", type=float, nargs=2, help="prompt pixel in the left image (skips the auto prompt)")
    ap.add_argument("--points", type=float, nargs="+", help="several prompt pixels x1 y1 x2 y2 ... (all on the foam)")
    a = ap.parse_args()
    L, R = cv2.imread(a.left), cv2.imread(a.right)
    st = Stereo()
    pts = None
    if a.points:
        pts = np.array(a.points, float).reshape(-1, 2); uv, hgt = pts[0], float("nan")
    elif a.point:
        uv, hgt = np.array(a.point), float("nan")
    else:
        uv, hgt = auto_prompt(L, R, st)
    print(f"prompt: pixel {np.round(uv, 1)}" + ("" if np.isnan(hgt) else f", region {hgt * 1e3:.1f} mm above the fixture plane"))
    from ultralytics import SAM
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    model = SAM(WEIGHTS if os.path.exists(WEIGHTS) else "sam2.1_b.pt")
    t0 = time.time()
    if pts is not None:      # several positive points = one object
        res = model(L, points=[pts.tolist()], labels=[[1] * len(pts)], verbose=False)[0]
    else:
        res = model(L, points=[[float(uv[0]), float(uv[1])]], labels=[1], verbose=False)[0]
    masks = res.masks.data.cpu().numpy().astype(bool)
    m = masks[int(np.argmax(masks.sum((1, 2))))] if len(masks) > 1 else masks[0]
    if m.shape != L.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    # keep the component containing the prompt, fill holes
    n, lab = cv2.connectedComponents(m.astype(np.uint8))
    k = lab[int(round(uv[1])), int(round(uv[0]))]
    if k > 0: m = lab == k
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = cv2.drawContours(np.zeros(m.shape, np.uint8), cnts, -1, 1, -1).astype(bool)
    cv2.imwrite(a.out, m.astype(np.uint8) * 255)
    print(f"SAM 2: mask {m.sum()} px ({m.mean() * 100:.1f}% of the image) in {time.time() - t0:.2f} s -> {a.out}")
    if a.vis:
        v = L.copy(); v[m] = (0.5 * v[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.drawContours(v, cnts, -1, (0, 255, 0), 3); cv2.drawMarker(v, tuple(int(x) for x in uv), (0, 0, 255), cv2.MARKER_CROSS, 40, 4)
        cv2.imwrite(a.vis, v)


if __name__ == "__main__":
    main()
