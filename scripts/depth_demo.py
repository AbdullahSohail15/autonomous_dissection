"""Rectify a stereo pair, compute SGBM disparity + depth, save visualisations.
    python3 scripts/depth_demo.py captures/stereo/<stamp>_A.png      (A = left/video6, B = right/video0)"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dissect.stereo import Stereo
pa = sys.argv[1]; pb = pa[:-6] + "_B.png"; out = os.path.join(os.path.dirname(pa), "..", "depth"); os.makedirs(out, exist_ok=True)
st = Stereo(); L, R = cv2.imread(pa), cv2.imread(pb)
rl, rr = st.rectify(L, R)
print(f"rectified: f = {st.f:.1f} px, baseline = {st.B*1000:.2f} mm")
# epipolar lines check image
vis = cv2.hconcat([rl, rr])
for y in range(40, vis.shape[0], 60): cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 0), 1)
cv2.imwrite(f"{out}/rectified_pair.jpg", cv2.resize(vis, None, fx=0.5, fy=0.5))
# disparity: work at half resolution for speed, then scale up
s = 0.5
gl, gr = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s) for x in (rl, rr)]
# expected disparity range from depth 0.15-0.6 m
dmin = int(st.f * st.B / 0.5 * s) // 16 * 16; dmax = int(st.f * st.B / 0.25 * s)
nd = ((dmax - dmin) // 16 + 1) * 16
d = st.disparity(gl, gr, min_disp=dmin, num_disp=nd, block=5)
d = cv2.resize(d, (rl.shape[1], rl.shape[0]), interpolation=cv2.INTER_NEAREST) / s
Z = st.f * st.B / d
v = np.isfinite(Z)
print(f"valid depth: {v.mean()*100:.0f}% of pixels; depth percentiles 5/50/95: "
      f"{np.nanpercentile(Z,5)*1000:.0f} / {np.nanpercentile(Z,50)*1000:.0f} / {np.nanpercentile(Z,95)*1000:.0f} mm")
lo, hi = np.nanpercentile(Z, 2), np.nanpercentile(Z, 98)
col = cv2.applyColorMap((255 * (1 - np.clip((np.nan_to_num(Z, nan=hi) - lo) / (hi - lo), 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO)
col[~v] = 0
cv2.putText(col, f"depth {lo*1000:.0f} (red) .. {hi*1000:.0f} mm (blue)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 3)
cv2.imwrite(f"{out}/depth_color.jpg", cv2.resize(cv2.hconcat([rl, col]), None, fx=0.5, fy=0.5))
np.save(f"{out}/depth_m.npy", Z.astype(np.float32)); cv2.imwrite(f"{out}/rect_left.png", rl)
print("wrote", os.path.realpath(out))
