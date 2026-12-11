"""Draw both arms + the sponge as the calibration sees them now (read-only), next to the live left-camera image.

    python3 scripts/show_scene.py            # -> real/runs/scene_<time>.png

Right-arm base frame. Each arm: base origin, flange (GetPose), instrument = mount offset (CAD a, b) + shaft to the tip
(CAD FK, wrist straight). The left arm is mapped with right <- left from calib/diag_corners.yaml. Sponge: the touched
diagonal P-Q and the two possible rectangles (the mirror is not resolved yet).
"""
import os, sys, time
import numpy as np, yaml, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova
from dissect.dobot import ARMS, MODES, mode, dash
import goto_corners as GC

d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml"))); CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
res = d["result"]["arms"]; T_rl = np.array(d["result"]["T_right_left"])
MOUNT = {"right": np.array([0, 20.68, 31.85]) * 1e-3, "left": np.array([0, -20.68, 31.85]) * 1e-3}   # flange -> shaft start (CAD a, b)
to_r = {"right": np.eye(4), "left": T_rl}
arms = {}
for arm in ("right", "left"):
    ip = ARMS[arm]; p = nova.get_pose(ip); T = to_r[arm] @ nova.pose_to_T(p)
    j = np.array([float(v) for v in dash(ip, "GetAngle()")[1].split(",")])
    off = np.array(CFG["instrument_cad"]["tip_straight_mm"][arm]) * 1e-3
    arms[arm] = dict(base=to_r[arm][:3, 3], flange=T[:3, 3], mount=(T @ np.r_[MOUNT[arm], 1])[:3], tip=(T @ np.r_[off, 1])[:3],
                     joints=j, mode=mode(ip))
P, Q = np.array(res["right"]["P_m"]), np.array(res["right"]["Q_m"]); c = np.array(res["right"]["centre_m"])
rects = []
for sign in (1, -1):
    Rr, Sr = GC.corners(res["right"], 0.0465, 0.0337, sign); rects.append(np.array([P, Rr, Q, Sr, P]))

# live camera image
img = None
try:
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    from stereo_capture import Grabber, find_by_name
    g = Grabber(find_by_name("EMEET")[0], 1920, 1080); g.start(); time.sleep(2.0); img = g.latest()[0].copy(); g.stop()
except Exception as e:
    print("camera:", e)

fig = plt.figure(figsize=(21, 7.5))
cols = {"right": "tab:red", "left": "tab:blue"}
def draw(ax, i, k, title, zoom=None):
    for arm, a in arms.items():
        pts = np.array([a["base"], a["flange"], a["mount"], a["tip"]]) * 1e3
        ax.plot(pts[:2, i], pts[:2, k], ":", color=cols[arm], lw=1)                          # base -> flange (arm links not modelled)
        ax.plot(pts[1:3, i], pts[1:3, k], "-", color=cols[arm], lw=4, alpha=0.5)              # instrument box offset
        ax.plot(pts[2:, i], pts[2:, k], "-", color=cols[arm], lw=2.5)                         # shaft to the tip
        ax.plot(*pts[0, [i, k]], "s", color=cols[arm], ms=12); ax.plot(*pts[1, [i, k]], "o", color=cols[arm], ms=8)
        ax.plot(*pts[3, [i, k]], "*", color=cols[arm], ms=16, mec="k")
        sing = (abs(a["joints"][4]) < 15) or (abs(a["joints"][2]) < 15)
        ax.annotate(f"{arm} tip" + (" (stretched/singular)" if sing else ""), pts[3, [i, k]], textcoords="offset points",
                    xytext=(8, 8), color=cols[arm], fontsize=10, weight="bold")
        if zoom is None: ax.annotate(f"{arm} base", pts[0, [i, k]], textcoords="offset points", xytext=(8, -14), color=cols[arm])
    for r, ls in zip(rects, ("-", "--")):
        ax.plot(r[:, i] * 1e3, r[:, k] * 1e3, ls, color="green", lw=1.5)
    ax.plot([P[i] * 1e3, Q[i] * 1e3], [P[k] * 1e3, Q[k] * 1e3], "g-", lw=3)
    for name, X in (("P", P), ("Q", Q)): ax.annotate(name, X[[i, k]] * 1e3, color="green", weight="bold", xytext=(4, 4), textcoords="offset points")
    ax.set_title(title); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel(["x", "y", "z"][i] + " [mm] (right base)"); ax.set_ylabel(["x", "y", "z"][k] + " [mm] (right base)")
    if zoom: ax.set_xlim(c[i] * 1e3 - zoom, c[i] * 1e3 + zoom); ax.set_ylim(c[k] * 1e3 - zoom, c[k] * 1e3 + zoom)
draw(fig.add_subplot(1, 3, 1), 0, 1, "TOP VIEW (whole setup)\nsquares = bases, dots = flanges, stars = tips")
draw(fig.add_subplot(1, 3, 2), 0, 1, "TOP VIEW, zoom on the sponge (green: diagonal P-Q,\nsolid/dashed = the two possible rectangles)", zoom=120)
ax = fig.add_subplot(1, 3, 3)
if img is not None: ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set_title("LEFT CAMERA, now")
ax.axis("off")
txt = "   ".join(f"{arm}: mode {a['mode']} {MODES.get(a['mode'], '?')}, J3 {a['joints'][2]:.0f}, J5 {a['joints'][4]:.0f}, tip "
               f"{np.linalg.norm((a['tip'] - c)[:2]) * 1e3:.0f} mm from the sponge centre, {(a['tip'][2] - c[2]) * 1e3:+.0f} mm vs top"
               for arm, a in arms.items())
fig.suptitle(txt, fontsize=11); fig.tight_layout()
out = os.path.join(ROOT, "real", "runs", time.strftime("scene_%Y%m%d_%H%M%S.png")); fig.savefig(out, dpi=80); print(out); print(txt)
