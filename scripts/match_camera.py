"""Camera <-> robot by matching the sponge rectangle: camera corners (SAM 2 + stereo) vs robot corners (diag_corners.py).

    python3 scripts/match_camera.py                       # capture now (arms clear of the sponge), match, save
    python3 scripts/match_camera.py --images <stamp>_A.png  # use a saved pair (A = left, B = right)

Robot side (calib/diag_corners.yaml): each arm touched the diagonal corners P and Q of the sponge top; the other two
corners R, S follow from the rectangle (L x W from the camera fit, or --length/--width) up to a mirror (sign).
Camera side: the 4 top-face corners of the fitted rectangle, in the left-camera frame.
Matching: every labelling of the 4 camera corners (4 cyclic shifts x 2 directions) -> rigid fit (Kabsch) -> lowest rms,
for the GIVEN mirror sign (--sign, the same for both arms: a rectangle matches its own mirror image, so the camera fit
cannot choose it). The 180-degree twin is rejected because it puts the camera under the table. Checks: camera above the sponge; the right <- left
base transform via the camera vs the one from the touches.
Result: calib/camera_robot.yaml (+ an overlay image with P Q R S on the left image). Reads the robot file only.
"""
import argparse, itertools, os, subprocess, sys, time
import numpy as np, cv2, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect.stereo import Stereo, epipolar_error
from dissect import foam, calib
import goto_corners as GC

DIAG = os.path.join(ROOT, "calib", "diag_corners.yaml")
OUT = os.path.join(ROOT, "calib", "camera_robot.yaml")


def capture():
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    from stereo_capture import Grabber, find_by_name
    gs = [Grabber(i, 1920, 1080) for i in find_by_name("EMEET")[:2]]
    for g in gs: g.start()
    time.sleep(2.5); L, R = gs[0].latest()[0].copy(), gs[1].latest()[0].copy()
    for g in gs: g.stop()
    return L, R


def sponge_corners_cam(L, R, st, run):
    lp, rp, mp = (os.path.join(run, f) for f in ("left.png", "right.png", "mask.png"))
    cv2.imwrite(lp, L); cv2.imwrite(rp, R)
    vpy = os.path.join(ROOT, ".venv-seg", "bin", "python")
    r = subprocess.run([vpy, os.path.join(ROOT, "scripts", "segment_foam.py"), "--left", lp, "--right", rp, "--out", mp],
                       capture_output=True, text=True)
    if r.returncode: sys.exit("SAM 2 failed:\n" + r.stderr[-800:])
    fp = foam.estimate(L, R, st, mask=cv2.imread(mp, 0) > 0)
    Lf, Wf, _ = fp.size
    Xf = np.array([[sx * Lf / 2, sy * Wf / 2, 0.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])   # cyclic order
    return fp, Xf @ fp.T_cam_foam[:3, :3].T + fp.T_cam_foam[:3, 3]


def robot_corners(arm_res, L, W, sign):
    """Cyclic order P, R, Q, S (P and Q are diagonal)."""
    Rr, Sr = GC.corners(arm_res, L, W, sign)
    return np.array([arm_res["P_m"], Rr, arm_res["Q_m"], Sr])


def labellings():
    base = [0, 1, 2, 3]
    for shift in range(4):
        for direction in (1, -1):
            yield [base[(shift + direction * k) % 4] for k in range(4)]


def match(Xc, arm_res, L, W, arm, sign_only):
    cands = []
    for sign in (sign_only,):
        Xr = robot_corners(arm_res, L, W, sign)
        for lab in labellings():
            T, res = calib.rigid_fit(Xc[lab], Xr)                       # camera -> base
            cam_in_base = T[:3, 3]
            base_in_cam = np.linalg.inv(T)[:3, 3]
            cands.append(dict(sign=sign, lab=lab, T=T, rms=float(np.sqrt((res ** 2).mean())), res=res,
                              cam_above=bool(cam_in_base[2] > np.mean(Xr[:, 2]) + 0.1), base_x_cam=float(base_in_cam[0])))
    cands.sort(key=lambda c: c["rms"])
    best = cands[0]
    above = [c for c in cands if c["cam_above"]]                               # the 180-degree twin puts the camera
    pick = min(above, key=lambda c: c["rms"]) if above else best                  # under the table: rejected
    return pick, cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images"); ap.add_argument("--length", type=float); ap.add_argument("--width", type=float)
    ap.add_argument("--sign", type=int, choices=[1, -1], required=True,
                    help="which of the two mirror rectangles on the diagonal P-Q is real (from goto_corners.py's check or "
                         "the knife-in-view check); the same for both arms")
    a = ap.parse_args()
    run = os.path.join(ROOT, "real", "runs", time.strftime("match_%Y%m%d_%H%M%S")); os.makedirs(run)
    st = Stereo()
    if a.images:
        L, R = cv2.imread(a.images), cv2.imread(a.images[:-6] + "_B.png")
    else:
        print("capturing (keep both arms out of the camera view of the sponge)...")
        L, R = capture()
    e, n = epipolar_error(st, L, R)
    print(f"stereo calibration check: {e:.2f} px on {n} matches (limit 1.5)")
    if not e <= 1.5:
        sys.exit("stereo calibration not valid: re-fit it first (calibrate_gui.py key C, or scripts/refine_extrinsics.py)")
    fp, Xc = sponge_corners_cam(L, R, st, run)
    Lc, Wc = fp.size[0], fp.size[1]
    Lm, Wm = (a.length * 1e-3 if a.length else Lc), (a.width * 1e-3 if a.width else Wc)
    print(f"camera: sponge top {Lc * 1e3:.1f} x {Wc * 1e3:.1f} mm (rectangle fit), plane rms {fp.plane_rms * 1e3:.2f} mm")
    diag = yaml.safe_load(open(DIAG)); res = diag["result"]["arms"]
    out = dict(stereo_epipolar_px=e, sponge_camera_mm=[Lc * 1e3, Wc * 1e3], size_used_mm=[Lm * 1e3, Wm * 1e3],
               images=run, solved=time.strftime("%Y-%m-%d %H:%M:%S"))
    T_bc = {}
    # candidates per arm: every labelling that fits (a rectangle also fits rotated by 180 deg) with the camera above
    cands = {}
    for arm in ("right", "left"):
        Xr = robot_corners(res[arm], Lm, Wm, a.sign)
        cands[arm] = []
        for lab in labellings():
            T, r = calib.rigid_fit(Xc[lab], Xr)
            rms = float(np.sqrt((r ** 2).mean()))
            if rms < 0.004 and T[2, 3] > np.mean(Xr[:, 2]) + 0.1:
                cands[arm].append(dict(T=T, rms=rms, res=r, base_x_cam=float(np.linalg.inv(T)[0, 3])))
    # pick the pair that (1) agrees with the touch-based right <- left and (2) has the right base on the image's right
    # and the left base on the image's left (the left instrument enters from the image's left side)
    T_rl = np.array(diag["result"]["T_right_left"])
    best = None
    for cr in cands["right"]:
        for cl in cands["left"]:
            Tx = cr["T"] @ np.linalg.inv(cl["T"])
            rot = float(np.degrees(np.arccos(np.clip((np.trace(Tx[:3, :3].T @ T_rl[:3, :3]) - 1) / 2, -1, 1))))
            sides = cr["base_x_cam"] > 0 and cl["base_x_cam"] < 0
            key = (not sides, rot)
            if best is None or key < best[0]: best = (key, cr, cl, rot, sides)
    if best is None or best[3] > 10 or not best[4]:
        sys.exit("no consistent camera <-> robot solution (check the images, the sign, and the touches)")
    for arm, pick in (("right", best[1]), ("left", best[2])):
        T_bc[arm] = pick["T"]
        out[arm] = dict(T_base_cam=pick["T"].tolist(), rms_mm=pick["rms"] * 1e3, residual_mm=(pick["res"] * 1e3).round(2).tolist(),
                        mirror_sign=a.sign, camera_in_base_mm=(pick["T"][:3, 3] * 1e3).round(1).tolist())
        print(f"[{arm:5s}] camera -> base: rms {pick['rms'] * 1e3:.2f} mm (corners {np.round(pick['res'] * 1e3, 1)} mm); "
              f"camera at {np.round(pick['T'][:3, 3] * 1e3, 0)} mm in the {arm} base")
    T_rl_cam = T_bc["right"] @ np.linalg.inv(T_bc["left"])
    # compare where both transforms put a left-arm point at the sponge
    c_l = np.r_[res["left"]["centre_m"], 1.0]
    d_sponge = np.linalg.norm((T_rl_cam @ c_l)[:3] - (T_rl @ c_l)[:3]) * 1e3
    d_rot = np.degrees(np.arccos(np.clip((np.trace(T_rl_cam[:3, :3].T @ T_rl[:3, :3]) - 1) / 2, -1, 1)))
    print(f"check: right <- left via the camera vs via the touches: {d_sponge:.1f} mm at the sponge, {d_rot:.1f} deg")
    out["check_right_left"] = dict(at_sponge_mm=float(d_sponge), rotation_deg=float(d_rot))
    yaml.safe_dump(out, open(OUT, "w"), sort_keys=False, default_flow_style=None)
    # overlay: the robot's corners (right arm) projected into the left image, labelled
    Xr = robot_corners(res["right"], Lm, Wm, out["right"]["mirror_sign"])
    Xc_r = (np.linalg.inv(T_bc["right"]) @ np.c_[Xr, np.ones(4)].T).T[:, :3]
    px = cv2.projectPoints(Xc_r, np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(-1, 2)
    pc = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(-1, 2)
    v = L.copy()
    for p in pc: cv2.circle(v, tuple(int(x) for x in p), 10, (255, 200, 0), 2)                       # camera corners (cyan)
    for p, lab in zip(px, "PRQS"):
        cv2.drawMarker(v, tuple(int(x) for x in p), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)            # robot corners (red)
        cv2.putText(v, lab, (int(p[0]) + 12, int(p[1]) - 12), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(run, "overlay.jpg"), v)
    print(f"saved {OUT}\noverlay (cyan = camera corners, red = robot corners P R Q S): {os.path.join(run, 'overlay.jpg')}")


if __name__ == "__main__":
    main()
