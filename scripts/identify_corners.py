"""Identify the touched corners P and Q in the camera by moving the RIGHT arm above them; then camera <-> robot.

    python3 scripts/identify_corners.py --fake     # plan + print every move, send NOTHING to the robot, no cameras
    python3 scripts/identify_corners.py            # ENTER before every move
    python3 scripts/identify_corners.py --yes      # no ENTER prompts (the user asked for the run)

THIS SCRIPT MOVES THE RIGHT ARM (5 % speed, straight MovL + Sync). The left arm does not move. E-stop within reach.
1. reference stereo pair (arms out of view) -> SAM 2 + stereo -> the 4 sponge corners in the camera frame
2. right arm: tip up to 50 mm above the sponge -> above P -> down to 10 mm above P (image) -> up -> same for Q -> stays
   50 mm above Q. The orientation stays as it is at the start (start in the bent-elbow teleop posture, J5 far from 0);
   every move is IK-checked by the controller first and its arrival is confirmed (goto_corners.move_l).
3. image vs reference: the corner with the most changed pixels around it is the visited one -> camera index of P and Q
4. with P and Q fixed, rigid fit camera -> base for both mirror rectangles (the wrong one cannot fit) -> both arms
Result: calib/camera_robot.yaml, images + overlay in real/runs/identify_<time>/
"""
import argparse, os, sys, time
import numpy as np, cv2, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova, calib
from dissect.stereo import Stereo, epipolar_error
from dissect.dobot import ARMS, MODES, dash, mode
import goto_corners as GC
import match_camera as MC

HOVER, LOOK = 0.050, 0.010                  # tip height above the sponge top while moving / while imaging [m]
MIN_LEFT_CLEARANCE = 0.080                   # left tip must stay this far from the knife path [m]


def seg_dist(p, a, b):
    ab = b - a; t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--yes", action="store_true")
    ap.add_argument("--speed", type=int, default=5)
    a = ap.parse_args()
    run = os.path.join(ROOT, "real", "runs", time.strftime("identify_%Y%m%d_%H%M%S")); os.makedirs(run)
    CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
    diag = yaml.safe_load(open(MC.DIAG)); res = diag["result"]["arms"]
    ip = ARMS["right"]; tip_off = np.array(CFG["instrument_cad"]["tip_straight_mm"]["right"]) * 1e-3
    top_z = 0.5 * (res["right"]["P_m"][2] + res["right"]["Q_m"][2])
    rec = {diag[f"round{k}"]["arms"]["right"]["corner"]: diag[f"round{k}"]["arms"]["right"] for k in (1, 2)}

    def confirm(msg):
        print(f"   >>> {msg}")
        if not (a.yes or a.fake): input("       ENTER to move (Ctrl+C = stop) ")

    # ---- safety checks
    if not a.fake:
        for arm in ("right", "left"):
            m = mode(ARMS[arm])
            if m != 5: sys.exit(f"{arm} arm must be enabled and idle (mode 5); it is {m} ({MODES.get(m, '?')})")
    cur = nova.get_pose(ip) if not a.fake else np.array(rec["Q"]["pose"])
    cur_tip = (nova.pose_to_T(cur) @ np.r_[tip_off, 1])[:3]
    hover_z = top_z + HOVER
    plan = []                                                   # (description, flange pose, image tag or None)
    last = cur
    if cur_tip[2] < hover_z:
        plan.append(("lift the knife tip straight up to 50 mm above the sponge",
                     GC.flange_for_tip(np.r_[cur_tip[:2], hover_z], nova.pose_to_T(cur)[:3, :3], tip_off, cur), None))
        last = plan[-1][1]
    path_pts = [np.r_[cur_tip[:2], hover_z]]
    for c in ("P", "Q"):
        R_c = nova.pose_to_T(cur)[:3, :3]          # keep the starting orientation (the recorded ones are near singular)
        tip_c = np.array(rec[c]["tip_base_m"])
        p_hov = GC.flange_for_tip(np.r_[tip_c[:2], hover_z], R_c, tip_off, last)
        p_look = GC.flange_for_tip(np.r_[tip_c[:2], top_z + LOOK], R_c, tip_off, p_hov)
        plan += [(f"move across (50 mm above the sponge) to above corner {c}", p_hov, None),
                 (f"go down to 10 mm above corner {c} (picture)", p_look, c),
                 (f"back up to 50 mm above corner {c}", p_hov, None)]
        last = p_hov; path_pts += [np.r_[tip_c[:2], hover_z], np.r_[tip_c[:2], top_z + LOOK]]
    # rotation changes per move, and the left instrument's distance to the knife path
    prev = cur
    for what, pose, _ in plan:
        rot = np.degrees(np.arccos(np.clip((np.trace(nova.pose_to_T(prev)[:3, :3].T @ nova.pose_to_T(pose)[:3, :3]) - 1) / 2, -1, 1)))
        if rot > 45: sys.exit(f"refusing: '{what}' would turn the tool {rot:.0f} deg (> 45). Move the arm nearer its corner pose first.")
        prev = pose
    if not a.fake:
        T_rl = np.array(diag["result"]["T_right_left"])
        lt = (T_rl @ np.r_[(nova.pose_to_T(nova.get_pose(ARMS["left"])) @ np.r_[np.array(CFG["instrument_cad"]["tip_straight_mm"]["left"]) * 1e-3, 1])[:3], 1])[:3]
        dmin = min(seg_dist(lt, path_pts[i], path_pts[i + 1]) for i in range(len(path_pts) - 1))
        print(f"left gripper tip is {dmin * 1e3:.0f} mm from the knife path (minimum {MIN_LEFT_CLEARANCE * 1e3:.0f})")
        if dmin < MIN_LEFT_CLEARANCE: sys.exit("refusing: the left instrument is too close to the knife path. Move it away first.")
    print("plan:"); [print(f"   {k + 1}. {w}") for k, (w, _, _) in enumerate(plan)]
    if a.fake:
        prev = cur
        for w, pose, _ in plan:
            print(f"   [fake] {w}: MovL({', '.join(f'{v:.2f}' for v in pose)})  ({np.linalg.norm(pose[:3] - prev[:3]):.0f} mm)"); prev = pose
        return

    # ---- reference image + camera corners
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    from stereo_capture import Grabber, find_by_name
    gs = [Grabber(i, 1920, 1080) for i in find_by_name("EMEET")[:2]]
    for g in gs: g.start()
    time.sleep(2.5)
    grab = lambda: (time.sleep(1.0), gs[0].latest()[0].copy(), gs[1].latest()[0].copy())[1:]
    try:
        L0, R0 = grab(); st = Stereo()
        e, _ = epipolar_error(st, L0, R0); print(f"stereo check {e:.2f} px")
        if not e <= 1.5: sys.exit("stereo calibration not valid: re-fit it first")
        fp, Xc = MC.sponge_corners_cam(L0, R0, st, run)
        pc = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(-1, 2)
        print(f"camera: sponge {fp.size[0] * 1e3:.1f} x {fp.size[1] * 1e3:.1f} mm, corners at pixels {np.round(pc).astype(int).tolist()}")
        dash(ip, f"SpeedFactor({a.speed})")
        shots = {}
        for what, pose, tag in plan:
            confirm(what); GC.move_l(ip, pose, False)
            if tag:
                Lk, _ = grab(); shots[tag] = Lk; cv2.imwrite(os.path.join(run, f"at_{tag}.png"), Lk)
        cv2.imwrite(os.path.join(run, "reference.png"), L0)
    finally:
        for g in gs: g.stop()
    print("the knife stays 50 mm above corner Q")

    # ---- which camera corner was visited
    g0 = cv2.GaussianBlur(cv2.cvtColor(L0, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    idx = {}
    for c, img in shots.items():
        diff = cv2.absdiff(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), g0) > 30
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        yy, xx = np.nonzero(diff)
        counts = [int(((xx - p[0]) ** 2 + (yy - p[1]) ** 2 < 60 ** 2).sum()) for p in pc]
        order = np.argsort(counts)[::-1]
        print(f"corner {c}: changed pixels near camera corners {counts}")
        if counts[order[0]] < 50 or counts[order[0]] < 2 * counts[order[1]]:
            sys.exit(f"could not tell which camera corner is {c} (images in {run})")
        idx[c] = int(order[0])
    if (idx["Q"] - idx["P"]) % 4 != 2: sys.exit(f"P (camera corner {idx['P']}) and Q ({idx['Q']}) are not diagonal: check the images in {run}")

    # ---- fit with P, Q fixed: both directions of the other diagonal x both mirror signs
    out = dict(camera_corner_index=idx, images=run, solved=time.strftime("%Y-%m-%d %H:%M:%S"),
               sponge_camera_mm=[fp.size[0] * 1e3, fp.size[1] * 1e3], stereo_epipolar_px=e)
    best_all = {}
    for arm in ("right", "left"):
        best = None
        for sign in (1, -1):
            Xr = MC.robot_corners(res[arm], fp.size[0], fp.size[1], sign)               # P, R, Q, S
            for step in (1, -1):
                lab = [idx["P"], (idx["P"] + step) % 4, idx["Q"], (idx["P"] - step) % 4]
                T, r = calib.rigid_fit(Xc[lab], Xr)
                rms = float(np.sqrt((r ** 2).mean()))
                if best is None or rms < best[0]: best = (rms, sign, lab, T, r)
        best_all[arm] = best
        rms, sign, lab, T, r = best
        out[arm] = dict(T_base_cam=T.tolist(), rms_mm=rms * 1e3, residual_mm=(r * 1e3).round(2).tolist(), mirror_sign=sign,
                        camera_in_base_mm=(T[:3, 3] * 1e3).round(1).tolist())
        print(f"[{arm:5s}] camera -> base: rms {rms * 1e3:.2f} mm, mirror sign {sign:+d}, camera at {np.round(T[:3, 3] * 1e3)} mm")
    if best_all["right"][1] != best_all["left"][1]:
        print("WARNING: the two arms chose different mirror signs - the result is not consistent")
    T_rl_cam = best_all["right"][3] @ np.linalg.inv(best_all["left"][3]); T_rl = np.array(diag["result"]["T_right_left"])
    c_l = np.r_[res["left"]["centre_m"], 1.0]
    out["check_right_left"] = dict(at_sponge_mm=float(np.linalg.norm((T_rl_cam @ c_l)[:3] - (T_rl @ c_l)[:3]) * 1e3),
                                   rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(T_rl_cam[:3, :3].T @ T_rl[:3, :3]) - 1) / 2, -1, 1)))))
    print(f"check right <- left via camera vs touches: {out['check_right_left']['at_sponge_mm']:.1f} mm, {out['check_right_left']['rotation_deg']:.1f} deg")
    yaml.safe_dump(out, open(MC.OUT, "w"), sort_keys=False, default_flow_style=None)
    v = L0.copy()
    for k, p in enumerate(pc):
        name = {idx["P"]: "P", idx["Q"]: "Q"}.get(k, "")
        cv2.circle(v, tuple(int(x) for x in p), 12, (0, 0, 255) if name else (255, 200, 0), 3)
        if name: cv2.putText(v, name, (int(p[0]) + 14, int(p[1]) - 14), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(run, "overlay.jpg"), v)
    print(f"saved {MC.OUT}; images and overlay in {run}")


if __name__ == "__main__":
    main()
