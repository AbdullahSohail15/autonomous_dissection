"""Step-by-step robot calibration with the live stereo view. The instructions are drawn on the video window.

    python3 scripts/calibrate_gui.py                 # right arm (192.168.5.2)

Move the arm yourself: hand-guiding (scripts/drag_mode.py, or the arm's end button) or scripts/jog.py in another
terminal. This window only READS the arm (GetPose / RobotMode); it never moves, enables or homes it.

Steps (the method of 2026-12-10):
  0 CHECK    camera settings, stereo calibration (epipolar error), robot connection
  1 PIVOT    knife tip on ONE top corner of the sponge from >= 5 tilts -> tip offset in the flange
  2 BLADE    tool vertical, cutting edge facing robot +X               -> blade orientation in the flange
  3 CORNERS  the 4 top corners of the sponge found by SAM 2 + stereo  -> their 3D positions (camera)
  4 TOUCH    touch each sponge corner LIGHTLY with the tip             -> camera -> robot base (rigid fit)
  5 VERIFY   a cross is drawn where the calibration puts the tip: it must sit on the real tip
  6 FOAM     measure the foam once (SAM 2 + stereo)                    -> nominal foam pose in the base frame
Result: calib/robot.yaml for the right arm, calib/robot_left.yaml for the left arm (--arm left)
(+ handeye_reference_<arm>_arm.png next to it, for the per-run camera-mount check).

Keys (in the video window): N next step   B back   R record   U undo   S solve   K skip point
                            F measure foam   Q quit (press twice)    mouse: click points in step 3
"""
import argparse, json, os, subprocess, sys, threading, time
import numpy as np, cv2, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from stereo_capture import Grabber, find_by_name
from dissect.stereo import Stereo, epipolar_error, match_point
from dissect import nova, calib, ui, foam
from dissect.dobot import ARMS, MODES, mode

SCALE = 0.5                       # each camera image is shown at 960 x 540
IMG_H, IMG_W = 540, 960
PANEL = 430                       # instruction panel height below the images
OUT = os.path.join(ROOT, "calib", "robot.yaml")
STEPS = ["CHECK", "PIVOT", "BLADE", "CORNERS", "TOUCH", "VERIFY", "FOAM", "DONE"]
WHITE, YELLOW, GREEN, RED, CYAN, GREY = (255, 255, 255), (0, 220, 255), (60, 220, 60), (60, 60, 255), (255, 220, 0), (170, 170, 170)


# ------------------------------------------------------------------ background readers
class RobotReader(threading.Thread):
    """Polls GetPose and RobotMode (read only)."""
    def __init__(self, ip):
        super().__init__(daemon=True); self.ip = ip
        self.pose, self.mode, self.err, self.t = None, None, "", 0.0
        self.hist = []                     # (time, pose) of the last ~2 s
        self.lock = threading.Lock(); self.running = True

    def run(self):
        k = 0
        while self.running:
            try:
                p = nova.get_pose(self.ip)
                m = mode(self.ip) if k % 4 == 0 else self.mode
                now = time.monotonic()
                with self.lock:
                    self.pose, self.mode, self.err, self.t = p, m, "", now
                    self.hist = [(t, q) for t, q in self.hist if now - t < 2.0] + [(now, p)]
            except Exception as e:
                with self.lock: self.err = f"{type(e).__name__}: {e}"
            k += 1; time.sleep(0.5)        # 2 Hz: leaves the dashboard free for drag_mode.py / jog.py

    def moving(self):
        """True if the flange moved > 0.3 mm or 0.3 deg during the last ~1.5 s (None if unknown)."""
        with self.lock:
            h = [q for t, q in self.hist if time.monotonic() - t < 1.6]
        if len(h) < 3: return None
        P = np.array(h)
        return bool(np.ptp(P[:, :3], axis=0).max() > 0.3 or np.ptp(P[:, 3:], axis=0).max() > 0.3)

    def get(self):
        with self.lock:
            fresh = self.pose is not None and time.monotonic() - self.t < 2.5
            return (self.pose.copy() if fresh else None), self.mode, self.err


class Job:
    """One background computation at a time (depth, stereo check, foam), so the video never freezes."""
    def __init__(self): self.thread, self.result, self.error, self.name = None, None, None, ""

    def start(self, name, fn):
        if self.busy(): return False
        self.name, self.result, self.error = name, None, None
        def wrap():
            try: self.result = fn()
            except Exception as e: self.error = f"{type(e).__name__}: {e}"
        self.thread = threading.Thread(target=wrap, daemon=True); self.thread.start(); return True

    def busy(self): return self.thread is not None and self.thread.is_alive()


def still_pose(ip, n=6, dt=0.1, tol_mm=0.15, tol_deg=0.1):
    """Average n GetPose readings; None if the arm moved while sampling (hand still on it / jogging)."""
    P = []
    for _ in range(n):
        P.append(nova.get_pose(ip)); time.sleep(dt)
    P = np.array(P)
    if np.ptp(P[:, :3], axis=0).max() > tol_mm or np.ptp(P[:, 3:], axis=0).max() > tol_deg:
        return None
    return np.median(P, axis=0)


def rot_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


# ------------------------------------------------------------------ the procedure
class Calib:
    def __init__(self, ip, arm):
        self.ip, self.arm = ip, arm
        self.step = 0; self.msg, self.msg_col = "", WHITE; self.quit_armed = 0.0
        self.st = Stereo()
        self.st_full = Stereo(alpha=1)                    # full-image rectification for clicked points
        self.d = yaml.safe_load(open(OUT)) if os.path.exists(OUT) else {}
        self.check = {}                                   # step 0 results
        self.pivot_poses, self.pivot_sol = [], None       # step 1
        self.blade = None                                 # step 2
        self.freeze, self.freeze_r, self.Prect, self.pts = None, None, None, []   # step 3: frozen pair, clicked points
        self.pending = None                               # step 3: left click waiting for its right click
        self.pivot_target = None                          # step 1: index of the sponge corner to pivot on
        self.touch_k, self.he_sol = 0, None               # step 4
        self.foam_res = None                              # step 6
        self.job = Job()
        if "pivot" in self.d:
            self.pivot_sol = (np.array(self.d["pivot"]["tip_in_flange_m"]), None, np.array(self.d["pivot"]["residual_mm"]) * 1e-3)
        else:                                             # knife/gripper tip from the CAD FK (Omar's note), wrist straight
            cad = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))["instrument_cad"]["tip_straight_mm"][arm]
            self.pivot_sol = (np.array(cad) * 1e-3, None, np.zeros(1))
            self.d["pivot"] = dict(tip_in_flange_m=(np.array(cad) * 1e-3).tolist(), residual_mm=[0.0],
                                   source="CAD FK (Omar's note), da Vinci wrist straight", poses=[])
        if "knife_in_flange" in self.d: self.blade = np.array(self.d["knife_in_flange"]["T"])

    # -- helpers
    def say(self, m, col=WHITE): self.msg, self.msg_col = m, col

    def save(self):
        self.d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S"); self.d["arm"] = self.arm
        yaml.safe_dump(self.d, open(OUT, "w"), sort_keys=False, default_flow_style=None)

    def T_bc(self):
        if self.he_sol is not None: return self.he_sol[0]
        return np.array(self.d["handeye"]["T_base_cam"]) if "handeye" in self.d else None

    def tip_base(self, pose):
        tip = self.pivot_sol[0] if self.pivot_sol is not None else None
        return None if tip is None or pose is None else (nova.pose_to_T(pose) @ np.r_[tip, 1.0])[:3]

    def project(self, P_cam):
        """camera-frame points -> (left px, right px), original image coordinates."""
        P = np.atleast_2d(P_cam)
        l = cv2.projectPoints(P, np.zeros(3), np.zeros(3), self.st.K1, self.st.D1)[0].reshape(-1, 2)
        Pr = P @ self.st.R.T + self.st.T.ravel()
        r = cv2.projectPoints(Pr, np.zeros(3), np.zeros(3), self.st.K2, self.st.D2)[0].reshape(-1, 2)
        return l, r

    # -- step entry
    def enter(self, k, L, R):
        self.step = k; self.say("")
        name = STEPS[k]
        if name == "CHECK":
            def run():
                os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
                time.sleep(1.5)
                return epipolar_error(self.st, L, R)
            self.job.start("stereo check", run)
        if name == "CORNERS":
            self.detect_corners(L, R)

    def freeze_frame(self, L, R):
        self.freeze, self.freeze_r, self.pts = L.copy(), R.copy(), []
        self.Prect = True                                    # point matching needs no precomputation

    # -- actions
    def record(self, pose_now):
        name = STEPS[self.step]
        if name not in ("PIVOT", "BLADE", "TOUCH"):
            return
        p = still_pose(self.ip)
        if p is None:
            self.say("The arm was moving while recording: let go / stop jogging, then press R again", RED); return
        if name == "PIVOT":
            if self.pivot_poses:
                ang = rot_angle(nova.pose_to_T(self.pivot_poses[-1])[:3, :3], nova.pose_to_T(p)[:3, :3])
                if ang < 10:
                    self.say(f"Only {ang:.1f} deg from the last pose: tilt more (>= 15 deg) and record again", RED); return
            self.pivot_poses.append(p); self.pivot_sol = None
            self.say(f"Pivot pose {len(self.pivot_poses)} recorded", GREEN)
        elif name == "BLADE":
            if self.pivot_sol is None:
                self.say("Do step 1 (pivot) first", RED); return
            self.blade = calib.knife_in_flange(nova.pose_to_T(p), self.pivot_sol[0])
            self.d["knife_in_flange"] = dict(T=self.blade.tolist(), taught_pose=p.tolist()); self.save()
            self.say("Blade orientation recorded and saved. Press N", GREEN)
        elif name == "TOUCH":
            ok = [i for i, q in enumerate(self.pts) if q["cam"] is not None]
            if self.touch_k >= len(ok):
                self.say("All points done: press S to solve", YELLOW); return
            i = ok[self.touch_k]
            self.pts[i]["base"] = self.tip_base(p); self.pts[i]["pose"] = p
            self.touch_k += 1; self.he_sol = None
            self.say(f"Point {i + 1} recorded" + ("" if self.touch_k < len(ok) else ": all done, press S to solve"), GREEN)

    def undo(self):
        name = STEPS[self.step]
        if name == "PIVOT" and self.pivot_poses: self.pivot_poses.pop(); self.pivot_sol = None; self.say("Last pivot pose removed")
        elif name == "CORNERS" and self.pts: self.pts.pop(); self.say("Last point removed")
        elif name == "TOUCH" and self.touch_k > 0:
            self.touch_k -= 1
            ok = [i for i, q in enumerate(self.pts) if q["cam"] is not None]
            self.pts[ok[self.touch_k]].pop("base", None); self.he_sol = None; self.say("Last touch removed")

    def skip(self):
        if STEPS[self.step] == "TOUCH":
            ok = [i for i, q in enumerate(self.pts) if q["cam"] is not None]
            if self.touch_k < len(ok):
                self.pts[ok[self.touch_k]]["cam"] = None
                self.say(f"Point {ok[self.touch_k] + 1} skipped (can't reach it)", YELLOW)

    def solve(self):
        name = STEPS[self.step]
        if name == "PIVOT":
            if len(self.pivot_poses) < 5:
                self.say(f"{len(self.pivot_poses)} poses: record at least 5", RED); return
            tip, w, r = calib.pivot([nova.pose_to_T(p) for p in self.pivot_poses])
            self.pivot_sol = (tip, w, r)
            col = GREEN if r.max() < 0.5e-3 else YELLOW if r.max() < 1.5e-3 else RED
            cad = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml"))).get("instrument_cad", {})
            cad_tip = cad.get("tip_straight_mm", {}).get(self.arm)
            cad_txt = ""
            if cad_tip is not None:
                dc = float(np.linalg.norm(tip * 1e3 - np.array(cad_tip)))
                cad_txt = f" | {dc:.1f} mm from the CAD tip {cad_tip}"
                if dc > cad.get("check_tolerance_mm", 10.0):
                    col = RED if col == RED else YELLOW
                    cad_txt += " - CHECK: wrist not straight, other tool, or bad touches?"
            self.say(f"Tip offset {np.round(tip * 1e3, 1)} mm, residual max {r.max() * 1e3:.2f} mm{cad_txt} "
                     + ("- good, press N" if col == GREEN else "- acceptable, N to keep or U/R to improve" if col == YELLOW
                        else "- TOO LARGE: redo the touches (U removes the last)"), col)
            if col != RED:
                self.d["pivot"] = dict(tip_in_flange_m=tip.tolist(), residual_mm=(r * 1e3).round(3).tolist(),
                                       poses=[p.tolist() for p in self.pivot_poses]); self.save()
        elif name == "TOUCH":
            done = [q for q in self.pts if q.get("base") is not None and q["cam"] is not None]
            if len(done) < 4:
                self.say(f"{len(done)} points touched: need at least 4 (6+ better)", RED); return
            Pc = np.array([q["cam"] for q in done]); Pb = np.array([q["base"] for q in done])
            T, res = calib.rigid_fit(Pc, Pb)
            self.he_sol = (T, res)
            rms = float(np.sqrt((res ** 2).mean()) * 1e3)
            col = GREEN if rms < 1.5 else YELLOW if rms < 2.5 else RED
            worst = int(np.argmax(res))
            self.say(f"Camera -> base: rms {rms:.2f} mm, worst {res.max() * 1e3:.2f} mm (point {self.pts.index(done[worst]) + 1}) "
                     + ("- good, press N" if col != RED else "- TOO LARGE: U and re-touch the worst point"), col)
            if col != RED:
                ref = f"handeye_reference_{self.arm}_arm.png"           # left-camera image at hand-eye time
                cv2.imwrite(os.path.join(os.path.dirname(OUT), ref), self.freeze)
                self.d["handeye"] = dict(T_base_cam=T.tolist(), residual_mm=(res * 1e3).round(3).tolist(),
                                         cam_points_m=Pc.tolist(), base_points_m=Pb.tolist(),
                                         pixels=[q["px"] for q in done], reference_image=f"calib/{ref}",
                                         stereo_file="calib/stereo_refined.yaml")
                self.save()

    def click(self, x, y):
        """Step 3: click a feature in the LEFT image, then the same feature in the RIGHT image."""
        if STEPS[self.step] != "CORNERS" or self.freeze is None or not (0 <= y < IMG_H): return
        if x < IMG_W:
            self.pending = np.array([x / SCALE, y / SCALE])
            self.say(f"Point {len(self.pts) + 1}: now click the SAME feature in the RIGHT image", YELLOW); return
        if self.pending is None:
            self.say("Click the feature in the LEFT image first", RED); return
        u, ur = self.pending, np.array([(x - IMG_W) / SCALE, y / SCALE])
        X, pr, info = match_point(self.st_full, self.freeze, self.freeze_r, u, uv_right_hint=ur)
        self.pending = None
        if X is None:
            self.say(f"Point not added: {info}. Click it again (left, then right)", RED); return
        self.pts.append(dict(px=u.tolist(), cam=X.tolist(), px_r=pr.tolist()))
        self.say(f"Point {len(self.pts)} added: {np.round(X * 1e3, 1)} mm from the left camera ({info})", GREEN)

    def foam_pose(self, L, R, tag):
        """SAM 2 mask (if the venv exists) + stereo -> foam pose in the camera frame. Returns (FoamPose, used_sam)."""
        run_dir = os.path.join(os.path.dirname(OUT), tag); os.makedirs(run_dir, exist_ok=True)
        lp, rp = os.path.join(run_dir, "left.png"), os.path.join(run_dir, "right.png")
        cv2.imwrite(lp, L); cv2.imwrite(rp, R)
        vpy = os.path.join(ROOT, ".venv-seg", "bin", "python"); mask = None
        if os.path.exists(vpy):
            r = subprocess.run([vpy, os.path.join(ROOT, "scripts", "segment_foam.py"), "--left", lp, "--right", rp,
                                "--out", os.path.join(run_dir, "mask.png")], capture_output=True, text=True)
            if r.returncode == 0: mask = cv2.imread(os.path.join(run_dir, "mask.png"), 0) > 0
        return foam.estimate(L, R, self.st, mask=mask), mask is not None

    def detect_corners(self, L, R):
        """Step 3: the 4 top corners of the sponge (camera frame) from SAM 2 + stereo, on a frozen pair."""
        self.freeze, self.freeze_r, self.pts, self.pending = L.copy(), R.copy(), [], None
        def run():
            fp, sam = self.foam_pose(self.freeze, self.freeze_r, "corners_reference")
            Lf, Wf, _ = fp.size
            Xf = np.array([[sx * Lf / 2, sy * Wf / 2, 0.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            Xc = Xf @ fp.T_cam_foam[:3, :3].T + fp.T_cam_foam[:3, 3]
            pl, pr = self.project(Xc)
            return fp, sam, [dict(px=a.tolist(), cam=x.tolist(), px_r=b.tolist(), corner=True) for a, b, x in zip(pl, pr, Xc)]
        self.job.start("finding the sponge corners (SAM 2 + stereo)", run)

    def measure_foam(self, L, R):
        if self.T_bc() is None: self.say("Do the hand-eye step first", RED); return
        T_bc = self.T_bc()
        def run():
            fp, sam = self.foam_pose(L, R, "foam_reference")
            return fp, T_bc @ fp.T_cam_foam, sam
        self.job.start("foam measurement (SAM 2 + stereo)", run)

    def refit_stereo(self, grab):
        """Step 0: re-fit the stereo rotation from 3 fresh pairs (scripts/refine_extrinsics.py), reload, re-check."""
        if STEPS[self.step] != "CHECK": return
        def run():
            d = os.path.join(ROOT, "captures", time.strftime("stereo_refit_%Y%m%d_%H%M%S")); os.makedirs(d)
            for k in range(3):
                Lk, Rk = grab(); cv2.imwrite(f"{d}/{k:03d}_A.png", Lk); cv2.imwrite(f"{d}/{k:03d}_B.png", Rk); time.sleep(0.4)
            bak = os.path.join(ROOT, "calib", time.strftime("stereo_refined_%Y%m%d_%H%M%S_before_refit.yaml"))
            import shutil; shutil.copy(os.path.join(ROOT, "calib", "stereo_refined.yaml"), bak)
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "refine_extrinsics.py")] +
                               [f"{d}/{k:03d}_A.png" for k in range(3)], capture_output=True, text=True)
            if r.returncode: raise RuntimeError(r.stderr[-300:])
            self.st, self.st_full = Stereo(), Stereo(alpha=1)
            Lk, Rk = grab()
            return epipolar_error(self.st, Lk, Rk)
        self.job.start("stereo re-fit", run)

    def accept_next(self, L, R):
        name = STEPS[self.step]
        if name == "CHECK":
            e = self.check.get("epi")
            if e is None or not e <= 1.5:
                self.say("Stereo check not passed: press C to re-fit the stereo calibration (takes ~20 s), or wait for the check", RED); return
            pose, m, err = robot.get()
            if pose is None: self.say(f"Robot not readable: {err}", RED); return
        if name == "PIVOT" and self.pivot_sol is None:
            self.say("Press S to solve the pivot first", RED); return
        # BLADE: skippable until the step is redesigned from the CAD frames (a vertical shaft is not reachable)
        if name == "CORNERS":
            n = sum(q["cam"] is not None for q in self.pts)
            if n < 4: self.say(f"{n} corner(s): need all 4 sponge corners (P = detect again)", RED); return
            self.touch_k = 0
        if name == "TOUCH" and self.he_sol is None:
            self.say("Press S to solve first", RED); return
        if name == "FOAM":
            if not isinstance(self.foam_res, tuple): self.say("Press F to measure the foam first", RED); return
            fp, T_bf, sam = self.foam_res
            self.d["foam_nominal"] = dict(T_base_foam=T_bf.tolist(), size_m=list(fp.size), segmentation="sam2" if sam else "dark",
                                          measured=time.strftime("%Y-%m-%d %H:%M:%S")); self.save()
        self.enter(min(self.step + 1, len(STEPS) - 1), L, R)

    # -- drawing
    PIVOT_POSES = ["the tool as it normally sits (no tilt)",
                   "tilt the tool FORWARD ~15 deg (top of the shaft away from you)",
                   "tilt the tool BACK ~15 deg (top of the shaft towards you)",
                   "tilt the tool to the LEFT ~15 deg",
                   "tilt the tool to the RIGHT ~15 deg",
                   "TWIST the tool ~20-30 deg about its own shaft axis",
                   "any NEW combination of tilts (optional extra pose)"]

    def steps_text(self):
        """(goal, [(text, state)], hint) for the current step. state: done / now / todo / info / warn."""
        name = STEPS[self.step]
        pose, m, err = robot.get()
        mv = robot.moving()
        drag = m == 6
        if name == "CHECK":
            e = self.check.get("epi"); busy = self.job.busy()
            items = [("Camera settings applied (focus 410, exposure 7.5 ms, white balance 5500 K)", "done"),
                     ("Stereo calibration valid (must be <= 1.5 px): " + ("checking..." if busy else "-" if e is None else
                      f"{e:.2f} px  {'OK' if e <= 1.5 else 'NOT VALID -> press C to re-fit it (about 20 s)'}"),
                      "now" if busy or e is None else "done" if e <= 1.5 else "warn"),
                     (f"Right arm answers: {'mode ' + str(m) + ' ' + MODES.get(m, '?') if pose is not None else 'NOT READABLE ' + err[:60]}",
                      "done" if pose is not None else "warn"),
                     ("Press N to start the calibration", "now" if pose is not None and e is not None and e <= 1.5 else "todo")]
            return "Check that the cameras and the robot are ready.", items, None
        if name == "PIVOT":
            tip = self.pivot_sol[0] * 1e3
            src = self.d.get("pivot", {}).get("source", "measured")
            items = [(f"Knife tip on the flange: {np.round(tip, 2)} mm  (from {src})", "done"),
                     ("Keep the da Vinci wrist STRAIGHT (roll = pitch = yaw = 0) for the rest of the calibration and the cut.", "info"),
                     ("No pivot needed. Press N.", "now")]
            return "Knife tip position: taken from the instrument CAD model.", items, None
        if name == "BLADE":
            return ("Blade direction - SKIP FOR NOW.", [
                ("This step asked for a vertical shaft, which this 0.6 m side-mounted instrument probably cannot reach.", "warn"),
                ("It will be redone from the instrument CAD frames (Omar's FK note). Nothing to do here.", "info"),
                ("Press N to go on.", "now")], None)
        if name == "CORNERS":
            busy = self.job.busy() and self.job.name.startswith("finding")
            items = [("Move the knife and the other arm out of the camera view of the sponge (the images are frozen when it detects).",
                      "done" if self.pts else "now"),
                     ("The sponge is found automatically (SAM 2 + stereo); its 4 TOP corners are marked 1-4 in BOTH images.",
                      "now" if busy else "done" if self.pts else "todo"),
                     ("Check that each number sits on a top corner of the sponge in both images.", "now" if self.pts else "todo"),
                     ("Wrong or missing? press P to detect again (move things out of the view first).", "info"),
                     ("Press N when all 4 corners look right.", "now" if len(self.pts) >= 4 else "todo")]
            return "Find the 4 top corners of the sponge in the camera images (their 3D position in the camera frame).", items, None
        if name == "TOUCH":
            ok = [i for i, q in enumerate(self.pts) if q["cam"] is not None]
            items = [("Hand-guiding ON (drag_mode.py). The YELLOW circle is the corner to touch now. Do not move the sponge!", "info")]
            if self.touch_k < len(ok):
                items += [(f"Touch corner {ok[self.touch_k] + 1}: BLADE TIP exactly on that top corner, LIGHTLY (no denting) -> hands OFF -> wait for 'ARM STILL' -> press R", "now"),
                          ("Cannot reach it? press K to skip it.   U = undo the last touch.", "info")]
            items.append((f"{self.touch_k} of {len(ok)} touched.  When all are done (at least 4) press S to compute camera -> robot",
                          "now" if self.touch_k >= len(ok) else "todo"))
            if self.he_sol is not None:
                items.append((f"Solved: rms {np.sqrt((self.he_sol[1] ** 2).mean()) * 1e3:.2f} mm.  Press N.", "done"))
            hint = None if pose is None else (("ARM MOVING - hold still / let go" if mv else "ARM STILL - you can press R"), RED if mv else GREEN)
            return "Touch each sponge corner with the knife tip (its 3D position in the robot frame).", items, hint
        if name == "VERIFY":
            return "Check the calibration by eye.", [
                ("Move the knife around ABOVE the fixture and the foam (do not touch the foam).", "now"),
                ("The CYAN cross (both images) is where the calibration puts the tip.", "info"),
                ("It must sit ON the real blade tip within ~1-2 mm everywhere. If not: B goes back to redo a step.", "info"),
                ("Press N when it looks right.", "todo")], None
        if name == "FOAM":
            have = isinstance(self.foam_res, tuple)
            return "Store the foam's normal position (every cut is checked against it).", [
                ("Move the knife and the other arm out of the camera view of the foam.", "done" if have else "now"),
                ("Press F to measure the foam (SAM 2 + stereo, a few seconds).", "done" if have else "now"),
                ("Check the green outline sits on the foam top, then press N to save.", "now" if have else "todo")], None
        return "Calibration complete: calib/robot.yaml", [
            ("Next: python3 scripts/real_cut.py --dry-run   (check the preview and the robot-frame numbers)", "info"),
            ("Press Q twice to quit.", "now")], None

    def draw(self, L, R):
        name = STEPS[self.step]
        if name == "CORNERS" and self.freeze is not None:
            L, R = self.freeze, self.freeze_r
        lv = cv2.resize(L, (IMG_W, IMG_H)); rv = cv2.resize(R, (IMG_W, IMG_H))
        pose, m, err = robot.get()
        if name in ("CORNERS", "TOUCH", "VERIFY"):
            ok = [i for i, q in enumerate(self.pts) if q["cam"] is not None]
            for i, q in enumerate(self.pts):
                x, y = int(q["px"][0] * SCALE), int(q["px"][1] * SCALE)
                col = RED if q["cam"] is None else GREEN if q.get("base") is not None else \
                    YELLOW if name == "TOUCH" and self.touch_k < len(ok) and ok[self.touch_k] == i else CYAN
                big = col == YELLOW
                cv2.circle(lv, (x, y), 14 if big else 9, col, 3 if big else 2)
                cv2.putText(lv, str(i + 1), (x + 12, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.7, col, 2)
                if q.get("px_r") is not None:
                    xr, yr = int(q["px_r"][0] * SCALE), int(q["px_r"][1] * SCALE)
                    cv2.circle(rv, (xr, yr), 14 if big else 9, col, 3 if big else 2)
                    cv2.putText(rv, str(i + 1), (xr + 12, yr - 10), cv2.FONT_HERSHEY_DUPLEX, 0.7, col, 2)
        if name == "PIVOT" and self.pts and self.pivot_target is not None:
            pulse = 16 + int(4 * np.sin(time.time() * 6))
            for i, q in enumerate(self.pts):
                for img, key in ((lv, "px"), (rv, "px_r")):
                    c = (int(q[key][0] * SCALE), int(q[key][1] * SCALE))
                    if i == self.pivot_target:
                        cv2.circle(img, c, pulse, YELLOW, 3); cv2.drawMarker(img, c, YELLOW, cv2.MARKER_CROSS, 12, 2)
                        lab = "PIVOT POINT - touch here"
                        cv2.putText(img, lab, (c[0] + 22, c[1] + 6), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 4)
                        cv2.putText(img, lab, (c[0] + 22, c[1] + 6), cv2.FONT_HERSHEY_DUPLEX, 0.7, YELLOW, 2)
                    else:
                        cv2.circle(img, c, 6, GREY, 1)
        if name == "CORNERS" and self.pending is not None:
            cv2.drawMarker(lv, (int(self.pending[0] * SCALE), int(self.pending[1] * SCALE)), YELLOW, cv2.MARKER_TILTED_CROSS, 22, 3)
        T_bc = self.T_bc(); tb = self.tip_base(pose)
        if T_bc is not None and tb is not None and name in ("TOUCH", "VERIFY", "FOAM", "DONE"):
            Pc = np.linalg.inv(T_bc) @ np.r_[tb, 1.0]
            pl, pr = self.project(Pc[:3])
            for img, p in ((lv, pl[0]), (rv, pr[0])):
                c = (int(p[0] * SCALE), int(p[1] * SCALE))
                cv2.drawMarker(img, c, CYAN, cv2.MARKER_CROSS, 30, 2); cv2.circle(img, c, 3, CYAN, -1)
        if name == "FOAM" and isinstance(self.foam_res, tuple):
            fp = self.foam_res[0]; Lf, Wf, Hf = fp.size
            box = np.array([[sx * Lf / 2, sy * Wf / 2, 0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            cv2.polylines(lv, [(foam.project_foam(box, fp, self.st) * SCALE).astype(np.int32)], True, GREEN, 2)
        canvas = np.zeros((IMG_H + PANEL, 2 * IMG_W, 3), np.uint8)
        canvas[:IMG_H, :IMG_W] = lv; canvas[:IMG_H, IMG_W:] = rv
        for x0, lab in ((10, "LEFT camera"), (IMG_W + 10, "RIGHT camera")):
            cv2.putText(canvas, lab, (x0, 28), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(canvas, lab, (x0, 28), cv2.FONT_HERSHEY_DUPLEX, 0.75, WHITE, 1)
        # --- step bar
        y0 = IMG_H; cv2.rectangle(canvas, (0, y0), (2 * IMG_W, y0 + 44), (45, 45, 45), -1)
        x = 12
        for i, sname in enumerate(STEPS):
            col = GREEN if i < self.step else YELLOW if i == self.step else GREY
            txt = f"{i} {sname}"; cv2.putText(canvas, txt, (x, y0 + 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, col, 2 if i == self.step else 1)
            x += 26 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0][0] + 18
        # --- goal + checklist
        goal, items, hint = self.steps_text()
        y = y0 + 80
        cv2.putText(canvas, f"STEP {self.step}: {goal}", (14, y), cv2.FONT_HERSHEY_DUPLEX, 0.82, YELLOW, 2, cv2.LINE_AA)
        y += 38
        for text, state in items:
            mark, col = {"done": ("[OK]", GREEN), "now": (" >> ", YELLOW), "todo": ("    ", GREY),
                         "info": ("  - ", WHITE), "warn": (" !! ", RED)}[state]
            cv2.putText(canvas, mark, (14, y), cv2.FONT_HERSHEY_DUPLEX, 0.62, col, 2, cv2.LINE_AA)
            cv2.putText(canvas, text[:150], (74, y), cv2.FONT_HERSHEY_DUPLEX, 0.62, col if state != "info" else WHITE,
                        2 if state == "now" else 1, cv2.LINE_AA)
            y += 31
        # --- live line, message, keys
        yb = IMG_H + PANEL - 72
        if hint and hint[0]:
            cv2.putText(canvas, hint[0], (14, yb - 34), cv2.FONT_HERSHEY_DUPLEX, 0.75, hint[1], 2, cv2.LINE_AA)
        rtxt = (f"{self.arm} arm: {MODES.get(m, m)}   flange {np.round(pose[:3], 1)} mm" if pose is not None
                else f"{self.arm} arm {self.ip}: NOT READABLE {err[:70]}")
        if tb is not None: rtxt += f"   knife tip (robot frame) {np.round(tb * 1e3, 1)} mm"
        cv2.putText(canvas, rtxt, (14, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN if pose is not None else RED, 1, cv2.LINE_AA)
        if self.job.busy():
            cv2.putText(canvas, f"working: {self.job.name}...", (14, yb + 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, YELLOW, 1)
        elif self.msg:
            cv2.putText(canvas, self.msg[:150], (14, yb + 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, self.msg_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, "KEYS:  N next  B back  R record  U undo  S solve  K skip  T pivot corner  P find sponge  C re-fit stereo  F foam  Q quit (x2)",
                    (14, IMG_H + PANEL - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1, cv2.LINE_AA)
        return canvas

    def collect_job(self):
        j = self.job
        if j.busy() or (j.result is None and j.error is None): return
        res, er, name = j.result, j.error, j.name
        j.result, j.error = None, None
        if er:
            self.say(f"{name} failed: {er}", RED); return
        if name in ("stereo check", "stereo re-fit"):
            self.check["epi"] = res[0]
            if name == "stereo re-fit":
                self.say(f"Stereo re-fitted: now {res[0]:.2f} px" + (" - press N" if res[0] <= 1.5 else " - still too high: tell Claude"),
                         GREEN if res[0] <= 1.5 else RED)
        elif name.startswith("finding the sponge corners"):
            fp, sam, pts = res; self.pts = pts; self.corner_fp = fp
            if self.pivot_target is None:
                side = -1 if self.arm == "left" else 1        # right arm enters from the image's right side
                self.pivot_target = int(np.argmax([side * q["px"][0] + q["px"][1] for q in pts]))
            if STEPS[self.step] == "PIVOT":
                self.say(f"Sponge found: the YELLOW target is the pivot point (corner {self.pivot_target + 1}). "
                         "T = use another corner", GREEN)
            else:
                self.say(f"Sponge found ({'SAM 2' if sam else 'dark-top rule'}): top {fp.size[0] * 1e3:.1f} x {fp.size[1] * 1e3:.1f} mm, "
                         f"{fp.size[2] * 1e3:.1f} mm high. Check the 4 numbered corners, then press N", GREEN)
        elif name.startswith("foam"):
            fp, T_bf, sam = res; self.foam_res = res
            yaw = np.degrees(np.arctan2(T_bf[1, 0], T_bf[0, 0]))
            self.say(f"Foam ({'SAM 2' if sam else 'dark-top rule'}): {np.round(np.array(fp.size) * 1e3, 1)} mm, centre "
                     f"{np.round(T_bf[:3, 3] * 1e3, 1)} mm (base), yaw {yaw:.1f} deg. N saves it as nominal", GREEN)


robot = None


def main():
    global robot
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["right", "left"], default="right")
    a = ap.parse_args(); ip = ARMS[a.arm]
    global OUT
    if a.arm == "left":                       # each arm has its own file: the right arm's (robot.yaml) is never overwritten
        OUT = os.path.join(ROOT, "calib", "robot_left.yaml")
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    idx = find_by_name("EMEET")
    if len(idx) < 2: sys.exit("stereo cameras not found")
    gl, gr = Grabber(idx[0], 1920, 1080), Grabber(idx[1], 1920, 1080)       # idx[0] = left (usb 80:14.0-12.2)
    gl.start(); gr.start()
    robot = RobotReader(ip); robot.start()
    t0 = time.time()
    while (gl.latest()[0] is None or gr.latest()[0] is None) and time.time() - t0 < 5: time.sleep(0.05)
    c = Calib(ip, a.arm)
    win = "calibration (instructions at the bottom)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 2 * IMG_W, IMG_H + PANEL)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: c.click(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    L, R = gl.latest()[0], gr.latest()[0]
    c.enter(0, L, R)
    try:
        while True:
            L, R = gl.latest()[0], gr.latest()[0]
            c.collect_job()
            cv2.imshow(win, c.draw(L, R))
            k = cv2.waitKey(30) & 0xFF
            if k == 255: continue
            ch = chr(k).lower()
            if ch == "q" or k == 27:
                if time.time() - c.quit_armed < 2: break
                c.quit_armed = time.time(); c.say("Press Q again to quit (results so far are saved)", YELLOW)
            elif ch == "n": c.accept_next(L, R)
            elif ch == "b": c.enter(max(0, c.step - 1), L, R)
            elif ch == "r": threading.Thread(target=c.record, args=(None,), daemon=True).start(); c.say("recording (hold still)...", YELLOW)
            elif ch == "u": c.undo()
            elif ch == "s": c.solve()
            elif ch == "k": c.skip()
            elif ch == "c": c.refit_stereo(lambda: (gl.latest()[0].copy(), gr.latest()[0].copy()))
            elif ch == "f" and STEPS[c.step] == "FOAM": c.measure_foam(L, R)
            elif ch == "p" and STEPS[c.step] in ("CORNERS", "PIVOT"): c.detect_corners(L, R)
            elif ch == "t" and STEPS[c.step] == "PIVOT" and c.pts:
                if c.pivot_poses: c.say("Poses already recorded on this corner: U them all first to change the corner", RED)
                else: c.pivot_target = (c.pivot_target + 1) % len(c.pts); c.say(f"Pivot point: corner {c.pivot_target + 1}", YELLOW)
    finally:
        robot.running = False; gl.stop(); gr.stop(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
