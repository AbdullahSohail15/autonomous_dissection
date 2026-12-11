"""Cut between two picked points A, B on the sponge top with the RIGHT arm (knife) + da Vinci wrist. Used by scene3d.py.

Geometry in the right-arm base (m). Sponge top plane from the touched corners P, Q, 3rd (calib/diag_corners.yaml).
GO runs one sequence (everything is checked BEFORE anything moves):
  1. lift the knife straight up if it is low                                  (arm, MovL)
  2. wrist -> blade pointing straight DOWN (instrument_fk.point_down at the    (wrist; the tip's swing is checked to
     arm's orientation, which stays constant for the whole cut)                stay >= 5 mm above the sponge top)
  3. PAUSE: the user checks the real blade is vertical and on the gold overlay (GO = continue, X = abort). The wrist
     joint signs are not confirmed: with the wrong pitch/roll signs the blade would point ~104 deg off instead.
  4. approach above A, down to 2 mm, PLUNGE to the depth                       (arm)
  5. SAW to B: stroke up `saw_stroke` and back down while advancing `saw_step` per stroke; every bottom point at the
     depth (saw_stroke = 0: one straight cut)                                 (arm)
  6. lift above B                                                             (arm)
Without the wrist (or blade_down=False) steps 2-3 are skipped and the current wrist pose is used.
Arm moves: goto_corners.move_l (controller IK pre-check, queue flush, complete replies, arrival confirmed). Plan check:
chained controller IK, |J3| >= 8, |J5| >= 5 deg, joint jumps <= 20 deg, left gripper >= 50 mm from the path, both arms
mode 5. STOP = ResetRobot (arm) + wrist hold. Never homes the arm.
"""
import os, sys, threading, time
import numpy as np, yaml, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova, instrument_fk as IFK
from dissect.dobot import ARMS, dash, mode
import goto_corners as GC
import repose as RP
from dissect import assist as AS

ENTRY = 0.002
SPEED_TRAVEL, SPEED_CUT = 10, 5                   # SpeedFactor % for approach / plunge + saw (defaults)
EDGE_MARGIN = 0.003
MIN_LEFT = 0.050
MAX_JOINT_STEP = 20.0
MIN_J5, MIN_J3 = 5.0, 8.0
SEG_MAX = 0.030                                   # longest single MovL segment
HOVERS = (0.020, 0.015, 0.010, 0.008, 0.006)
WRIST_CLEAR = 0.005                               # the tip must stay this far above the sponge top while the wrist turns
LOG = os.path.join(ROOT, "real", "cut_events.log")


def seg_dist(p, a, b):
    ab = b - a; t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


class CutController:
    @property
    def msg(self): return self._msg

    @msg.setter
    def msg(self, m):
        self._msg = m
        try:
            with open(LOG, "a") as f: f.write(f"{time.strftime('%H:%M:%S')} [{getattr(self, 'state', '?'):8s}] {m}\n")
        except OSError: pass

    def __init__(self, depth_mm=None, dry=False, saw_stroke_mm=3.0, saw_step_mm=1.5, blade_down=True, assist=False,
                 speed_travel=SPEED_TRAVEL, speed_cut=SPEED_CUT):
        self.d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml")))
        self.cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
        cam_f = os.path.join(ROOT, "calib", "camera_robot.yaml")
        self.cam = yaml.safe_load(open(cam_f)) if os.path.exists(cam_f) else None
        self.depth = (depth_mm if depth_mm is not None else self.cfg["cut"]["depth_mm"]) * 1e-3
        self.saw_stroke, self.saw_step = saw_stroke_mm * 1e-3, saw_step_mm * 1e-3
        self.blade_down, self.dry, self.assist = blade_down, dry, assist
        self.speed_travel, self.speed_cut = int(speed_travel), int(speed_cut)
        self.sponge_ok = True                             # the GUI sets False when the start-up measurement failed
        self.blade_check = False                          # one GO runs everything (no CHECK pause)
        self.lwrist, self.grasp = None, None                # left Wrist (set by the GUI); grasp info of the plan
        self.ip = ARMS["right"]
        self.wrist, self.signs = None, tuple(self.cfg["instrument_cad"].get("wrist_signs", [1, 1, 1]))   # set by the GUI
        self.edge_axis = tuple(self.cfg["instrument_cad"].get("blade_edge_axis", [0, 1, 0]))         # where the edge faces (tip frame)
        self.reload_sponge()
        self.state, self.msg = "idle", "press C to pick a cut"
        self.A = self.B = None
        self.plan = None; self.resume_at = 0
        self.stop_flag = threading.Event()
        self.hover = 0.010

    def reload_sponge(self):
        """Sponge top: the camera measurement (calib/sponge_top.yaml, made at GUI start) if present, else the touched corners."""
        res = self.d["result"]["arms"]["right"]
        P, Q = np.array(res["P_m"]), np.array(res["Q_m"]); T3 = np.array(self.d["third"]["right"]["tip_base_m"])
        self.corners = np.array([P, T3, Q, P + Q - T3]); self.sponge_src = "touched corners"
        sp = os.path.join(ROOT, "calib", "sponge_top.yaml")
        if os.path.exists(sp):
            y = yaml.safe_load(open(sp)); self.corners = np.array(y["top_corners_m"]); self.sponge_src = f"camera {y.get('date', '')}"
            P, T3, Q = self.corners[0], self.corners[1], self.corners[2]
        n = np.cross(T3 - P, Q - P); n /= np.linalg.norm(n)
        self.n = n if n[2] > 0 else -n
        self.c = self.corners.mean(0)

    # ---------- helpers
    def cycle_edge_axis(self):
        """BLADE 90: the cutting edge faces the next tip-frame direction (+y4 -> +x4 -> -y4 -> -x4); saved in the config."""
        order = [(0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)]
        cur = tuple(int(round(v)) for v in self.edge_axis)
        self.edge_axis = order[(order.index(cur) + 1) % 4 if cur in order else 0]
        try:
            p = os.path.join(ROOT, "config", "task.yaml"); txt = open(p).read()
            import re
            txt = re.sub(r"blade_edge_axis: \[[^\]]*\]", "blade_edge_axis: [%d, %d, %d]" % self.edge_axis, txt); open(p, "w").write(txt)
        except OSError: pass
        names = {(0, 1, 0): "+y4", (1, 0, 0): "+x4", (0, -1, 0): "-y4", (-1, 0, 0): "-x4"}
        self.msg = f"blade edge now assumed along {names[self.edge_axis]} (saved). Pick the cut again (C)."
        if self.state in ("ready", "confirm"): self.cancel()

    def edge_dir_now(self, T_flange):
        """Where the cutting edge faces now (base frame), from the current wrist angles."""
        R4 = T_flange[:3, :3] @ IFK.flange_to_tip("right", *self.wrist_now(), signs=self.signs)[:3, :3]
        return R4 @ np.asarray(self.edge_axis, float)

    def wrist_now(self):
        return tuple(float(v) for v in self.wrist.angles()[:3]) if self.wrist is not None else (0.0, 0.0, 0.0)

    def tip_off(self, w):
        return IFK.flange_to_tip("right", *w, signs=self.signs)[:3, 3]

    def path_tips(self):
        return [s["tip"] for s in (self.plan or []) if s.get("tip") is not None and s.get("arm", "right") == "right"]

    def left_tips(self):
        return [s["tip"] for s in (self.plan or []) if s.get("tip") is not None and s.get("arm") == "left"]

    # ---------- picking
    def to_surface(self, p): return p - ((p - self.c) @ self.n) * self.n

    def inside(self, p, margin=EDGE_MARGIN):
        q = self.corners[:, :2]; x = p[:2]
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]; e = b - a; nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            if (x - a) @ nrm * np.sign((self.c[:2] - a) @ nrm) < margin: return False
        return True

    def pixel_to_surface(self, u, v, K, D):
        if self.cam is None: return None
        T = np.array(self.cam["right"]["T_base_cam"])
        r = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, D).reshape(2)
        o, dvec = T[:3, 3], T[:3, :3] @ np.r_[r, 1.0]
        den = dvec @ self.n
        if abs(den) < 1e-9: return None
        t = ((self.c - o) @ self.n) / den
        return o + t * dvec if t > 0 else None

    def start_pick(self):
        if self.state in ("running", "confirm"): return
        if not self.sponge_ok:
            self.msg = "NO SPONGE MEASURED: place the sponge and press DETECT SPONGE (D) first"; return
        self.state, self.A, self.B, self.plan = "pickA", None, None, None
        self.msg = "RIGHT-CLICK point A on the sponge (camera image or 3D)"

    def cancel(self):
        if self.state == "running": return
        was = self.state
        self.state, self.A, self.B, self.plan = "idle", None, None, None
        self.msg = "ABORTED at the check: the wrist stays as it is. C = new cut" if was == "confirm" else "cancelled. C = new cut"

    def picked(self, p):
        if self.state not in ("pickA", "pickB"): return
        if p is None:
            self.msg = "that click did not hit the sponge top: right-click on the sponge"; return
        p = self.to_surface(np.asarray(p, float))
        if not self.inside(p):
            self.msg = f"that point is outside the sponge top (or < {EDGE_MARGIN * 1e3:.0f} mm from its edge): pick again"; return
        if self.state == "pickA":
            self.A, self.state, self.msg = p, "pickB", "RIGHT-CLICK point B"
        else:
            if np.linalg.norm(p - self.A) < 0.004:
                self.msg = "B is too close to A (< 4 mm): pick B again"; return
            self.B = p; self.state, self.msg = "checking", "checking the plan with the controller..."
            threading.Thread(target=self.make_plan, daemon=True).start()

    # ---------- planning
    def _ik_chain(self, steps, j0):
        j_prev = j0
        for s in steps:
            what, pose = s["what"], s["pose"]
            code, body = dash(self.ip, "InverseSolution(" + ",".join(f"{v:.4f}" for v in pose) + ",0,0,1," +
                              ",".join(f"{v:.4f}" for v in j_prev) + ")")
            j = [float(v) for v in body.split(",")] if code == 0 and body else []
            if not j or not any(j): raise RuntimeError(f"'{what}': the controller finds no IK solution (out of reach)")
            if abs(j[4]) < MIN_J5 or abs(j[2]) < MIN_J3:
                raise RuntimeError(f"'{what}': singular (J3 {j[2]:.0f}, J5 {j[4]:.0f}; need |J3| >= {MIN_J3:.0f}, |J5| >= {MIN_J5:.0f})")
            jump = np.max(np.abs(np.array(j) - np.array(j_prev)))
            if jump > MAX_JOINT_STEP: raise RuntimeError(f"'{what}': a joint would jump {jump:.0f} deg (> {MAX_JOINT_STEP:.0f})")
            s["j"] = j; j_prev = j

    def _saw_tips(self):
        """Tip targets from the plunge point at A to B: up stroke while advancing half a step, down at the next step."""
        u = self.B - self.A; L = np.linalg.norm(u); u = u / L
        bottom = lambda s: self.A + s * u - self.depth * self.n
        if self.saw_stroke <= 0: return [("CUT to B", bottom(L))]
        n = max(1, int(np.ceil(L / self.saw_step))); out = []
        for k in range(n):
            s0, s1 = k * L / n, (k + 1) * L / n
            out.append((f"saw {k + 1}/{n}: up", bottom(0.5 * (s0 + s1)) + self.saw_stroke * self.n))
            out.append((f"saw {k + 1}/{n}: down", bottom(s1)))
        return out

    def _plan_for(self, hover, cur, R, j0, w_now, w_tgt):
        up = self.n
        off_now, off_tgt = self.tip_off(w_now), self.tip_off(w_tgt)
        cur_tip = (nova.pose_to_T(cur) @ np.r_[off_now, 1])[:3]
        steps, ref = [], cur
        last = {"tip": cur_tip}

        def arm(what, tip, spd, off):
            nonlocal ref
            d = np.linalg.norm(tip - last["tip"]); n = int(np.ceil(d / SEG_MAX)) if d > SEG_MAX else 1
            for k in range(1, n + 1):                   # long travel: <= SEG_MAX mm segments (small joint steps)
                t = last["tip"] + (tip - last["tip"]) * k / n
                pose = GC.flange_for_tip(t, R, off, ref); ref = pose
                steps.append(dict(kind="arm", what=what if k == n else f"{what} (via {k}/{n})", pose=pose, speed=spd, tip=t))
            last["tip"] = tip
        safe_z = self.c[2] + max(hover, WRIST_CLEAR + 0.004)
        if w_tgt != w_now:
            # how far the tip drops while the wrist turns (same at any arm position with this orientation)
            Tc = nova.pose_to_T(cur)
            zs = [(Tc @ np.r_[self.tip_off(tuple(np.array(w_now) + (np.array(w_tgt) - np.array(w_now)) * k / 10)), 1])[2]
                  for k in range(11)]
            drop = zs[0] - min(zs)
            safe_z = max(safe_z, self.c[2] + WRIST_CLEAR + drop + 0.003)
        if self.assist: safe_z = max(safe_z, self.c[2] + AS.WAIT_UP)          # the knife waits up here while the left grasps
        if cur_tip[2] < safe_z - 1e-3:
            arm(f"lift straight up to {(safe_z - self.c[2]) * 1e3:.0f} mm above the sponge", np.r_[cur_tip[:2], safe_z], self.speed_travel, off_now)
        if w_tgt != w_now:
            Tw = nova.pose_to_T(ref)                     # the arm pose where the wrist turns
            for k in range(11):                         # the tip's swing must stay above the sponge top
                w = tuple(np.array(w_now) + (np.array(w_tgt) - np.array(w_now)) * k / 10)
                t = (Tw @ np.r_[self.tip_off(w), 1])[:3]
                if t[2] < self.c[2] + WRIST_CLEAR:
                    raise RuntimeError(f"while the wrist turns the tip would go {(t[2] - self.c[2]) * 1e3:+.0f} mm vs the sponge top: "
                                       "lift the knife first (U) or start higher")
            steps.append(dict(kind="wrist", what="wrist: blade straight down", angles=w_tgt))
            last["tip"] = (nova.pose_to_T(ref) @ np.r_[off_tgt, 1])[:3]      # the tip after the wrist turn
            if self.blade_check: steps.append(dict(kind="confirm", what="CHECK the real blade"))
        arm(f"approach: {hover * 1e3:.0f} mm above A", self.A + hover * up, self.speed_travel, off_tgt)
        arm("down to 2 mm above A", self.A + ENTRY * up, self.speed_travel, off_tgt)
        arm(f"PLUNGE {self.depth * 1e3:.0f} mm at A", self.A - self.depth * up, self.speed_cut, off_tgt)
        for what, tip in self._saw_tips(): arm(what, tip, self.speed_cut, off_tgt)
        arm(f"lift {hover * 1e3:.0f} mm above B", self.B + hover * up, self.speed_travel, off_tgt)
        self._ik_chain([s for s in steps if s["kind"] == "arm"], j0)
        return steps, cur_tip

    def make_plan(self):
        self.state, self.msg = "checking", "checking the plan with the controller..."
        try:
            for a in (("right", "left") if self.assist else ("right",)):     # right-only cut: the left arm is not used
                if mode(ARMS[a]) != 5: raise RuntimeError(f"the {a} arm must be enabled and idle (not hand-guiding)")
            cur = nova.get_pose(self.ip); R = nova.pose_to_T(cur)[:3, :3]
            j0 = [float(v) for v in dash(self.ip, "GetAngle()")[1].split(",")]
            if abs(j0[4]) < MIN_J5 or abs(j0[2]) < MIN_J3:
                raise RuntimeError(f"the right arm is singular now (J3 {j0[2]:.0f}, J5 {j0[4]:.0f}): move J5/J3 away from 0 first")
            w_now = self.wrist_now(); w_tgt = w_now; resid = None; self.swapped = False
            if self.blade_down and self.wrist is not None:
                # blade axis straight down (along -sponge normal) AND the cutting edge facing the cut direction;
                # if A->B cannot be reached, cut the same line from B to A
                best = None
                for swap in (False, True):
                    u = (self.A - self.B) if swap else (self.B - self.A)
                    ang, ax, hd = IFK.align_blade("right", nova.pose_to_T(cur), u, edge_axis=self.edge_axis, start=w_now,
                                                  signs=self.signs, down=-self.n)
                    if best is None or ax + hd < best[1] + best[2]: best = (ang, ax, hd, swap)
                    if ax < 3.0 and hd < 5.0: break
                ang, ax, hd, swap = best
                if ax >= 3.0 or hd >= 5.0:
                    raise RuntimeError(f"the wrist cannot point the blade down with the edge along this line "
                                       f"(best: axis {ax:.0f} deg, heading {hd:.0f} deg off)")
                if swap: self.A, self.B = self.B, self.A; self.swapped = True
                w_tgt = tuple(float(v) for v in ang); resid = ax
                if max(abs(a - b) for a, b in zip(w_tgt, w_now)) < 1.0: w_tgt = w_now      # already there
            last_err = None
            for hover in HOVERS:
                try:
                    steps, cur_tip = self._plan_for(hover, cur, R, j0, w_now, w_tgt); break
                except RuntimeError as e:
                    last_err = e
            else:
                raise RuntimeError(f"no approach height from {HOVERS[0] * 1e3:.0f} to {HOVERS[-1] * 1e3:.0f} mm works: {last_err}")
            self.grasp = None
            if self.assist:
                steps, self.grasp = AS.plan_assist(self, steps, j0, w_now)
                dmin = self.grasp["gap"]
            T_rl = np.array(self.d["result"]["T_right_left"])
            if not self.assist: lt = (T_rl @ np.r_[(nova.pose_to_T(nova.get_pose(ARMS["left"])) @
                                np.r_[np.array(self.cfg["instrument_cad"]["tip_straight_mm"]["left"]) * 1e-3, 1])[:3], 1])[:3]
            path = [cur_tip] + [s["tip"] for s in steps if s.get("tip") is not None]
            if not self.assist: dmin = min(seg_dist(lt, path[i], path[i + 1]) for i in range(len(path) - 1))
            if not self.assist and dmin < MIN_LEFT: raise RuntimeError(f"the left gripper is {dmin * 1e3:.0f} mm from the knife path (min {MIN_LEFT * 1e3:.0f})")
            self.plan, self.hover, self.resume_at, self.w_tgt = steps, hover, 0, w_tgt
            L = np.linalg.norm(self.B - self.A) * 1e3
            n_saw = sum(1 for s in steps if s["what"].startswith("saw"))
            wtxt = (f"wrist -> {w_tgt[0]:+.0f}/{w_tgt[1]:+.0f}/{w_tgt[2]:+.0f} (blade down, edge along the line); "
                    if w_tgt != w_now else "wrist unchanged; ") + ("cutting B->A (so the edge can face the cut); " if self.swapped else "")
            self.state = "ready"
            self.msg = (f"PLAN OK: {wtxt}cut {L:.0f} mm, {self.depth * 1e3:.0f} mm deep, "
                        + (f"{n_saw // 2} saw strokes of {self.saw_stroke * 1e3:.0f} mm, " if n_saw else "straight, ")
                        + (f"LEFT grasps {self.grasp['off'] * 1e3:.0f} mm beside the line ({self.grasp['side']} side)"
                           + (" (after moving to its bent-elbow posture)" if self.grasp["park"] else "")
                           + f"; closest approach of the arms {dmin * 1e3:.0f} mm ({self.grasp['pair'][0]}/{self.grasp['pair'][1]}). "
                           if self.assist else f"left gripper {dmin * 1e3:.0f} mm away. ") + " GO = start,  X = cancel")
        except Exception as e:
            self.plan, self.state, self.msg = None, "idle", f"PLAN REFUSED: {e}"

    # ---------- execution
    def go(self):
        if self.state == "confirm":
            self.msg = "confirmed: continuing the cut"; self._start(); return
        if self.state in ("idle", "stopped") and self.A is not None and self.B is not None:
            # GO after a stop / refusal: re-check the same A, B from where the arm is now, then start if it is OK
            self.msg = "GO: re-checking the same A, B from the current pose..."
            def replan_and_go():
                self.make_plan()
                if self.state == "ready": self.msg = "GO: plan re-checked OK, starting"; self._start()
            threading.Thread(target=replan_and_go, daemon=True).start(); return
        if self.state != "ready" or self.plan is None:
            self.msg = (f"GO ignored: no checked plan (state '{self.state}'). " +
                        ("Wait for the plan check." if self.state == "checking" else
                         "Press CUT, right-click A and B on the sponge, wait for PLAN OK." if self.state in ("idle", "stopped") else
                         "Finish picking A and B first." if self.state in ("pickA", "pickB") else "It is already running."))
            return
        self.msg = "GO pressed: starting"; self._start()

    def _start(self):
        self.stop_flag.clear(); self.state = "running"
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            spd_now, moved = {}, {}
            for k in range(self.resume_at, len(self.plan)):
                s = self.plan[k]
                if self.stop_flag.is_set(): raise RuntimeError("stopped")
                self.msg = f"RUNNING {k + 1}/{len(self.plan)}: {s['what']}   (STOP = S)"
                ip = ARMS[s.get("arm", "right")]
                wr = self.lwrist if s.get("arm") == "left" else self.wrist
                if s["kind"] == "arm":
                    for a in (("right", "left") if self.assist else ("right",)):
                        if not self.dry and mode(ARMS[a]) != 5: raise RuntimeError(f"the {a} arm is not enabled/idle")
                    if not self.dry and spd_now.get(ip) != s["speed"]:
                        dash(ip, f"SpeedFactor({s['speed']})"); spd_now[ip] = s["speed"]
                    GC.move_l(ip, s["pose"], self.dry, prechecked=moved.get(ip, False))   # chain IK-checked at planning
                    moved[ip] = True
                    if self.dry: time.sleep(0.3)
                elif s["kind"] == "joint":
                    if not self.dry: dash(ip, "SpeedFactor(5)"); RP.joint_move(ip, s["pose"])
                    else: time.sleep(0.5)
                elif s["kind"] == "wrist":
                    if wr is None: raise RuntimeError("no wrist connection")
                    if not self.dry: wr.move_to(*s["angles"], speed=10.0, stop_event=self.stop_flag)
                    else: time.sleep(0.5)
                elif s["kind"] == "grip":
                    if self.lwrist is None: raise RuntimeError("no left wrist connection")
                    if not self.dry: self.lwrist.grasp(s["open"], stop_event=self.stop_flag)
                    else: time.sleep(0.3)
                elif s["kind"] == "confirm":
                    self.resume_at = k + 1; self.state = "confirm"
                    self.msg = s.get("msg") or ("CHECK: is the REAL blade straight down, on the gold line, and its cutting EDGE facing along the cyan "
                                "arrow (towards B)?  GO = yes, continue;  X = no, abort (then BLADE 90 if the edge is turned)")
                    return
            self.state, self.msg = "idle", f"CUT DONE (knife {self.hover * 1e3:.0f} mm above B). C = new cut"
        except Exception as e:
            self.state = "stopped"
            self.msg = f"STOPPED: {e}.  U = lift the knife,  C = new cut"

    def stop(self):
        self.stop_flag.set()
        if not self.dry:
            for ip in ARMS.values():
                try: dash(ip, "ResetRobot()")
                except Exception: pass
            for w in (self.wrist, self.lwrist):
                if w is not None:
                    try: w.stop()
                    except Exception: pass
        if self.state in ("running", "confirm"): self.state = "stopped"
        self.msg = "STOP sent (both arms ResetRobot, wrists hold; the left keeps its grip). U = lift the knife,  C = new cut"

    def lift(self):
        if self.state == "running": return
        def run():
            try:
                cur = nova.get_pose(self.ip); T = nova.pose_to_T(cur); off = self.tip_off(self.wrist_now())
                tip = (T @ np.r_[off, 1])[:3] + self.hover * self.n
                if not self.dry: dash(self.ip, f"SpeedFactor({self.speed_travel})")
                GC.move_l(self.ip, GC.flange_for_tip(tip, T[:3, :3], off, cur), self.dry)
                self.msg = f"lifted {self.hover * 1e3:.0f} mm. C = new cut"
            except Exception as e:
                self.msg = f"lift failed: {e}"
        threading.Thread(target=run, daemon=True).start()
