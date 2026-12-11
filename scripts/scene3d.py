"""Live GUI: interactive 3D view of both Nova 2 arms + sponge, and the live left-camera image with the arms overlaid.

    ~/sofa/venv/bin/python scripts/scene3d.py                 # window (3D left, camera right), live, read-only
    ~/sofa/venv/bin/python scripts/scene3d.py --no-camera     # 3D only
    ~/sofa/venv/bin/python scripts/scene3d.py --snapshot out.png   # one off-screen picture (test)
    ~/sofa/venv/bin/python scripts/scene3d.py --dry           # the CUT function plans and checks but NEVER moves the arm

CUT (button or key C): RIGHT-click A, then B on the sponge (camera image or 3D view) -> the plan is checked with the
controller and drawn -> G = GO (moves the RIGHT arm), X = cancel, S or the STOP button = stop now (ResetRobot),
U = lift the knife 20 mm. See dissect/cut_controller.py.

3D panel - mouse: left-drag rotate, wheel zoom, shift+drag pan; r reset view; q quit.
Right-arm base frame, mm. Arm links: Nova 2 URDF FK from the live joints (dissect/nova_fk.py, = GetPose within 0.5 mm).
Instrument: flange -> box offset -> shaft -> tip (CAD FK note, wrist straight). Left arm via right <- left
(calib/diag_corners.yaml). Sponge: the touched corners P, Q (diagonal) + 3rd; 4th = P + Q - 3rd.
Camera panel: left EMEET image; each arm drawn with ITS OWN camera <- base transform (calib/camera_robot.yaml) and the
stereo intrinsics. If the drawing sits on the real arm, the calibration holds; if not, the camera has moved
(re-run scripts/match_camera.py --sign 1, no arm motion needed).
"""
import argparse, os, sys, threading, time
import numpy as np, yaml, cv2
import pyvista as pv
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova_fk
from dissect.nova_urdf import NovaURDF
from dissect import instrument_fk as IFK
from dissect.cut_controller import CutController
from dissect.dobot import ARMS, MODES, mode, dash
import goto_corners as GC

d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml")))
CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
res = d["result"]["arms"]; T_rl = np.array(d["result"]["T_right_left"])
TO_R = {"right": np.eye(4), "left": T_rl}
MOUNT = {"right": np.array([0, 20.68, 31.85]) * 1e-3, "left": np.array([0, -20.68, 31.85]) * 1e-3}
TIP = {a: np.array(CFG["instrument_cad"]["tip_straight_mm"][a]) * 1e-3 for a in ("right", "left")}
COL = {"right": "firebrick", "left": "royalblue"}
BGR = {"right": (40, 40, 220), "left": (220, 110, 40)}
SPONGE_H = 0.030
REC_FPS = 10
NV = NovaURDF()
LINK_MESH = {name: pv.read(f).scale(1000.0, inplace=False) for name, f in NV.meshes.items()}     # STL (m) -> mm
LINK_COL = {"right": "mistyrose", "left": "lavender"}
WRIST = {}                                  # arm -> dissect.davinci.Wrist (right: commanded; left: read only)
PREVIEW = {}                                # arm -> target wrist angles shown as an orange ghost (not moved yet)
WRIST_SIGNS = tuple(CFG["instrument_cad"].get("wrist_signs", [1, 1, 1]))
BOX_LEN = 0.1845                     # flange axis -> end of the instrument drive box (lab docs: 184.5 + 381.5 = 566 mm)
BOX_SIGN = {"right": -1.0, "left": +1.0}   # the shaft runs along -x (right) / +x (left) of the flange (CAD note)
CAM_FILE = os.path.join(ROOT, "calib", "camera_robot.yaml")


def mm(p): return np.asarray(p) * 1e3


# ------------------------------------------------------------------ robot + sponge geometry
def read_arm(arm):
    """Points in the arm's OWN base (m) and in the right base: base origin, joints 1..6, box end (mount), tip."""
    ip = ARMS[arm]
    q = [float(v) for v in dash(ip, "GetAngle()")[1].split(",")]
    frames = nova_fk.joint_frames(q); Tf = frames[-1]
    w = None
    if arm in WRIST:
        try: w = WRIST[arm].angles()[:3]
        except Exception: w = None
    F1, F2, F3, F4 = [Tf @ F for F in IFK.chain(arm, *(w or (0, 0, 0)), signs=WRIST_SIGNS)]
    own = dict(links=[np.zeros(3)] + [F[:3, 3] for F in frames], flange=Tf[:3, 3], mount=F1[:3, 3],
               wrist=F2[:3, 3], clevis=F3[:3, 3], tip=F4[:3, 3], blade_dir=F4[:3, 2])
    T = TO_R[arm]
    to_r = lambda p: (T @ np.r_[p, 1])[:3]
    return dict(q=np.array(q), mode=mode(ip), own=own, wrist_angles=w, blade_dir=T[:3, :3] @ F4[:3, 2],
                links=[to_r(p) for p in own["links"]], flange=to_r(own["flange"]), mount=to_r(own["mount"]),
                wrist=to_r(own["wrist"]), clevis=to_r(own["clevis"]), tip=to_r(own["tip"]))


def ghost_points(arm, a, own=False):
    """Wrist (shaft end), clevis and tip for the PREVIEW angles, on the current flange (None if no preview)."""
    tgt = PREVIEW.get(arm); cur = a.get("wrist_angles")
    if tgt is None or (cur is not None and max(abs(t - c) for t, c in zip(tgt, cur)) < 1.0): return None
    Tf = nova_fk.joint_frames(a["q"])[-1]
    F = [Tf @ X for X in IFK.chain(arm, *tgt, signs=WRIST_SIGNS)]
    T = np.eye(4) if own else TO_R[arm]
    return [(T @ np.r_[X[:3, 3], 1])[:3] for X in F[1:]]


def read_all():
    out = {}
    for arm in ("right", "left"):
        try: out[arm] = read_arm(arm)
        except Exception: out[arm] = None
    return out


def sponge_corners_right():
    """Top corners in the right base (P, 3rd, Q, 4th) if the 3rd corner was touched, else the mirror +1 rectangle."""
    sp = os.path.join(ROOT, "calib", "sponge_top.yaml")          # the current sponge measured by the camera wins
    if os.path.exists(sp): return np.array(yaml.safe_load(open(sp))["top_corners_m"])
    P, Q = np.array(res["right"]["P_m"]), np.array(res["right"]["Q_m"])
    if "third" in d and "right" in d["third"]:
        T = np.array(d["third"]["right"]["tip_base_m"]); return np.array([P, T, Q, P + Q - T])
    Rr, Sr = GC.corners(res["right"], 0.0465, 0.0337, +1); return np.array([P, Rr, Q, Sr])


def sponge_height():
    sp = os.path.join(ROOT, "calib", "sponge_top.yaml")
    return float(yaml.safe_load(open(sp)).get("height_m", SPONGE_H)) if os.path.exists(sp) else SPONGE_H


def sponge_mesh():
    top = sponge_corners_right(); bot = top - [0, 0, sponge_height()]
    faces = np.hstack([[4, 0, 1, 2, 3], [4, 4, 5, 6, 7], [4, 0, 1, 5, 4], [4, 1, 2, 6, 5], [4, 2, 3, 7, 6], [4, 3, 0, 4, 7]])
    return pv.PolyData(mm(np.vstack([top, bot])), faces)


# ------------------------------------------------------------------ camera panel
class CameraPanel:
    def __init__(self):
        from stereo_capture import Grabber, find_by_name
        from dissect.stereo import Stereo
        os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
        self.g = Grabber(find_by_name("EMEET")[0], 1920, 1080); self.g.start()
        st = Stereo(); self.K, self.D = st.K1, st.D1
        self.cal = yaml.safe_load(open(CAM_FILE)) if os.path.exists(CAM_FILE) else None
        self.T_cb = {arm: np.linalg.inv(np.array(self.cal[arm]["T_base_cam"])) for arm in ("right", "left")} if self.cal else {}

    def project(self, arm, pts):
        """Points in the arm's base (m) -> pixels; None for points behind / far outside the camera."""
        P = np.asarray(pts, float).reshape(-1, 3)
        Pc = (self.T_cb[arm] @ np.c_[P, np.ones(len(P))].T).T[:, :3]
        px = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        ok = (Pc[:, 2] > 0.05) & (np.abs(px) < 5000).all(1)
        return [tuple(int(v) for v in p) if o else None for p, o in zip(px, ok)]

    def frame(self, arms):
        img = self.g.latest()[0]
        if img is None: return None
        img = img.copy()
        if not self.cal:
            cv2.putText(img, "no calib/camera_robot.yaml: run scripts/match_camera.py --sign 1", (30, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
            return img
        sc = self.project("right", sponge_corners_right())
        if all(p is not None for p in sc):
            cv2.polylines(img, [np.array(sc, np.int32)], True, (60, 200, 60), 3, cv2.LINE_AA)
        for arm, a in arms.items():
            if a is None: continue
            o = a["own"]; col = BGR[arm]
            chain = self.project(arm, o["links"] + [o["mount"], o["tip"], o["wrist"], o["clevis"]])
            links, mount, tip, wpt, cpt = chain[:7], chain[7], chain[8], chain[9], chain[10]
            for p0, p1 in zip(links[:-1], links[1:]):
                if p0 and p1: cv2.line(img, p0, p1, col, 10, cv2.LINE_AA)
            for p in links:
                if p: cv2.circle(img, p, 12, (210, 210, 210), -1, cv2.LINE_AA)
            if links[-1] and mount: cv2.line(img, links[-1], mount, (90, 90, 90), 12, cv2.LINE_AA)
            if mount and wpt: cv2.line(img, mount, wpt, (230, 230, 230), 4, cv2.LINE_AA)
            if wpt and cpt: cv2.line(img, wpt, cpt, (90, 90, 90), 5, cv2.LINE_AA)
            if cpt and tip: cv2.line(img, cpt, tip, (0, 215, 255) if arm == "right" else (150, 150, 150), 5, cv2.LINE_AA)
            g = ghost_points(arm, a, own=True)
            if g is not None:
                gp = self.project(arm, g)
                for p0, p1 in zip(gp[:-1], gp[1:]):
                    if p0 and p1: cv2.line(img, p0, p1, (0, 140, 255), 4, cv2.LINE_AA)
                if gp[-1]: cv2.circle(img, gp[-1], 10, (0, 140, 255), 3, cv2.LINE_AA); cv2.putText(img, "target", (gp[-1][0] + 14, gp[-1][1] + 30), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 140, 255), 2)
            if tip:
                cv2.circle(img, tip, 9, col, -1, cv2.LINE_AA); cv2.circle(img, tip, 18, col, 3, cv2.LINE_AA)
                cv2.putText(img, f"{arm} tip", (tip[0] + 20, tip[1] - 16), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 0, 0), 5)
                cv2.putText(img, f"{arm} tip", (tip[0] + 20, tip[1] - 16), cv2.FONT_HERSHEY_DUPLEX, 1.1, col, 2)
        cut = getattr(self, "cut", None)
        ar = arms.get("right")
        if cut is not None and ar is not None and ar.get("wrist_angles") is not None:
            Tf = nova_fk.joint_frames(ar["q"])[-1]
            e = cut.edge_dir_now(Tf); t = ar["own"]["tip"]
            pe = self.project("right", [t, t + 0.015 * e])
            if pe[0] and pe[1]:
                cv2.arrowedLine(img, pe[0], pe[1], (255, 255, 0), 3, cv2.LINE_AA, tipLength=0.3)
                cv2.putText(img, "edge", (pe[1][0] + 8, pe[1][1]), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 0), 2)
        if cut is not None:
            pts = [p for p in (cut.A, cut.B) if p is not None]
            if pts:
                px = self.project("right", pts)
                for p, lab in zip(px, "AB"):
                    if p: cv2.circle(img, p, 10, (0, 255, 255), -1, cv2.LINE_AA); cv2.putText(img, lab, (p[0] + 14, p[1] - 14),
                                                                                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 255), 3)
                if len(px) == 2 and all(px): cv2.line(img, px[0], px[1], (0, 255, 255), 3, cv2.LINE_AA)
            if cut.plan:
                path = self.project("right", cut.path_tips())
                for p0, p1 in zip(path[:-1], path[1:]):
                    if p0 and p1: cv2.line(img, p0, p1, (255, 0, 255), 2, cv2.LINE_AA)
                lpath = self.project("right", cut.left_tips()) if cut.left_tips() else []   # left tips: right base
                for p0, p1 in zip(lpath[:-1], lpath[1:]):
                    if p0 and p1: cv2.line(img, p0, p1, (0, 165, 255), 2, cv2.LINE_AA)
                if cut.grasp is not None:
                    g = self.project("right", [cut.grasp["G"]])[0]
                    if g:
                        cv2.circle(img, g, 9, (0, 165, 255), 3, cv2.LINE_AA)
                        cv2.putText(img, "grasp", (g[0] + 12, g[1] + 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 165, 255), 2)
        cv2.putText(img, f"overlay from calib/camera_robot.yaml ({self.cal.get('solved', '?')})", (20, 1060),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return img

    def close(self): self.g.stop()


# ------------------------------------------------------------------ 3D panel
def draw_static(pl):
    pl.add_mesh(sponge_mesh(), color="limegreen", opacity=0.6, name="sponge", show_edges=True)
    P, Q = mm(res["right"]["P_m"]), mm(res["right"]["Q_m"])
    pl.add_point_labels(np.array([P, Q]), ["P", "Q"], font_size=18, text_color="darkgreen", point_size=12,
                        point_color="darkgreen", name="PQ", shape_opacity=0.0)
    c = np.array(res["right"]["centre_m"])
    pl.add_mesh(pv.Plane(center=(470, -300, mm(c)[2] - SPONGE_H * 1e3 - 40), direction=(0, 0, 1), i_size=1400, j_size=900),
                color="lightblue", opacity=0.25, name="table")
    for arm in ("right", "left"):
        T = TO_R[arm]; o = mm(T[:3, 3])
        for k, col in enumerate(("red", "green", "blue")):
            pl.add_mesh(pv.Arrow(start=o, direction=T[:3, k], scale=150), color=col, name=f"{arm}_axis{k}")
        pl.add_point_labels([o + [0, 0, 60]], [f"{arm} base"], font_size=14, text_color=COL[arm], name=f"{arm}_baselabel",
                            shape_opacity=0.0, show_points=False)


_ACTORS = {}


def _mm_matrix(T):
    M = np.array(T, float).copy(); M[:3, 3] *= 1e3; return M


def draw_arms_3d(pl, arms):
    """Nova 2 URDF link meshes (added once, moved with user_matrix), drive box, shaft, tip."""
    lines = []; c = np.array(res["right"]["centre_m"])
    for arm, a in arms.items():
        if a is None:
            lines.append(f"{arm}: read failed"); continue
        Ts = [TO_R[arm] @ T for T in NV.link_poses(a["q"])]
        for name, T in zip(NV.links, Ts):
            key = f"{arm}_{name}"
            if key not in _ACTORS:
                _ACTORS[key] = pl.add_mesh(LINK_MESH[name].copy(), color=LINK_COL[arm], smooth_shading=True,
                                           specular=0.3, name=key, pickable=False)
            _ACTORS[key].user_matrix = _mm_matrix(T)
        Tf = Ts[-1]; sg = BOX_SIGN[arm]; yoff = MOUNT[arm][1]; zoff = MOUNT[arm][2]
        bkey = f"{arm}_drivebox"
        if bkey not in _ACTORS:                       # box in the FLANGE frame (mm), moved with the flange
            box = pv.Box(bounds=(min(0, sg * BOX_LEN * 1e3), max(0, sg * BOX_LEN * 1e3), yoff * 1e3 - 25, yoff * 1e3 + 25,
                                 zoff * 1e3 - 40, zoff * 1e3 + 40))
            _ACTORS[bkey] = pl.add_mesh(box, color="#2b2b2b", smooth_shading=True, name=bkey, pickable=False)
        _ACTORS[bkey].user_matrix = _mm_matrix(Tf)
        box_end = (Tf @ np.r_[sg * BOX_LEN, yoff, zoff, 1])[:3]
        pl.add_mesh(pv.Tube(pointa=mm(box_end), pointb=mm(a["wrist"]), radius=4), color="silver", name=f"{arm}_shaft", pickable=False)
        pl.add_mesh(pv.Tube(pointa=mm(a["wrist"]), pointb=mm(a["clevis"]), radius=4), color="dimgray", name=f"{arm}_clevis", pickable=False)
        pl.add_mesh(pv.Tube(pointa=mm(a["clevis"]), pointb=mm(a["tip"]), radius=2.5), color="gold" if arm == "right" else "slategray",
                    name=f"{arm}_blade", pickable=False)
        pl.add_mesh(pv.Sphere(radius=6, center=mm(a["tip"])), color=COL[arm], name=f"{arm}_tip", pickable=False)
        g = ghost_points(arm, a)
        if g is not None:
            w2, c3, t4 = g
            pl.add_mesh(pv.Tube(pointa=mm(w2), pointb=mm(c3), radius=4.5), color="orange", opacity=0.6, name=f"{arm}_gclevis", pickable=False)
            pl.add_mesh(pv.Tube(pointa=mm(c3), pointb=mm(t4), radius=3.0), color="orange", opacity=0.6, name=f"{arm}_gblade", pickable=False)
            pl.add_mesh(pv.Sphere(radius=5, center=mm(t4)), color="orange", opacity=0.7, name=f"{arm}_gtip", pickable=False)
        else:
            for nm in ("gclevis", "gblade", "gtip"): pl.remove_actor(f"{arm}_{nm}")
        pl.add_point_labels([mm(a["tip"])], [f"{arm} tip"], font_size=14, text_color=COL[arm], name=f"{arm}_tiplabel",
                            shape_opacity=0.0, show_points=False)
        q = a["q"]; warn = []
        if abs(q[4]) < 5: warn.append("J5 ~0: wrist singular")
        if abs(q[2]) < 8: warn.append("J3 ~0: stretched")
        wa = a.get("wrist_angles")
        if wa is not None:
            ang = np.degrees(np.arccos(np.clip(-a["blade_dir"][2], -1, 1)))
            warn.append(f"wrist r/p/y {wa[0]:+.0f}/{wa[1]:+.0f}/{wa[2]:+.0f}, blade {ang:.0f} deg from vertical")
        lines.append(f"{arm}: {MODES.get(a['mode'], a['mode'])} | J {np.round(q, 0).astype(int).tolist()} | tip "
                     f"{np.linalg.norm((a['tip'] - c)[:2]) * 1e3:.0f} mm from sponge centre, {(a['tip'][2] - c[2]) * 1e3:+.0f} mm vs top"
                     + (" | " + ", ".join(warn) if warn else ""))
    pl.add_text("\n".join(lines) + f"\n{time.strftime('%H:%M:%S')}  (live, read-only)", position="upper_left", font_size=10,
                name="status", color="black")


def draw_cut_3d(pl, cut):
    for name in ("cutA", "cutB", "cutline", "cutpath"): pl.remove_actor(name)
    if cut.A is not None: pl.add_mesh(pv.Sphere(radius=2.5, center=mm(cut.A)), color="gold", name="cutA")
    if cut.B is not None: pl.add_mesh(pv.Sphere(radius=2.5, center=mm(cut.B)), color="gold", name="cutB")
    if cut.A is not None and cut.B is not None:
        pl.add_mesh(pv.Tube(pointa=mm(cut.A), pointb=mm(cut.B), radius=1.0), color="gold", name="cutline")
    if cut.plan:
        pts = mm(np.array(cut.path_tips()))
        pl.add_mesh(pv.lines_from_points(pts), color="magenta", line_width=4, name="cutpath")
        lt = cut.left_tips()
        if len(lt) >= 2: pl.add_mesh(pv.lines_from_points(mm(np.array(lt))), color="orange", line_width=4, name="leftpath")
        if cut.grasp is not None: pl.add_mesh(pv.Sphere(radius=2.5, center=mm(cut.grasp["G"])), color="orange", name="grasppt")
    else:
        for nm in ("leftpath", "grasppt"): pl.remove_actor(nm)
    col = {"idle": "black", "pickA": "darkorange", "pickB": "darkorange", "checking": "darkorange", "ready": "green",
           "running": "red", "stopped": "red", "confirm": "darkorange"}.get(cut.state, "black")
    pl.add_text(("DRY RUN (no motion) | " if cut.dry else "") + "CUT: " + cut.msg, position="lower_left", font_size=11,
                color=col, name="cutstatus")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshot"); ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--dry", action="store_true", help="CUT plans and checks but never moves the arm")
    ap.add_argument("--depth", type=float, help="cut depth [mm] (default config/task.yaml)")
    ap.add_argument("--no-wrist", action="store_true", help="do not connect to the da Vinci wrist (CAN)")
    ap.add_argument("--saw-stroke", type=float, default=3.0, help="saw stroke up/down [mm] (0 = one straight cut)")
    ap.add_argument("--saw-step", type=float, default=1.5, help="advance per saw stroke [mm]")
    ap.add_argument("--no-blade-down", action="store_true", help="do not point the blade down before the cut")
    ap.add_argument("--speed-travel", type=int, default=10, help="SpeedFactor %% for approach / lift moves")
    ap.add_argument("--speed-cut", type=int, default=5, help="SpeedFactor %% for plunge + saw")
    ap.add_argument("--record", help="record the GUI window itself to this .mp4 (written when the GUI closes)")
    ap.add_argument("--no-detect", action="store_true", help="do not measure the sponge at start (use the saved one)")
    ap.add_argument("--assist", action="store_true", help="the left gripper also holds the sponge (default: right arm cuts alone)")
    ap.add_argument("--test-point-down", action="store_true", help="test: press POINT DOWN (preview only) before the snapshot")
    ap.add_argument("--test-pick", type=float, nargs=4, metavar=("uA", "vA", "uB", "vB"),
                    help="test: pick A and B at these left-camera pixels (with --snapshot)")
    a = ap.parse_args()
    sponge_fail = None
    if not a.no_detect and not a.snapshot:
        from dissect import sponge_detect
        print("measuring the sponge with the cameras (stereo + SAM 2)...", flush=True)
        try:
            dd = sponge_detect.detect()
            print(f"sponge: {dd['size_mm'][0]:.0f} x {dd['size_mm'][1]:.0f} mm, {dd['height_m'] * 1e3:.0f} mm tall "
                  f"(top rms {dd['rms_mm']:.1f} mm) -> calib/sponge_top.yaml", flush=True)
        except Exception as e:
            sponge_fail = str(e)
            print(f"SPONGE DETECTION FAILED ({e}): CUT is blocked until DETECT SPONGE (D) succeeds", flush=True)
    cam = None if a.no_camera else CameraPanel()
    cut = CutController(depth_mm=a.depth, dry=a.dry, saw_stroke_mm=a.saw_stroke, saw_step_mm=a.saw_step,
                        blade_down=not a.no_blade_down, assist=a.assist, speed_travel=a.speed_travel, speed_cut=a.speed_cut)
    if cam: cam.cut = cut
    if sponge_fail:
        cut.sponge_ok = False
        cut.msg = f"NO SPONGE MEASURED ({sponge_fail}): place the sponge and press DETECT SPONGE (D)"
    if not a.no_wrist:
        from dissect.davinci import Wrist
        for arm in ("right", "left"):                    # right: commanded from the sliders; left: read only
            try: WRIST[arm] = Wrist(arm).start()
            except Exception as e: print(f"{arm} wrist not available: {e}")
    cut.wrist, cut.lwrist, cut.signs = WRIST.get("right"), WRIST.get("left"), WRIST_SIGNS
    pl = pv.Plotter(off_screen=bool(a.snapshot), shape=(1, 1) if cam is None else (1, 2),
                    window_size=(2200 if cam else 1500, 950), title="Nova 2 arms + sponge (live)", border=False)
    pl.subplot(0, 0); pl.set_background("white", all_renderers=False); draw_static(pl)
    sponge_ref = [pl.actors["sponge"]]
    state = {"arms": read_all(), "img_plane": None, "framed": False}
    draw_arms_3d(pl, state["arms"])
    pl.add_text("Mouse: left-drag rotate, wheel zoom, shift+drag pan, r reset view, q quit.\n"
                "Keys: C cut (then right-click A and B), G go, X cancel, S stop, U lift the knife.", position=(20, 300),
                font_size=9, color="dimgray")
    pl.add_axes(viewport=(0.86, 0.04, 1.0, 0.18)); pl.view_vector((-0.35, -1.0, 0.75), viewup=(0, 0, 1)); pl.reset_camera(); pl.camera.zoom(1.15)
    # buttons (3D panel): CUT and STOP
    pl.add_checkbox_button_widget(lambda v: (setattr(cut, "msg", "CUT button pressed"), cut.start_pick()), value=False, position=(20, 140), size=60,
                                  color_on="orange", color_off="orange", background_color="white")
    pl.add_text("CUT", position=(90, 160), font_size=14, color="darkorange", name="cutlabel")
    wstate = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "moving": False, "pending": False, "sliders": {}, "ready": False}

    def go():
        if wstate["moving"]: cut.msg = "GO refused: the wrist is still moving"; return
        cut.go()

    def stop_all():
        cut.stop()
        if "right" in WRIST:
            try: WRIST["right"].stop(); wstate["pending"] = False
            except Exception: pass

    pl.add_checkbox_button_widget(lambda v: go(), value=False, position=(20, 220), size=60,
                                  color_on="limegreen", color_off="limegreen", background_color="white")
    pl.add_text("GO", position=(90, 240), font_size=14, color="green", name="golabel")
    pl.add_checkbox_button_widget(lambda v: stop_all(), value=False, position=(20, 60), size=60,
                                  color_on="red", color_off="red", background_color="white")
    pl.add_text("STOP", position=(90, 80), font_size=14, color="red", name="stoplabel")
    def redetect():
        if cut.state in ("running", "confirm", "checking"): cut.msg = "DETECT refused while a cut is in progress"; return
        def run():
            from dissect import sponge_detect
            cut.msg = "measuring the sponge (stereo + SAM 2)..."
            try:
                if cam: cam.g.stop()
                dd = sponge_detect.detect()
                cut.reload_sponge(); cut.sponge_ok = True; cut.state, cut.A, cut.B, cut.plan = "idle", None, None, None
                state["sponge_dirty"] = True
                cut.msg = (f"sponge measured: {dd['size_mm'][0]:.0f} x {dd['size_mm'][1]:.0f} mm, {dd['height_m'] * 1e3:.0f} mm tall. "
                           "C = new cut")
            except Exception as e:
                cut.msg = f"sponge detection FAILED: {e} (keeping the previous sponge)"
            finally:
                if cam:
                    from stereo_capture import Grabber, find_by_name
                    cam.g = Grabber(find_by_name("EMEET")[0], 1920, 1080); cam.g.start()
        threading.Thread(target=run, daemon=True).start()

    pl.add_checkbox_button_widget(lambda v: redetect(), value=False, position=(20, 620), size=50,
                                  color_on="limegreen", color_off="limegreen", background_color="white")
    pl.add_text("DETECT SPONGE (D)", position=(80, 632), font_size=11, color="darkgreen", name="detlabel")
    for key, fn in (("c", cut.start_pick), ("g", go), ("x", cut.cancel), ("s", stop_all), ("u", cut.lift), ("d", redetect)):
        pl.add_key_event(key, fn)
    # ---- da Vinci wrist (right instrument): sliders + WRIST 0
    if "right" in WRIST:
        r0, p0, y0, _ = WRIST["right"].angles(); wstate.update(roll=r0, pitch=p0, yaw=y0)

        def start_move():
            if not wstate["ready"]: return                   # pyvista calls slider callbacks once at creation: ignore
            if a.dry: cut.msg = "DRY RUN: the wrist is read-only (no --dry to move it)"; return
            if cut.state in ("running", "confirm"): cut.msg = "wrist locked while a cut is in progress"; return
            if wstate["moving"]: wstate["pending"] = True; return
            def run():
                wstate["moving"] = True
                try:
                    while True:
                        wstate["pending"] = False
                        r, p_, y = WRIST["right"].move_to(wstate["roll"], wstate["pitch"], wstate["yaw"], speed=10.0)
                        if not wstate["pending"]: break
                    cut.msg = f"wrist at roll {r:+.0f}, pitch {p_:+.0f}, yaw {y:+.0f} deg (any plan must be re-made: C)"
                    PREVIEW.pop("right", None)
                    if cut.state == "ready": cut.cancel()
                except Exception as e:
                    cut.msg = f"WRIST: {e}"
                finally:
                    wstate["moving"] = False
            threading.Thread(target=run, daemon=True).start()

        def set_preview(msg=None):
            PREVIEW["right"] = (wstate["roll"], wstate["pitch"], wstate["yaw"])
            if msg: cut.msg = msg

        def slider_cb(name):
            def cb(v):
                if not wstate["ready"]: return
                wstate[name] = float(v)
                set_preview(f"wrist target roll {wstate['roll']:+.0f}, pitch {wstate['pitch']:+.0f}, yaw {wstate['yaw']:+.0f} "
                            "(orange ghost) - MOVE WRIST to go there")
            return cb

        def set_sliders():
            for name in ("roll", "pitch", "yaw"): wstate["sliders"][name].GetRepresentation().SetValue(wstate[name])

        def point_down():
            a = state["arms"].get("right")
            if a is None or a.get("wrist_angles") is None: cut.msg = "POINT DOWN: arm/wrist not readable"; return
            Tf = nova_fk.joint_frames(a["q"])[-1]
            ang, resid = IFK.point_down("right", Tf, start=a["wrist_angles"], signs=WRIST_SIGNS, limits=(90, 60, 60), use_roll=False)
            if resid > 2.0:
                ang, resid = IFK.point_down("right", Tf, start=a["wrist_angles"], signs=WRIST_SIGNS, limits=(90, 60, 60), use_roll=True)
            wstate.update(roll=float(ang[0]), pitch=float(ang[1]), yaw=float(ang[2])); set_sliders()
            tip_new = (Tf @ IFK.flange_to_tip("right", *ang, signs=WRIST_SIGNS))[:3, 3]
            c = np.array(res["right"]["centre_m"])
            h = (tip_new[2] - c[2]) * 1e3; over = np.linalg.norm((tip_new - c)[:2]) < 0.06
            warn = f"  WARNING: the tip would be only {h:+.0f} mm vs the sponge top - lift the knife first (U)" if over and h < 5 else ""
            set_preview(f"POINT DOWN: roll {ang[0]:+.0f}, pitch {ang[1]:+.0f}, yaw {ang[2]:+.0f} -> blade {resid:.1f} deg from vertical, "
                        f"tip moves to {h:+.0f} mm vs sponge top. MOVE WRIST to do it.{warn}")
        for k, (name, lim) in enumerate((("roll", 90), ("pitch", 60), ("yaw", 60))):
            wstate["sliders"][name] = pl.add_slider_widget(slider_cb(name), rng=[-lim, lim], value=wstate[name],
                                                           title=f"right wrist {name} [deg]", pointa=(0.62, 0.42 - 0.14 * k),
                                                           pointb=(0.96, 0.42 - 0.14 * k), style="modern", title_height=0.025,
                                                           interaction_event="end", fmt="%.0f")

        def wrist_zero():
            for name in ("roll", "pitch", "yaw"): wstate[name] = 0.0
            set_sliders(); set_preview("wrist target 0/0/0 (straight, orange ghost) - MOVE WRIST to go there")

        def move_wrist():
            if PREVIEW.get("right") is None: cut.msg = "no wrist target: use the sliders or POINT DOWN first"; return
            start_move()
        for k, (label, fn, colr) in enumerate((("WRIST 0 (straight)", wrist_zero, "gold"), ("POINT DOWN", point_down, "mediumpurple"),
                                               ("MOVE WRIST", move_wrist, "dodgerblue"), ("BLADE 90 deg (edge axis)", cut.cycle_edge_axis, "teal"))):
            y = 380 + 60 * k
            pl.add_checkbox_button_widget(lambda v, fn=fn: fn(), value=False, position=(20, y), size=45,
                                          color_on=colr, color_off=colr, background_color="white")
            pl.add_text(label, position=(75, y + 12), font_size=11, color=colr, name=f"wbtn{k}")
        wstate["ready"] = True

    def update_camera():
        if cam is None: return
        f = cam.frame(state["arms"])
        if f is None: return
        small = cv2.cvtColor(cv2.resize(f, (960, 540)), cv2.COLOR_BGR2RGB)
        pl.subplot(0, 1)
        if state["img_plane"] is None:
            pl.set_background("black", all_renderers=False)
            state["img_plane"] = pv.Plane(center=(480, 270, 0), direction=(0, 0, 1), i_size=960, j_size=540)
            pl.add_text("LEFT CAMERA (live) + arms drawn from the calibration", position="upper_left", font_size=10, color="white")
        pl.add_mesh(state["img_plane"], texture=pv.Texture(np.ascontiguousarray(small)), name="camimg", lighting=False, pickable=False)
        if not state["framed"]:
            pl.view_xy(); pl.enable_parallel_projection(); pl.reset_camera(); pl.camera.zoom(1.35); state["framed"] = True
        pl.subplot(0, 0)

    def pick_display(x, y):
        """A right-click at display (x, y): camera panel -> ray onto the sponge top; 3D panel -> point on the sponge."""
        if cut.state not in ("pickA", "pickB"):
            cut.msg = f"right-click ignored: press CUT first (state '{cut.state}')"; return
        ren = pl.iren.interactor.FindPokedRenderer(x, y)
        cut.msg = f"right-click at display ({x}, {y}) in the {'CAMERA' if cam is not None and ren is pl.renderers[1] else '3D'} panel"
        if cam is not None and ren is pl.renderers[1]:
            ren.SetDisplayPoint(x, y, 0); ren.DisplayToWorld(); w = ren.GetWorldPoint()
            wx, wy = w[0] / w[3], w[1] / w[3]
            if 0 <= wx <= 960 and 0 <= wy <= 540:
                cut.picked(cut.pixel_to_surface(wx * 2, (540 - wy) * 2, cam.K, cam.D))
        else:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
            pk = vtkCellPicker(); pk.SetTolerance(0.002); pk.Pick(x, y, 0, ren)
            if pk.GetActor() is sponge_ref[0]: cut.picked(np.array(pk.GetPickPosition()) * 1e-3)
            else: cut.msg = "that click was not on the sponge: right-click on the sponge"

    if a.snapshot is None:
        pl.iren.add_observer("RightButtonPressEvent", lambda *_: pick_display(*pl.iren.get_event_position()))

    if cam: time.sleep(1.5)
    if a.test_point_down and "right" in WRIST:
        state["arms"] = read_all(); point_down(); print("POINT DOWN:", cut.msg)
        pl.subplot(0, 0); draw_arms_3d(pl, state["arms"])
    if a.test_pick and cam:
        cut.start_pick()
        for u, v in ((a.test_pick[0], a.test_pick[1]), (a.test_pick[2], a.test_pick[3])):
            cut.picked(cut.pixel_to_surface(u, v, cam.K, cam.D)); print("pick:", cut.msg)
        t0 = time.time()
        while cut.state == "checking" and time.time() - t0 < 30: time.sleep(0.2)
        print("plan:", cut.msg)
        if cut.plan:
            for st_ in cut.plan: print(f"   {st_['kind']:7s} {st_['what']:34s}" + (f" tip {np.round(st_['tip'] * 1e3, 1)} mm" if st_.get('tip') is not None else ""))
    draw_cut_3d(pl, cut); update_camera()
    if a.snapshot:
        pl.screenshot(a.snapshot); print("saved", a.snapshot)
        if cam: cam.close()
        return
    # remote control (for scripted / recorded runs): one command per line in real/gui_cmd.txt
    #   cut | pick <u> <v> (left-camera pixel) | go | cancel | stop | lift ; status -> real/gui_status.txt
    CMD, STATUS = os.path.join(ROOT, "real", "gui_cmd.txt"), os.path.join(ROOT, "real", "gui_status.txt")
    if os.path.exists(CMD): os.remove(CMD)

    def poll_cmds():
        if os.path.exists(CMD):
            lines = open(CMD).read().splitlines(); os.remove(CMD)
            for ln in lines:
                w = ln.split()
                if not w: continue
                c = w[0].lower()
                if c == "cut": cut.start_pick()
                elif c == "pick" and len(w) == 3 and cam: cut.picked(cut.pixel_to_surface(float(w[1]), float(w[2]), cam.K, cam.D))
                elif c == "go": go()
                elif c == "cancel": cut.cancel()
                elif c == "stop": stop_all()
                elif c == "lift": cut.lift()
                elif c == "detect": redetect()
        try:
            with open(STATUS + ".tmp", "w") as f: f.write(f"{time.time():.1f}\t{cut.state}\t{cut.msg}\n")
            os.replace(STATUS + ".tmp", STATUS)
        except OSError: pass

    import signal
    quit_req = [False]
    signal.signal(signal.SIGTERM, lambda *_: quit_req.__setitem__(0, True))   # kill = clean close (finishes the video)
    signal.signal(signal.SIGINT, lambda *_: quit_req.__setitem__(0, True))
    pl.iren.add_observer("ExitEvent", lambda *_: quit_req.__setitem__(0, True))   # window close button / q
    try:
        pl.render_window.AddObserver("DeleteEvent", lambda *_: quit_req.__setitem__(0, True))
        pl.render_window.AddObserver("ExitEvent", lambda *_: quit_req.__setitem__(0, True))
    except Exception: pass
    pl.add_key_event("q", lambda: quit_req.__setitem__(0, True))
    rec = None
    if a.record:
        os.makedirs(os.path.dirname(os.path.abspath(a.record)) or ".", exist_ok=True)
        rec = dict(out=os.path.abspath(a.record), tmp=os.path.abspath(a.record) + ".avi", w=None, n=0, next=0.0, size=None)
        print(f"recording the GUI to {rec['out']}", flush=True)
    pl.show(interactive_update=True, auto_close=False)
    nxt_arm = nxt_cam = time.time()
    try:
        while True:
            now = time.time()
            if now >= nxt_arm:
                state["arms"] = read_all(); pl.subplot(0, 0); draw_arms_3d(pl, state["arms"]); nxt_arm = now + 1.0 / a.hz
            if cam and now >= nxt_cam:
                pl.subplot(0, 0); draw_cut_3d(pl, cut); update_camera(); nxt_cam = now + 0.25
                poll_cmds()
                if state.get("sponge_dirty"):
                    state["sponge_dirty"] = False; pl.subplot(0, 0)
                    pl.add_mesh(sponge_mesh(), color="limegreen", opacity=0.6, name="sponge", show_edges=True)
                    sponge_ref[0] = pl.actors["sponge"]
            pl.update(30, force_redraw=True)
            if rec is not None and now >= rec["next"]:          # self-recording: the rendered window, not the screen
                try:
                    fr = pl.screenshot(return_img=True)
                    if fr is not None:
                        fr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
                        if rec["w"] is None:
                            h, w = fr.shape[:2]; sc = min(1.0, 1600 / w); rec["size"] = (int(w * sc) // 2 * 2, int(h * sc) // 2 * 2)
                            rec["w"] = cv2.VideoWriter(rec["tmp"], cv2.VideoWriter_fourcc(*"MJPG"), REC_FPS, rec["size"])
                        rec["w"].write(cv2.resize(fr, rec["size"])); rec["n"] += 1
                        rec.setdefault("t0", now); rec["t1"] = now
                except Exception as e:
                    print("recording frame failed:", e, flush=True)
                rec["next"] = now + 1.0 / REC_FPS
            if pl.render_window is None or quit_req[0]: break
    except (AttributeError, RuntimeError):
        import traceback
        if pl.render_window is not None:            # a real error, not the window being closed: show it
            traceback.print_exc(); print("GUI loop error (above); closing", flush=True)
    finally:
        if cut.state == "running": cut.stop()
        if rec is not None and rec["w"] is not None:     # finish the video: H.264 MP4 (small)
            rec["w"].release()
            import subprocess
            fps = (rec["n"] - 1) / max(rec.get("t1", 1) - rec.get("t0", 0), 1e-3) if rec["n"] > 1 else REC_FPS
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-r", f"{fps:.3f}", "-i", rec["tmp"], "-c:v", "libx264", "-preset", "slow", "-crf", "28",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", rec["out"]])
            if os.path.exists(rec["out"]): os.remove(rec["tmp"])
            print(f"recording saved: {rec['out']} ({rec['n']} frames, {fps:.1f} fps real time)", flush=True)
        if cam: cam.close()
        for w in WRIST.values():
            try: w.close()
            except Exception: pass


if __name__ == "__main__":
    main()
