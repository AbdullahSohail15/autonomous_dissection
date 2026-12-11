"""Autonomous straight cut on the REAL rig: stereo -> foam pose -> plan -> (confirm) -> right Nova 2 via ServoP.

    python3 scripts/real_cut.py --dry-run                            # default: SAM 2 mask, corner nearest the right
                                                                     # arm -> opposite corner, 5 mm deep; no robot
    python3 scripts/real_cut.py --dry-run --p0 -15 -6 --p1 15 6     # foam-frame mm; plan + preview only, no robot
    python3 scripts/real_cut.py --dry-run --click                   # click the two points on the camera image
    python3 scripts/real_cut.py --click                              # execute (needs calib/robot.yaml, command server)

Execution needs: arms enabled, `ros2 run nova2_slave_control right_arm_nova2_command_server` (or the teleop
launch) running and NOTHING else publishing to /nova2_right/move_pose_rpy; calib/robot.yaml (pivot, blade,
handeye). Pure position control: no force sensing is used. Every phase waits for ENTER; Ctrl+C or a
robot read error retracts the knife straight up. Keep the emergency stop within reach.
Run under ROS:  source /opt/ros/humble/setup.bash && export ROS_LOCALHOST_ONLY=1
"""
import argparse, os, sys, time, yaml, json, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import foam, nova, ui
from dissect.stereo import Stereo
from dissect.planner import plan_cut, to_world, min_jerk

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--click", action="store_true")
ap.add_argument("--p0", type=float, nargs=2); ap.add_argument("--p1", type=float, nargs=2)
ap.add_argument("--images", help="use a saved pair <stamp>_A.png instead of capturing")
ap.add_argument("--seg", choices=["sam", "dark"], default="sam", help="foam mask: SAM 2 (default) or the dark-top rule")
ap.add_argument("--yes", action="store_true", help="do not wait for ENTER between phases (not recommended)")
a = ap.parse_args()
cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
run = os.path.join(ROOT, "real", "runs", time.strftime("%Y%m%d_%H%M%S")); os.makedirs(run)
log = open(os.path.join(run, "log.txt"), "w")
def say(*m):
    s = " ".join(str(x) for x in m); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- 1. perception ----------
st = Stereo()
if a.images:
    L, R = cv2.imread(a.images), cv2.imread(a.images[:-6] + "_B.png")
else:
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    from stereo_capture import Grabber, find_by_name
    gs = [Grabber(i, 1920, 1080) for i in find_by_name("EMEET")[:2]]
    for g in gs: g.start()
    time.sleep(2.0); L, R = gs[0].latest()[0], gs[1].latest()[0]
    for g in gs: g.stop()
cv2.imwrite(os.path.join(run, "left.png"), L); cv2.imwrite(os.path.join(run, "right.png"), R)
from dissect.stereo import epipolar_error
epi, n_epi = epipolar_error(st, L, R)
say(f"stereo calibration check: epipolar error {epi:.2f} px on {n_epi} matches (valid ~0.5, limit 1.5)")
if not epi <= 1.5:
    sys.exit("ABORT: the stereo cameras have moved relative to each other: re-fit with "
             "scripts/refine_extrinsics.py on fresh pairs (and redo hand-eye if the mount moved)")
mask = None
if a.seg == "sam":
    import subprocess
    vpy = os.path.join(ROOT, ".venv-seg", "bin", "python")
    if not os.path.exists(vpy): sys.exit("no .venv-seg: install it (README) or use --seg dark")
    r = subprocess.run([vpy, os.path.join(ROOT, "scripts", "segment_foam.py"), "--left", os.path.join(run, "left.png"),
                        "--right", os.path.join(run, "right.png"), "--out", os.path.join(run, "mask.png"),
                        "--vis", os.path.join(run, "mask_vis.jpg")], capture_output=True, text=True)
    for line in r.stdout.splitlines(): say("  " + line)
    if r.returncode: say(r.stderr[-1500:]); sys.exit("ABORT: SAM 2 segmentation failed")
    mask = cv2.imread(os.path.join(run, "mask.png"), 0) > 0
fp = foam.estimate(L, R, st, mask=mask)
Lf, Wf, Hf = fp.size
say(f"foam: {Lf*1e3:.1f} x {Wf*1e3:.1f} x {Hf*1e3:.1f} mm, plane rms {fp.plane_rms*1e3:.2f} mm, centre (cam) {np.round(fp.T_cam_foam[:3,3]*1e3,1)} mm")

def outline(z=0.0):
    return np.array([[sx * Lf / 2, sy * Wf / 2, z] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

# ---------- 2. cut points ----------
if a.click:
    v = L.copy(); cv2.polylines(v, [foam.project_foam(outline(), fp, st).astype(np.int32)], True, (0, 0, 255), 2)
    uv = ui.click_points(v, 2, "click cut START then END on the foam top", labels=["start", "end"])
    p0, p1 = foam.pixel_to_foam(uv, fp, st)[:, :2]
elif a.p0 is not None and a.p1 is not None:
    p0, p1 = np.array(a.p0) * 1e-3, np.array(a.p1) * 1e-3
else:
    # corner nearest the right arm's base -> opposite corner (diagonal), inset by the edge margin
    inset = (cfg["cut"]["edge_margin_mm"] + 0.5) * 1e-3
    corners = np.array([[sx * (Lf / 2 - inset), sy * (Wf / 2 - inset)] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    rob_f0 = os.path.join(ROOT, "calib", "robot.yaml")
    rob0 = yaml.safe_load(open(rob_f0)) if os.path.exists(rob_f0) else {}
    if "handeye" in rob0:
        T_bf0 = np.array(rob0["handeye"]["T_base_cam"]) @ fp.T_cam_foam
        cb = np.c_[corners, np.zeros(4), np.ones(4)] @ T_bf0.T
        k = int(np.argmin(np.linalg.norm(cb[:, :2], axis=1)))
        why = "nearest the right arm's base"
    else:
        uvc = foam.project_foam(np.c_[corners, np.zeros(4)], fp, st)
        k = int(np.argmax(uvc[:, 0]))
        why = "no hand-eye yet: right-most in the image (the right arm's side)"
    p0, p1 = corners[k], -corners[k]
    say(f"corner start ({why}): corner {k}, diagonal to the opposite corner")
say(f"cut: start {np.round(p0*1e3,1)} -> end {np.round(p1*1e3,1)} mm (foam frame), length {np.linalg.norm(p1-p0)*1e3:.1f} mm")

# ---------- 3. plan + checks + preview ----------
plan = plan_cut(p0, p1, fp.size, cfg["cut"])
say(f"plan: {plan.t[-1]:.1f} s; phases {plan.phases}; depth {cfg['cut']['depth_mm']} mm, tilt {cfg['cut']['tilt_deg']} deg")
v = L.copy()
cv2.polylines(v, [foam.project_foam(outline(), fp, st).astype(np.int32)], True, (0, 0, 255), 2)
cv2.polylines(v, [foam.project_foam(outline(-Hf), fp, st).astype(np.int32)], True, (0, 200, 255), 1)
cols = [(255, 200, 0), (0, 165, 255), (0, 0, 255), (0, 255, 0)]
for k in range(len(plan.phases)):
    pts = foam.project_foam(plan.tip[plan.phase == k], fp, st).astype(np.int32)
    cv2.polylines(v, [pts], False, cols[k], 3)
surf = foam.project_foam(np.array([[*p0, 0], [*p1, 0]]), fp, st).astype(int)
for p, s in zip(surf, ("start", "end")):
    cv2.circle(v, tuple(p), 8, (255, 255, 255), 2); cv2.putText(v, s, tuple(p + [10, -10]), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.putText(v, "approach(cyan) plunge(orange) cut(red) retract(green)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
cv2.imwrite(os.path.join(run, "preview.jpg"), v)
np.savez(os.path.join(run, "plan_foam.npz"), t=plan.t, tip=plan.tip, rot=plan.rot, phase=plan.phase,
         phases=np.array(plan.phases), T_cam_foam=fp.T_cam_foam, foam_size=fp.size, p0=p0, p1=p1)
say("preview:", os.path.realpath(os.path.join(run, "preview.jpg")))

rob_f = os.path.join(ROOT, "calib", "robot.yaml")
rob = yaml.safe_load(open(rob_f)) if os.path.exists(rob_f) else {}
if not all(k in rob for k in ("handeye", "knife_in_flange")):
    say("calib/robot.yaml has no hand-eye/knife calibration: stopping after the camera-frame plan")
    sys.exit(0 if a.dry_run else 1)
T_bc = np.array(rob["handeye"]["T_base_cam"]); T_fk = np.array(rob["knife_in_flange"]["T"])
T_bf = T_bc @ fp.T_cam_foam
tilt = np.degrees(np.arccos(np.clip(T_bf[2, 2], -1, 1)))
say(f"foam in base: centre {np.round(T_bf[:3,3]*1e3,1)} mm, top normal {tilt:.1f} deg from base +Z")
if tilt > 25: sys.exit("ABORT: foam normal is > 25 deg from base +Z: hand-eye calibration looks wrong")
tip_b, R_b = to_world(plan, T_bf)
T_fk_inv = np.linalg.inv(T_fk)
poses, ref = [], None
for p in tip_b:
    Tk = np.eye(4); Tk[:3, :3] = R_b; Tk[:3, 3] = p
    q = nova.T_to_pose(Tk @ T_fk_inv); q = q if ref is None else nova.unwrap_pose(q, ref); ref = q; poses.append(q)
poses = np.array(poses)
step = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).max()
say(f"flange path: {len(poses)} poses, max step {step:.3f} mm (limit {cfg['safety']['max_step_mm']}), "
    f"z range {poses[:,2].min():.1f}..{poses[:,2].max():.1f} mm")
np.savez(os.path.join(run, "plan_base.npz"), poses=poses, tip_base=tip_b, R_base=R_b, T_base_foam=T_bf, phase=plan.phase)
if step > cfg["safety"]["max_step_mm"]: sys.exit("ABORT: step limit")
if a.dry_run:
    say("dry run: done (nothing sent to the robot)"); sys.exit(0)

# ---------- 4. execute ----------
ip, rate = cfg["real"]["robot_ip"], cfg["cut"]["rate_hz"]
streamer = nova.ServoStreamer(cfg["real"]["pose_topic"])
rec = {"t": [], "cmd": [], "phase": []}
last_cmd = None

def confirm(msg):
    if not a.yes:
        input(f"\n>>> {msg}  [ENTER to go, Ctrl+C to abort] ")

def stream(seq, phase_name):
    """Send poses at `rate` (position only; refuses a jump larger than the step limit)."""
    global last_cmd
    t0 = time.monotonic()
    for i, q in enumerate(seq):
        if last_cmd is not None and np.linalg.norm(np.asarray(q[:3]) - last_cmd[:3]) > cfg["safety"]["max_step_mm"] + 1e-6:
            say(f"ABORT: command jump {np.linalg.norm(np.asarray(q[:3]) - last_cmd[:3]):.2f} mm > step limit"); return False
        streamer.send(q); last_cmd = np.asarray(q, float)
        rec["t"].append(time.monotonic()); rec["cmd"].append(q); rec["phase"].append(phase_name)
        dt = t0 + (i + 1) / rate - time.monotonic()
        if dt > 0: time.sleep(dt)
    return True

def retract():
    if last_cmd is None: return
    up = last_cmd.copy(); up[2] += cfg["cut"]["hover_mm"]
    path = min_jerk(last_cmd[:3] * 1e-3, up[:3] * 1e-3, cfg["cut"]["v_retract_mm_s"] * 1e-3, 1 / rate) * 1e3
    say("retracting straight up", cfg["cut"]["hover_mm"], "mm (base +Z)")
    stream([np.r_[p, last_cmd[3:]] for p in path], "abort-retract")

ok = False
try:
    cur = nova.get_pose(ip); say("robot pose now:", np.round(cur, 2))
    # go to the hover pose: position min-jerk + orientation slerp
    from scipy.spatial.transform import Rotation, Slerp
    T0, T1 = nova.pose_to_T(cur), nova.pose_to_T(poses[0])
    pos = np.vstack([T0[:3, 3], min_jerk(T0[:3, 3], T1[:3, 3], cfg["cut"]["v_travel_mm_s"] * 1e-3, 1 / rate)])
    s = np.linspace(0, 1, len(pos)); sl = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))(s).as_matrix()
    goto, ref = [], cur
    for p, Rm in zip(pos, sl):
        T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = p; q = nova.unwrap_pose(nova.T_to_pose(T), ref); ref = q; goto.append(q)
    goto[-1] = poses[0]
    say(f"move to hover: {np.linalg.norm(T1[:3,3]-T0[:3,3])*1e3:.0f} mm, {len(goto)/rate:.1f} s")
    confirm("move to the hover pose above the cut start")
    last_cmd = cur
    if not stream(goto, "goto"): raise RuntimeError("aborted")
    for k, name in enumerate(plan.phases):
        seg = poses[plan.phase == k]
        confirm(f"phase '{name}': {len(seg)/rate:.1f} s")
        if not stream(seg, name): raise RuntimeError("aborted")
    ok = True; say("cut complete")
except (KeyboardInterrupt, RuntimeError, OSError) as e:
    say("STOP:", repr(e)); retract()
finally:
    np.savez(os.path.join(run, "executed.npz"), **{k: np.array(v) for k, v in rec.items() if k != "phase"},
             phase=np.array(rec["phase"]), ok=ok)
    try: say("robot pose at end:", np.round(nova.get_pose(ip), 2))
    except Exception as e: say("could not read the final pose:", e)
    streamer.close(); say("log:", run)
