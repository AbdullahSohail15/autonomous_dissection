"""Robot calibration for the real rig, writes calib/robot.yaml. The robot is moved BY YOU (DobotStudio jog
or hand-guiding); this script only reads poses (dashboard GetPose) and the cameras. Right arm by default.

  1. pivot   : touch ONE fixed point with the knife tip from >= 5 clearly different orientations.
               -> knife tip in the flange frame (+ checks the Euler convention: residual should be < ~0.5 mm)
  2. blade   : hold the knife with its tool axis vertical (tip down) and the cutting edge pointing
               along the robot base +X; press ENTER. -> knife orientation in the flange frame
  3. handeye : click >= 6 well-spread fixture points (screw heads, bar holes) in the camera image, then
               touch each with the tip. -> camera pose in the robot base frame

    python3 scripts/real_calibrate.py pivot
    python3 scripts/real_calibrate.py blade
    python3 scripts/real_calibrate.py handeye --n 6
"""
import argparse, os, sys, time, yaml, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect import nova, calib, ui
from dissect.stereo import Stereo
OUT = os.path.join(ROOT, "calib", "robot.yaml")
cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))

def load():
    return yaml.safe_load(open(OUT)) if os.path.exists(OUT) else {}

def save(d):
    d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    yaml.safe_dump(d, open(OUT, "w"), sort_keys=False, default_flow_style=None); print("wrote", OUT)

def read_pose(ip, prompt):
    input(prompt + " [ENTER] ")
    p = nova.get_pose(ip); print("   pose", np.round(p, 2)); return p

ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["pivot", "blade", "handeye"])
ap.add_argument("--record", action="store_true", help="pivot: read ONE pose now and append it (no prompts)")
ap.add_argument("--solve", action="store_true", help="pivot: solve from the recorded poses")
ap.add_argument("--reset", action="store_true", help="pivot/handeye: forget the recorded poses")
ap.add_argument("--pick", action="store_true", help="handeye: capture the cameras and click the fixture points")
ap.add_argument("--point", type=int, help="handeye --record: number of the point the tip is touching (1..n)")
ap.add_argument("--n", type=int, default=6); ap.add_argument("--ip", default=cfg["real"]["robot_ip"])
a = ap.parse_args(); d = load()
if not (a.record or a.solve or a.reset or a.pick):
  print("robot pose now:", np.round(nova.get_pose(a.ip), 2), "(mm, deg)")

PIVOT_LOG = os.path.join(ROOT, "calib", "pivot_poses.json")
if a.step == "pivot" and (a.record or a.solve or a.reset):
    import json
    recs = json.load(open(PIVOT_LOG)) if os.path.exists(PIVOT_LOG) and not a.reset else []
    if a.record:
        p = nova.get_pose(a.ip); recs.append(p.tolist())
        print(f"recorded pose #{len(recs)}: {np.round(p, 2)}")
        if len(recs) > 1:
            R0 = nova.pose_to_T(recs[-2])[:3, :3]; R1 = nova.pose_to_T(recs[-1])[:3, :3]
            ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
            print(f"   orientation change from the previous pose: {ang:.1f} deg" + ("  (small: use >= 15 deg)" if ang < 15 else ""))
    json.dump(recs, open(PIVOT_LOG, "w"))
    if not a.solve:
        sys.exit(0)
    if len(recs) < 5: sys.exit(f"{len(recs)} poses recorded; need >= 5")
    poses = [np.array(r) for r in recs]
    tip, world, r = calib.pivot([nova.pose_to_T(p) for p in poses])
    print(f"knife tip in flange: {np.round(tip * 1e3, 2)} mm; point {np.round(world * 1e3, 2)} mm; "
          f"residual per pose {np.round(r * 1e3, 2)} mm")
    if r.max() > 1.5e-3: print("WARNING: residual > 1.5 mm: inconsistent touches, or the Euler convention is wrong")
    d["pivot"] = dict(tip_in_flange_m=tip.tolist(), residual_mm=(r * 1e3).round(3).tolist(), poses=[p.tolist() for p in poses])
    save(d); sys.exit(0)
HE_LOG = os.path.join(ROOT, "calib", "handeye_points.json")
if a.step == "blade" and a.record:
    assert "pivot" in d, "run the pivot step first"
    p = nova.get_pose(a.ip)
    T = calib.knife_in_flange(nova.pose_to_T(p), np.array(d["pivot"]["tip_in_flange_m"]))
    d["knife_in_flange"] = dict(T=T.tolist(), taught_pose=p.tolist())
    print("taught pose", np.round(p, 2), "\nknife frame in flange:\n", np.round(T, 4)); save(d); sys.exit(0)
if a.step == "handeye" and (a.pick or a.record or a.solve or a.reset):
    import json
    assert "pivot" in d, "run the pivot step first (the tip position is all hand-eye needs)"
    he = json.load(open(HE_LOG)) if os.path.exists(HE_LOG) and not a.reset else {}
    if a.reset:
        json.dump({}, open(HE_LOG, "w")); print("hand-eye points cleared"); sys.exit(0)
    if a.pick:
        os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from stereo_capture import Grabber, find_by_name
        gs = [Grabber(i, 1920, 1080) for i in find_by_name("EMEET")[:2]]
        for g in gs: g.start()
        time.sleep(2.0); L, R = gs[0].latest()[0], gs[1].latest()[0]
        for g in gs: g.stop()
        st = Stereo()
        from dissect.foam import depth_rect
        rl, rr = st.rectify(L, R); Prect = st.points_rect(depth_rect(st, rl, rr))
        uv = ui.click_points(L, a.n, f"hand-eye: click {a.n} fixture points the knife tip can touch (spread out)")
        pts = {}
        vis = L.copy()
        for k, u in enumerate(uv, 1):
            X = ui.stereo_point(st, Prect, u)
            cv2.circle(vis, tuple(int(v) for v in u), 12, (0, 0, 255) if X is None else (0, 255, 0), 3)
            cv2.putText(vis, str(k), (int(u[0]) + 14, int(u[1]) - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
            if X is None: print(f"point {k}: no stereo depth there, it will be skipped (pick another spot)"); continue
            pts[str(k)] = dict(pixel=u.tolist(), cam=X.tolist())
            print(f"point {k}: pixel {np.round(u, 1)}, camera {np.round(X * 1e3, 1)} mm")
        img = os.path.join(ROOT, "calib", "handeye_points.jpg"); cv2.imwrite(img, vis)
        he = {"points": pts, "image": img, "left": None}
        cv2.imwrite(os.path.join(ROOT, "calib", "handeye_left.png"), L)
        json.dump(he, open(HE_LOG, "w")); print("numbered image:", img); sys.exit(0)
    if a.record:
        k = str(a.point); assert k in he.get("points", {}), f"no point {k}; picked: {sorted(he.get('points', {}))}"
        p = nova.get_pose(a.ip)
        tip = (nova.pose_to_T(p) @ np.r_[d["pivot"]["tip_in_flange_m"], 1.0])[:3]
        he["points"][k].update(pose=p.tolist(), base=tip.tolist())
        json.dump(he, open(HE_LOG, "w"))
        done = [j for j, v in he["points"].items() if "base" in v]
        print(f"point {k}: tip at {np.round(tip * 1e3, 1)} mm (base); recorded {len(done)}/{len(he['points'])}: {sorted(done)}")
        sys.exit(0)
    if a.solve:
        ks = [j for j, v in he.get("points", {}).items() if "base" in v]
        if len(ks) < 4: sys.exit(f"only {len(ks)} points touched; need >= 4 (6 recommended)")
        Pc = np.array([he["points"][j]["cam"] for j in ks]); Pb = np.array([he["points"][j]["base"] for j in ks])
        T_bc, res = calib.rigid_fit(Pc, Pb)
        for j, r in zip(ks, res): print(f"   point {j}: residual {r * 1e3:.2f} mm")
        rms = np.sqrt((res ** 2).mean()) * 1e3
        print(f"base <- camera from {len(ks)} points: rms {rms:.2f} mm" + ("   WARNING: > 2 mm, check clicks/touches" if rms > 2 else ""))
        d["handeye"] = dict(T_base_cam=T_bc.tolist(), residual_mm=(res * 1e3).round(3).tolist(), points=ks,
                            cam_points_m=Pc.tolist(), base_points_m=Pb.tolist())
        save(d); sys.exit(0)
if a.step == "pivot":
    poses = []
    while True:
        poses.append(read_pose(a.ip, f"touch the fixed point, orientation #{len(poses) + 1}"))
        if len(poses) >= 5 and input("another orientation? [y/N] ").lower() != "y": break
    tip, world, r = calib.pivot([nova.pose_to_T(p) for p in poses])
    print(f"knife tip in flange: {np.round(tip * 1e3, 2)} mm; point {np.round(world * 1e3, 2)} mm; "
          f"residual per pose {np.round(r * 1e3, 2)} mm")
    if r.max() > 1.5e-3: print("WARNING: residual > 1.5 mm: inconsistent touches, or the Euler convention is wrong")
    d["pivot"] = dict(tip_in_flange_m=tip.tolist(), residual_mm=(r * 1e3).round(3).tolist(), poses=[p.tolist() for p in poses])
elif a.step == "blade":
    assert "pivot" in d, "run the pivot step first"
    p = read_pose(a.ip, "tool axis vertical (tip down), cutting edge along base +X")
    T = calib.knife_in_flange(nova.pose_to_T(p), np.array(d["pivot"]["tip_in_flange_m"]))
    d["knife_in_flange"] = dict(T=T.tolist(), taught_pose=p.tolist())
    print("knife frame in flange:\n", np.round(T, 4))
else:
    assert "knife_in_flange" in d, "run pivot and blade first"
    T_fk = np.array(d["knife_in_flange"]["T"])
    os.system(os.path.join(ROOT, "scripts", "set_camera_controls.sh") + " > /dev/null")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from stereo_capture import Grabber, find_by_name
    idx = find_by_name("EMEET"); gs = {}
    for name, i in zip(("left", "right"), idx[:2]): gs[name] = Grabber(i, 1920, 1080); gs[name].start()
    time.sleep(2.0); L, R = gs["left"].latest()[0], gs["right"].latest()[0]
    for g in gs.values(): g.stop()
    st = Stereo()
    from dissect.foam import depth_rect
    rl, rr = st.rectify(L, R); Prect = st.points_rect(depth_rect(st, rl, rr))
    uv = ui.click_points(L, a.n, "hand-eye: click fixture points the knife can touch")
    Pc = [ui.stereo_point(st, Prect, u) for u in uv]
    keep = [i for i, p in enumerate(Pc) if p is not None]
    if len(keep) < len(Pc): print("no stereo depth at points", [i + 1 for i in range(len(Pc)) if i not in keep], "(skipped)")
    Pb = []
    for i in keep:
        p = read_pose(a.ip, f"touch point {i + 1} with the knife tip")
        Pb.append((nova.pose_to_T(p) @ T_fk)[:3, 3])
    Pc = np.array([Pc[i] for i in keep]); Pb = np.array(Pb)
    T_bc, res = calib.rigid_fit(Pc, Pb)
    print(f"base <- camera fitted on {len(Pb)} points: residual {np.round(res * 1e3, 2)} mm (rms {np.sqrt((res**2).mean()) * 1e3:.2f})")
    if np.sqrt((res ** 2).mean()) > 2e-3: print("WARNING: rms > 2 mm: check the clicks/touches before cutting")
    d["handeye"] = dict(T_base_cam=T_bc.tolist(), residual_mm=(res * 1e3).round(3).tolist(),
                        cam_points_m=Pc.tolist(), base_points_m=Pb.tolist(), pixels=uv[keep].tolist())
save(d)
