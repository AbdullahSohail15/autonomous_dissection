"""Measure the sponge NOW with the stereo camera and save it as the sponge model (calib/sponge_top.yaml).

stereo pair -> SAM 2 mask (.venv-seg, automatic prompt: the raised compact block) -> dissect.foam.estimate (top plane +
rectangle + height) -> top corners in the RIGHT arm base via calib/camera_robot.yaml. Used by scene3d.py at start-up
and by its DETECT SPONGE button (D). The touched-corner model (calib/diag_corners.yaml) is only the fallback.

    ~/sofa/venv/bin/python -m dissect.sponge_detect          # stand-alone (the cameras must be free)
"""
import os, subprocess, sys, time
import numpy as np, yaml, cv2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "calib", "sponge_top.yaml")
SEG_PY = os.path.join(ROOT, ".venv-seg", "bin", "python")
WORK = os.path.join(ROOT, "captures", "sponge_live")


def grab_pair(settle=2.0):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from stereo_capture import Grabber, find_by_name
    gs = [Grabber(d, 1920, 1080) for d in find_by_name("EMEET")[:2]]
    for g in gs: g.start()
    time.sleep(settle)
    L, R = gs[0].latest()[0].copy(), gs[1].latest()[0].copy()
    for g in gs: g.stop()
    return L, R


def instrument_mask(shape, st, margin_px=12):
    """Pixels covered by both instruments (box, shaft, wrist, tip capsules from the live arm + wrist poses)."""
    m = np.zeros(shape, np.uint8)
    try:
        from dissect import collision as COL
        from dissect.dobot import ARMS, dash
        from dissect.davinci import Wrist
        d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml")))
        to_r = {"right": np.eye(4), "left": np.array(d["result"]["T_right_left"])}
        Tcb = np.linalg.inv(np.array(yaml.safe_load(open(os.path.join(ROOT, "calib", "camera_robot.yaml")))["right"]["T_base_cam"]))
        for arm in ("right", "left"):
            q = [float(v) for v in dash(ARMS[arm], "GetAngle()")[1].split(",")]
            try: w = Wrist(arm).start(); wa = w.angles()[:3]; w.close()
            except Exception: wa = (0.0, 0.0, 0.0)
            for name, p0, p1, r in COL.capsules(arm, q, wa, to_r[arm]):
                if name.startswith("link"): continue
                P = np.array([(Tcb @ np.r_[p, 1])[:3] for p in np.linspace(p0, p1, 12)])
                if (P[:, 2] < 0.05).any(): continue
                uv = cv2.projectPoints(P, np.zeros(3), np.zeros(3), st.K1, st.D1)[0].reshape(-1, 2)
                for (a, b), z in zip(zip(uv[:-1], uv[1:]), P[:-1, 2]):
                    t = int(2 * r * st.K1[0, 0] / z) + 2 * margin_px
                    if abs(a).max() < 1e4 and abs(b).max() < 1e4:
                        cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 1, max(t, 3))
    except Exception as e:
        print(f"(instrument mask skipped: {e})")
    return m > 0


def detect(L=None, R=None, save=True):
    """Returns dict(corners (4x3, right base, m), size_mm, height_m, rms_mm) or raises with the reason."""
    from dissect.stereo import Stereo
    from dissect import foam
    if L is None or R is None: L, R = grab_pair()
    os.makedirs(WORK, exist_ok=True)
    lp, rp, mp = (os.path.join(WORK, f) for f in ("L.png", "R.png", "mask.png"))
    cv2.imwrite(lp, L); cv2.imwrite(rp, R)
    prompt = []
    try:                                  # SAM prompt: centre + 4 inner points of where the sponge last was
        st0 = Stereo(); Tcb = np.linalg.inv(np.array(yaml.safe_load(open(os.path.join(ROOT, "calib", "camera_robot.yaml")))["right"]["T_base_cam"]))
        prev = np.array(yaml.safe_load(open(OUT))["top_corners_m"]) if os.path.exists(OUT) else None
        if prev is not None:
            c = prev.mean(0); P3 = [c] + [c + 0.45 * (q - c) for q in prev]
            Pc = np.array([(Tcb @ np.r_[p, 1])[:3] for p in P3])
            uv = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), st0.K1, st0.D1)[0].reshape(-1, 2)
            prompt = ["--points"] + [f"{v:.1f}" for v in uv.ravel()]
    except Exception:
        prompt = []
    r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", SEG_PY,
                        os.path.join(ROOT, "scripts", "segment_foam.py"), "--left", lp, "--right", rp, "--out", mp,
                        "--vis", os.path.join(WORK, "vis.jpg")] + prompt,
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not os.path.exists(mp):
        raise RuntimeError("SAM segmentation failed: " + (r.stderr or r.stdout).strip().splitlines()[-1][:200])
    st = Stereo()
    mask = cv2.imread(mp, 0) > 0
    mask &= ~instrument_mask(L.shape[:2], st)          # the knife / gripper on the sponge must not enter the plane fit
    fp = foam.estimate(L, R, st, mask=mask)
    Lx, Wy, H = fp.size
    if not (0.025 < Lx < 0.12 and 0.020 < Wy < 0.12):
        raise RuntimeError(f"no sponge found (the segmented object is {Lx * 1e3:.0f} x {Wy * 1e3:.0f} mm)")
    if fp.plane_rms > 0.002: raise RuntimeError(f"top face not flat enough (rms {fp.plane_rms * 1e3:.1f} mm)")
    Tbc = np.array(yaml.safe_load(open(os.path.join(ROOT, "calib", "camera_robot.yaml")))["right"]["T_base_cam"])
    cf = [np.array([sx * Lx / 2, sy * Wy / 2, 0, 1]) for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    corners = np.array([(Tbc @ fp.T_cam_foam @ c)[:3] for c in cf])
    H = float(H) if 0.005 < H < 0.08 else 0.027
    out = dict(corners=corners, size_mm=(Lx * 1e3, Wy * 1e3), height_m=H, rms_mm=fp.plane_rms * 1e3)
    if save:
        yaml.safe_dump({"source": "stereo + SAM 2 at GUI start (dissect/sponge_detect.py), mapped with calib/camera_robot.yaml",
                        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "frame": "right arm base [m]",
                        "top_corners_m": [[float(v) for v in c] for c in corners], "height_m": H,
                        "size_mm": [float(Lx * 1e3), float(Wy * 1e3)], "plane_rms_mm": float(fp.plane_rms * 1e3)},
                       open(OUT, "w"), sort_keys=False)
    return out


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    d = detect()
    print(f"sponge {d['size_mm'][0]:.1f} x {d['size_mm'][1]:.1f} mm, {d['height_m'] * 1e3:.1f} mm tall, rms {d['rms_mm']:.2f} mm "
          f"-> {OUT}\n" + str(np.round(d["corners"] * 1e3, 1)))
