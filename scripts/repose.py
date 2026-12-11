"""Move ONE arm into its bent-elbow teleop posture, parked above the sponge, with a two-arm collision check.

    python3 scripts/repose.py --arm left                 # MOVES THE LEFT ARM (default park: 50 mm towards its base, 60 mm up)
    python3 scripts/repose.py --arm left --check-only    # plan + collision check, no motion
    python3 scripts/repose.py --arm right --out 0 --up 60

1. lift the tip straight up (MovL, IK-checked) by up to 10 mm if possible, to clear the foam
2. JointMovJ to the park joints: the lab's teleop start posture with the tip `--out` mm from the sponge centre towards
   this arm's base and `--up` mm above the sponge top. Refused if, anywhere along the joint path, any part of this arm
   comes closer than --min-gap (default 30 mm) to the other arm as it is now (dissect/collision.py capsules).
SpeedFactor 5 %. Stops on any controller error. Never homes the arm; never runs go_safe_home.
"""
import argparse, os, socket, sys, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova, collision as COL, instrument_fk as IFK
from dissect.dobot import ARMS, MODES, dash, mode
from dissect.davinci import Wrist
import goto_corners as GC

START_J = {"right": [-74.084137, -24.308195, -97.222198, 124.190216, 70.930634, -38.942822],      # lab robots.yaml
           "left": [67.225670, 33.896442, 89.982735, -123.746239, -67.198593, 37.849888]}


def joints(ip): return np.array([float(v) for v in dash(ip, "GetAngle()")[1].split(",")])


def joint_move(ip, target, timeout=120.0, tol=0.5):
    cmd = "JointMovJ(" + ",".join(f"{v:.4f}" for v in target) + ")"
    dash(ip, "ResetRobot()")
    with socket.create_connection((ip, 30003), timeout=10) as s:
        s.sendall(cmd.encode()); code, text = GC._reply(s, 10)
        if code != 0: raise RuntimeError(f"JointMovJ rejected: {text}")
        s.sendall(b"Sync()"); code, text = GC._reply(s, timeout)
    if mode(ip) == 9: raise RuntimeError(f"arm in ERROR after the joint move: {dash(ip, 'GetErrorID()')[1][:150]}")
    err = np.abs(joints(ip) - np.array(target)).max()
    if err > tol: raise RuntimeError(f"arrival NOT confirmed: joints {err:.2f} deg from the target (Sync reply {text})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["left", "right"], required=True)
    ap.add_argument("--out", type=float, default=50.0, help="tip distance from the sponge centre towards this arm's base [mm]")
    ap.add_argument("--up", type=float, default=60.0, help="tip height above the sponge top [mm]")
    ap.add_argument("--min-gap", type=float, default=30.0, help="smallest allowed distance to the other arm [mm]")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    arm, other = a.arm, ("right" if a.arm == "left" else "left")
    ip, ipo = ARMS[arm], ARMS[other]
    d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml")))
    T_rl = np.array(d["result"]["T_right_left"]); to_r = {"right": np.eye(4), "left": T_rl}
    c = np.array(d["result"]["arms"][arm]["centre_m"])               # sponge top centre in THIS arm's base
    for x in (arm, other):
        m = mode(ARMS[x])
        if m != 5: sys.exit(f"{x} arm must be enabled and idle (mode 5); it is {m} ({MODES.get(m, '?')}). Nothing moved.")
    w = Wrist(arm).start(); wa = w.angles()[:3]; w.close()
    wo = Wrist(other).start(); woa = wo.angles()[:3]; wo.close()
    off = IFK.flange_to_tip(arm, *wa)[:3, 3]
    # park joints
    start = START_J[arm]
    pS = np.array([float(v) for v in dash(ip, "PositiveSolution(" + ",".join(f"{v:.4f}" for v in start) + ",0,0)")[1].split(",")[:6]])
    TS = nova.pose_to_T(pS)
    toward = -c[:2] / np.linalg.norm(c[:2])
    tgt = np.r_[c[:2] + a.out * 1e-3 * toward, c[2] + a.up * 1e-3]
    park = GC.flange_for_tip(tgt, TS[:3, :3], off, pS)
    code, body = dash(ip, "InverseSolution(" + ",".join(f"{v:.4f}" for v in park) + ",0,0,1," + ",".join(f"{v:.4f}" for v in start) + ")")
    park_j = np.array([float(v) for v in body.split(",")]) if code == 0 and body else None
    if park_j is None or not park_j.any(): sys.exit("no IK solution for the park pose. Nothing moved.")
    # optional straight lift first (from the current posture)
    cur = nova.get_pose(ip); q0 = joints(ip)
    tip = (nova.pose_to_T(cur) @ np.r_[off, 1])[:3]
    lift = None
    for dz in (10, 8, 6, 4, 2):
        t = cur.copy(); t[2] += dz
        try: GC.ik_check(ip, t); lift = (dz, t); break
        except RuntimeError: continue
    # collision check along the joint path, against the other arm as it is now
    caps_o = COL.capsules(other, joints(ipo), woa, to_r[other])
    gmin = (np.inf, 0, "", "")
    for s in np.linspace(0, 1, 61):
        g = COL.gap(COL.capsules(arm, q0 + s * (park_j - q0), wa, to_r[arm]), caps_o)
        if g[0] < gmin[0]: gmin = (g[0], s, g[1], g[2])
    print(f"{arm} arm: joints {np.round(q0, 1)} -> park {np.round(park_j, 1)} (J3 {park_j[2]:.0f}, J5 {park_j[4]:.0f}); tip {a.out:.0f} mm "
          f"towards its base, {a.up:.0f} mm above the sponge top")
    print(f"smallest gap to the {other} arm along the move: {gmin[0] * 1e3:.0f} mm at {gmin[1] * 100:.0f} % ({arm} {gmin[2]} - {other} {gmin[3]})")
    if gmin[0] * 1e3 < a.min_gap: sys.exit(f"REFUSED: closer than {a.min_gap:.0f} mm to the {other} arm. Nothing moved.")
    if a.check_only: print("check only: nothing moved"); return
    dash(ip, "SpeedFactor(5)")
    if lift:
        print(f"1. lifting {lift[0]} mm straight up ...", flush=True); GC.move_l(ip, lift[1], False)
    else:
        print("1. no straight lift possible: skipping it")
    for x in (arm, other):
        if mode(ARMS[x]) != 5: sys.exit(f"{x} arm left mode 5: stopping.")
    print("2. joint move to the bent-elbow posture ...", flush=True)
    t0 = time.time(); joint_move(ip, list(park_j)); print(f"   arrived in {time.time() - t0:.0f} s")
    q = joints(ip); tip = (nova.pose_to_T(nova.get_pose(ip)) @ np.r_[off, 1])[:3]
    print(f"done: joints {np.round(q, 1)}; tip {np.linalg.norm((tip - c)[:2]) * 1e3:.0f} mm from the sponge centre, {(tip[2] - c[2]) * 1e3:+.0f} mm above its top")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping both arms (ResetRobot)")
        for ip in ARMS.values():
            try: dash(ip, "ResetRobot()")
            except Exception: pass
    except RuntimeError as e:
        print(f"STOPPED: {e}")
