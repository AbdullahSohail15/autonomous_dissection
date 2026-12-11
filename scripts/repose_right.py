"""Move the RIGHT arm into the bent-elbow posture (knife ~6 cm above the sponge), from wherever it is.

    python3 scripts/repose_right.py            # MOVES THE RIGHT ARM (the user said go)

1. lift the knife straight up (MovL, IK-checked, arrival confirmed) by up to 10 mm, to clear the foam
2. JointMovJ to the park joints: the lab's teleop start posture with the knife 60 mm above the sponge top
   (J3 ~ -90, J5 ~ +71: far from both singularities, full reach around the sponge), then confirm the joints arrived.
SpeedFactor 5 %. Stops on any controller error. Never homes the arm; never runs go_safe_home.
"""
import os, socket, sys, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova
from dissect.dobot import ARMS, MODES, dash, mode
import goto_corners as GC

IP = ARMS["right"]
START_J = [-74.084137, -24.308195, -97.222198, 124.190216, 70.930634, -38.942822]   # lab robots.yaml (4 Dec)


def joints(): return np.array([float(v) for v in dash(IP, "GetAngle()")[1].split(",")])


def check_ready():
    for arm in ("right", "left"):
        m = mode(ARMS[arm])
        if m != 5: sys.exit(f"{arm} arm must be enabled and idle (mode 5); it is {m} ({MODES.get(m, '?')}). Nothing moved.")


def joint_move(target, timeout=120.0, tol=0.5):
    cmd = "JointMovJ(" + ",".join(f"{v:.4f}" for v in target) + ")"
    dash(IP, "ResetRobot()")
    with socket.create_connection((IP, 30003), timeout=10) as s:
        s.sendall(cmd.encode()); code, text = GC._reply(s, 10)
        if code != 0: raise RuntimeError(f"JointMovJ rejected: {text}")
        s.sendall(b"Sync()"); code, text = GC._reply(s, timeout)
    if mode(IP) == 9: raise RuntimeError(f"arm in ERROR after the joint move: {dash(IP, 'GetErrorID()')[1][:150]}")
    err = np.abs(joints() - np.array(target)).max()
    if err > tol: raise RuntimeError(f"arrival NOT confirmed: joints {err:.2f} deg from the target (Sync reply {text})")


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
    d = yaml.safe_load(open(os.path.join(ROOT, "calib", "diag_corners.yaml")))
    off = np.array(cfg["instrument_cad"]["tip_straight_mm"]["right"]) * 1e-3
    top = np.array(d["result"]["arms"]["right"]["centre_m"])[2]
    check_ready()
    # park joints: start posture, knife 60 mm above the sponge top (controller IK)
    p_start = np.array([float(v) for v in dash(IP, "PositiveSolution(" + ",".join(f"{v:.4f}" for v in START_J) + ",0,0)")[1].split(",")[:6]])
    tip_s = (nova.pose_to_T(p_start) @ np.r_[off, 1])[:3]
    park = GC.flange_for_tip(np.r_[tip_s[:2], top + 0.060], nova.pose_to_T(p_start)[:3, :3], off, p_start)
    code, body = dash(IP, "InverseSolution(" + ",".join(f"{v:.4f}" for v in park) + ",0,0,1," + ",".join(f"{v:.4f}" for v in START_J) + ")")
    park_j = [float(v) for v in body.split(",")]
    if code != 0 or not any(park_j): sys.exit("no IK solution for the park pose. Nothing moved.")
    print("park joints:", np.round(park_j, 2))
    # 1. lift straight up (largest of 10, 8, 6, 4, 2 mm that the controller can do)
    cur = nova.get_pose(IP); tip = (nova.pose_to_T(cur) @ np.r_[off, 1])[:3]
    print(f"start: joints {np.round(joints(), 1)}, knife tip {(tip[2] - top) * 1e3:+.1f} mm vs the sponge top")
    for dz in (10, 8, 6, 4, 2):
        target = cur.copy(); target[2] += dz
        try:
            GC.ik_check(IP, target)
        except RuntimeError:
            continue
        dash(IP, "SpeedFactor(5)")
        print(f"1. lifting {dz} mm straight up ...", flush=True)
        GC.move_l(IP, target, False)
        print(f"   done: knife tip {((nova.pose_to_T(nova.get_pose(IP)) @ np.r_[off, 1])[2] - top) * 1e3:+.1f} mm vs the sponge top")
        break
    else:
        print("1. no straight lift possible: skipping it")
    check_ready()
    # 2. joint move to the park posture
    dash(IP, "SpeedFactor(5)")
    print("2. joint move to the bent-elbow posture (about 15 s) ...", flush=True)
    t0 = time.time(); joint_move(park_j); print(f"   arrived in {time.time() - t0:.0f} s")
    q = joints(); p = nova.get_pose(IP); tip = (nova.pose_to_T(p) @ np.r_[off, 1])[:3]
    c = np.array(d["result"]["arms"]["right"]["centre_m"])
    print(f"done: joints {np.round(q, 1)} (J3 {q[2]:.0f}, J5 {q[4]:.0f}); knife tip {np.linalg.norm((tip - c)[:2]) * 1e3:.0f} mm from the "
          f"sponge centre, {(tip[2] - top) * 1e3:+.0f} mm above its top")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        try: dash(IP, "ResetRobot()")
        except Exception: pass
        print("\nCtrl+C: motion stopped (ResetRobot)")
    except RuntimeError as e:
        print(f"STOPPED: {e}")
