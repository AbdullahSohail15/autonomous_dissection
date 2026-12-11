"""Move each arm's tip to the two sponge corners that were NOT recorded (R and S), from calib/diag_corners.yaml.

    python3 scripts/goto_corners.py --length 46.5 --width 33.7          # sponge TOP face from a ruler [mm]
    python3 scripts/goto_corners.py --length 46.5 --width 33.7 --fake   # print every move, send NOTHING to the robot

THIS SCRIPT MOVES THE ARMS. E-stop within reach. Both arms enabled and holding (not hand-guiding). ENTER before every
move; Ctrl+C stops. Never homes the arms.

Geometry: each arm measured the diagonal P-Q of the sponge top in its own base (diag_corners.py). A rectangle L x W
with that diagonal has its other two corners at  centre +- (d/2) [cos phi, sin phi]  in the diagonal frame, with
phi = +-2 atan(W/L): two mirror solutions. The tip first stops 20 mm ABOVE the computed corner and asks you whether it
is over a real corner; if not, the mirror solution is used.
Corner assignment: the right arm goes to the unrecorded corner nearer to its own base, the left arm to the other one.
Path per arm: lift the tip straight up to HOVER above the sponge top -> move across at that height (orientation of the
arm's own recorded pose at its nearer corner) -> down to 20 mm (check) -> down to CLEARANCE above the corner (3 mm).
Tip = GetPose x CAD tip offset (da Vinci wrist straight), as in the recording.
"""
import argparse, os, socket, sys, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect import nova
from dissect.dobot import ARMS, MODES, dash, mode

CAL = os.path.join(ROOT, "calib", "diag_corners.yaml")
HOVER, CHECK_H, CLEARANCE = 0.050, 0.020, 0.003          # tip height above the sponge top [m]


def _reply(sock, timeout):
    """Read one complete controller reply (up to ';') -> (code, text)."""
    sock.settimeout(timeout); buf, t0 = b"", time.monotonic()
    while not buf.endswith(b";"):
        ch = sock.recv(1)
        if not ch: raise ConnectionError("controller closed the motion connection")
        buf += ch
        if time.monotonic() - t0 > timeout: raise TimeoutError("no complete reply")
    text = buf.decode(errors="ignore").strip()
    return int(text.split(",", 1)[0]), text


def ik_check(ip, pose, min_j5=5.0, min_j3=8.0):
    """Controller IK for the target near the current joints. Returns joints or raises (no solution / singular)."""
    cur = [float(v) for v in dash(ip, "GetAngle()")[1].split(",")]
    code, body = dash(ip, "InverseSolution(" + ",".join(f"{v:.4f}" for v in pose) + ",0,0,1," + ",".join(f"{v:.4f}" for v in cur) + ")")
    j = [float(v) for v in body.split(",")] if code == 0 and body else []
    if not j or not any(j):
        raise RuntimeError("no inverse-kinematics solution for this target near the current joints (out of reach / singular)")
    if abs(j[4]) < min_j5 or abs(j[2]) < min_j3:
        raise RuntimeError(f"target too close to a singularity (J3 {j[2]:.0f} deg, J5 {j[4]:.0f} deg; need |J3| >= {min_j3:.0f}, |J5| >= {min_j5:.0f})")
    return j


def move_l(ip, pose, fake, timeout=90.0, tol_mm=1.0, prechecked=False):
    """Straight-line move (MovL + Sync) with: IK pre-check, queue flush if needed, complete replies, arrival check.
    prechecked=True (the target was already IK-checked in a chained plan): skip the IK call and the queue flush."""
    cmd = "MovL(" + ",".join(f"{v:.4f}" for v in pose) + ")"
    if fake:
        print(f"      [fake] {cmd}"); return
    m = mode(ip)
    if m == 9: raise RuntimeError(f"arm in ERROR before the move: {dash(ip, 'GetErrorID()')[1][:120]}")
    if m != 5: raise RuntimeError(f"arm must be enabled and idle (mode 5), it is in mode {m}")
    if not prechecked:
        ik_check(ip, pose)
        dash(ip, "ResetRobot()")                               # flush a queue left stopped by an earlier alarm
    with socket.create_connection((ip, 30003), timeout=10) as s:
        s.sendall(cmd.encode()); code, text = _reply(s, 10)
        if code != 0: raise RuntimeError(f"MovL rejected: {text}")
        s.sendall(b"Sync()"); code, text = _reply(s, timeout)
    m = mode(ip)
    if m == 9: raise RuntimeError(f"arm in ERROR after the move: {dash(ip, 'GetErrorID()')[1][:120]}")
    got = nova.get_pose(ip)
    if np.linalg.norm(got[:3] - np.asarray(pose[:3])) > tol_mm:
        raise RuntimeError(f"arrival NOT confirmed: the arm is {np.linalg.norm(got[:3] - np.asarray(pose[:3])):.1f} mm from the target "
                           f"(Sync reply {text})")


def flange_for_tip(tip_target, R, tip_off, ref_pose):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tip_target - R @ tip_off
    return nova.unwrap_pose(nova.T_to_pose(T), ref_pose)


def corners(arm_res, L, W, sign):
    P, Q = np.array(arm_res["P_m"]), np.array(arm_res["Q_m"])
    c = 0.5 * (P + Q); d = np.linalg.norm((Q - P)[:2]); yaw = np.arctan2(Q[1] - P[1], Q[0] - P[0])
    phi = yaw + sign * 2 * np.arctan2(W, L)
    off = 0.5 * d * np.array([np.cos(phi), np.sin(phi), 0.0])
    return c + off, c - off                                   # R, S (top height = mean of P and Q)


def go(arm, ip, target, R_use, tip_off, top_z, fake, ask):
    """Lift -> across at HOVER -> down to CHECK_H (ask) -> down to CLEARANCE. Returns False if the user rejects."""
    cur = nova.get_pose(ip) if not fake else ask["fake_pose"][arm]
    cur_tip = (nova.pose_to_T(cur) @ np.r_[tip_off, 1.0])[:3]
    R_cur = nova.pose_to_T(cur)[:3, :3]
    hover_z = top_z + HOVER
    steps = []
    if cur_tip[2] < hover_z - 1e-3:                           # 1. straight up, current orientation
        steps.append(("lift the tip straight up to 50 mm above the sponge", flange_for_tip(np.r_[cur_tip[:2], hover_z], R_cur, tip_off, cur)))
    ref = steps[-1][1] if steps else cur
    p_hover = flange_for_tip(np.r_[target[:2], hover_z], R_use, tip_off, ref)
    steps.append(("move across at 50 mm above the sponge, to above the target corner", p_hover))
    steps.append(("go down to 20 mm above the corner (CHECK)", flange_for_tip(np.r_[target[:2], top_z + CHECK_H], R_use, tip_off, p_hover)))
    last = cur
    for k, (what, pose) in enumerate(steps):
        dist = np.linalg.norm(pose[:3] - last[:3])
        rot = np.degrees(np.arccos(np.clip((np.trace(nova.pose_to_T(last)[:3, :3].T @ nova.pose_to_T(pose)[:3, :3]) - 1) / 2, -1, 1)))
        input(f"   >>> [{arm}] {what}: flange moves {dist:.0f} mm, turns {rot:.0f} deg. ENTER to move (Ctrl+C = stop) ")
        move_l(ip, pose, fake); last = pose
    ans = input(f"   [{arm}] Is the tip now 2 cm DIRECTLY ABOVE a corner of the sponge? [y/n] ").strip().lower()
    if ans != "y":
        input(f"   >>> [{arm}] lift back to 50 mm. ENTER to move ")
        move_l(ip, p_hover, fake); return False
    final = flange_for_tip(np.r_[target[:2], top_z + CLEARANCE], R_use, tip_off, last)
    input(f"   >>> [{arm}] go down to {CLEARANCE * 1e3:.0f} mm above the corner (slow, no contact). ENTER to move ")
    move_l(ip, final, fake)
    print(f"   [{arm}] at the corner: tip target {np.round(target[:2] * 1e3, 1)} mm, {CLEARANCE * 1e3:.0f} mm above the top")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=float, required=True, help="LONG edge of the sponge top [mm] (ruler)")
    ap.add_argument("--width", type=float, required=True, help="SHORT edge of the sponge top [mm] (ruler)")
    ap.add_argument("--speed", type=int, default=5, help="SpeedFactor percent (1-20, default 5)")
    ap.add_argument("--fake", action="store_true", help="print the moves, send nothing to the robot")
    a = ap.parse_args()
    if not 1 <= a.speed <= 20: sys.exit("--speed must be 1..20")
    L, W = max(a.length, a.width) * 1e-3, min(a.length, a.width) * 1e-3
    cal = yaml.safe_load(open(CAL)); res = cal["result"]["arms"]
    CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
    d_ruler = np.hypot(L, W) * 1e3
    for arm in ("right", "left"):
        print(f"[{arm}] measured diagonal {res[arm]['diagonal_mm']:.1f} mm, ruler diagonal {d_ruler:.1f} mm")
    if a.fake: print("\nFAKE RUN: nothing is sent to the robot")
    ask = {"fake_pose": {arm: np.array(cal["round2"]["arms"][arm]["pose"]) for arm in ("right", "left")}}
    for arm in ("right", "left"):
        if not a.fake:
            m = mode(ARMS[arm])
            if m != 5: sys.exit(f"{arm} arm must be enabled and idle (mode 5), it is in mode {m} ({MODES.get(m, '?')})")
    if not a.fake:
        for arm in ("right", "left"): dash(ARMS[arm], f"SpeedFactor({a.speed})")
    print(f"\nSpeed {a.speed} %. Path: up to 50 mm above the sponge, across, down to 20 mm (you check), down to "
          f"{CLEARANCE * 1e3:.0f} mm.\n")
    sign = +1
    done = {}
    try:
        for arm in ("right", "left"):
            ip = ARMS[arm]; r = res[arm]
            tip_off = np.array(CFG["instrument_cad"]["tip_straight_mm"][arm]) * 1e-3
            top_z = 0.5 * (r["P_m"][2] + r["Q_m"][2])
            for attempt in range(2):
                Rc, Sc = corners(r, L, W, sign)
                # the right arm takes the unrecorded corner nearer to its own base, the left arm the other one
                near = Rc if np.linalg.norm(Rc[:2]) < np.linalg.norm(Sc[:2]) else Sc
                if arm == "left":                             # the corner the right arm did NOT take, in the left base
                    T_rl = np.array(cal["result"]["T_right_left"])
                    taken_r = done["right"]
                    taken_l = (np.linalg.inv(T_rl) @ np.r_[taken_r, 1.0])[:3]
                    near = Rc if np.linalg.norm(Rc[:2] - taken_l[:2]) > np.linalg.norm(Sc[:2] - taken_l[:2]) else Sc
                # orientation: the arm's own recorded pose at its nearer recorded corner
                rec = [cal[f"round{k}"]["arms"][arm] for k in (1, 2)]
                pick = min(rec, key=lambda x: np.linalg.norm(np.array(x["tip_base_m"])[:2] - near[:2]))
                R_use = nova.pose_to_T(np.array(pick["pose"]))[:3, :3]
                print(f"[{arm}] target corner {np.round(near * 1e3, 1)} mm in the {arm} base "
                      f"(orientation from its pose at corner {pick['corner']}){'  - mirror solution' if attempt else ''}")
                if go(arm, ip, near, R_use, tip_off, top_z, a.fake, ask):
                    done[arm] = near
                    break
                sign = -sign                                  # the other rectangle
            else:
                sys.exit(f"[{arm}] neither solution was over a corner: check --length/--width and the recorded corners")
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C): the arm holds where it is")
    print("\ndone: " + ", ".join(f"{k} at {np.round(v * 1e3, 1)} mm" for k, v in done.items()))


if __name__ == "__main__":
    main()
