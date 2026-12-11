"""Arm <-> sponge calibration: each arm touches 2 corners of the sponge (NO camera).

    python3 scripts/arm_sponge_calib.py --arm right     # then
    python3 scripts/arm_sponge_calib.py --arm left
    python3 scripts/arm_sponge_calib.py --show          # print the result (both arms + right <- left)
    python3 scripts/arm_sponge_calib.py --simulate      # check the maths with synthetic touches (no robot)
    python3 scripts/arm_sponge_calib.py --arm right --fake   # walk through the prompts, NOTHING sent to the robot

One terminal does everything, step by step:
  1. asks for the sponge size (measure it with a ruler; remembered for the second arm)
  2. explains corners A and B (the two ends of ONE long edge of the sponge's top face)
  3. puts the arm in hand-guiding (you type 'enable' / 'drag'), then asks you to MOVE the arm to corner A, then B
  4. takes the arm out of hand-guiding (motors hold it) - also on Ctrl+C, a closed terminal, a crash (watchdog)
  5. computes the sponge pose in this arm's base; once both arms are done, the right <- left base transform

Tip = flange pose (GetPose) x CAD tip offset (Omar's FK note, da Vinci wrist STRAIGHT): the knife point (right arm), the
closed gripper tip (left arm). Sponge frame S (as the cut planner's foam frame): origin at the centre of the TOP face,
x along the long edge from A towards B, z up (= base z), y = z x x. Result: calib/arm_sponge.yaml
"""
import argparse, contextlib, os, signal, subprocess, sys, threading, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova
from dissect.dobot import ARMS, MODES
import drag_mode as DM

OUT = os.path.join(ROOT, "calib", "arm_sponge.yaml")
CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
TOOL = {"right": "KNIFE tip", "left": "closed GRIPPER tip"}


# ------------------------------------------------------------------ geometry
def tip_base(pose, tip_flange_m):
    return (nova.pose_to_T(pose) @ np.r_[tip_flange_m, 1.0])[:3]


def sponge_frame(A, B, size, side):
    """A, B: touched corners (base frame, m) at the two ends of a LONG edge. side: +1 if the sponge lies to the LEFT of
    A->B seen from above, -1 if to the right. Returns T_base_sponge (4x4) and checks."""
    L, W = size[0], size[1]
    d = B - A
    xh = np.array([d[0], d[1], 0.0]); xh /= np.linalg.norm(xh)
    z = np.array([0.0, 0.0, 1.0]); y = np.cross(z, xh)                 # y points to the left of A->B
    centre = 0.5 * (A + B) + side * y * W / 2
    centre[2] = 0.5 * (A[2] + B[2])
    T = np.eye(4); T[:3, :3] = np.column_stack([xh, y, z]); T[:3, 3] = centre
    return T, dict(edge_measured_mm=float(np.linalg.norm(d) * 1e3), edge_expected_mm=float(L * 1e3),
                   height_difference_mm=float(abs(d[2]) * 1e3))


# ------------------------------------------------------------------ robot session
class FakeArm:
    """--fake: nothing sent to the robot; GetPose returns poses whose tip lands on a made-up sponge."""
    def __init__(self, arm, tip):
        T_S = nova.pose_to_T([60, -420, 120, 0, 0, 25])
        R = nova.pose_to_T([0, 0, 0, -120, -50, 170])[:3, :3]
        L, W = 0.0465, 0.0337
        self.poses = []
        for c in (np.array([-L / 2, -W / 2, 0, 1]), np.array([L / 2, -W / 2, 0, 1])):
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = (T_S @ c)[:3] - R @ tip
            self.poses.append(nova.T_to_pose(T))
        self.k = 0

    def next_pose(self):
        p = self.poses[min(self.k, 1)]; return p


def still_pose(read, n=6, dt=0.1, tol_mm=0.15, tol_deg=0.1):
    P = []
    for _ in range(n):
        P.append(read()); time.sleep(dt)
    P = np.array(P)
    if np.ptp(P[:, :3], axis=0).max() > tol_mm or np.ptp(P[:, 3:], axis=0).max() > tol_deg:
        return None
    return np.median(P, axis=0)


@contextlib.contextmanager
def hand_guiding(rob, ip, name, fake):
    """Enable (after 'enable') + StartDrag (after 'drag'), with the drag_mode.py watchdog; always StopDrag at the end."""
    hb_dir = os.path.join(DM.HB_DIR, "simulate") if fake else DM.HB_DIR; os.makedirs(hb_dir, exist_ok=True)
    hb = os.path.join(hb_dir, f".drag_heartbeat_{os.getpid()}"); open(hb, "w").close()
    stop = threading.Event()
    def beat():
        while not stop.is_set():
            try: os.utime(hb)
            except OSError: pass
            stop.wait(DM.HB_PERIOD)
    threading.Thread(target=beat, daemon=True).start()
    subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "drag_mode.py"), "--watchdog", str(os.getpid()), hb,
                      "--ips", ip] + (["--simulate"] if fake else []), start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def on_signal(signum, _f): raise SystemExit(f"signal {signal.Signals(signum).name}")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT): signal.signal(sig, on_signal)
    try:
        m = rob.mode(ip)
        print(f"   {name} arm: mode {m} ({MODES.get(m, '?')})")
        if m == 9: raise SystemExit("the arm reports an ERROR: clear it on the controller first")
        if m == 4:
            if input(f"   The {name} arm is disabled. Type 'enable' to enable it (motors on, it holds its pose): ").strip() != "enable":
                raise SystemExit("not enabled")
            if not rob.change(ip, "EnableRobot()", 5): raise SystemExit(f"did not reach enabled/idle (mode {rob.mode(ip)})")
        elif m not in (5, 6):
            raise SystemExit(f"the arm must be disabled, enabled or in hand-guiding; it is in mode {m}")
        if rob.mode(ip) != 6:
            if input(f"   Put a hand on the {name} arm, then type 'drag' to make it movable by hand: ").strip() != "drag":
                raise SystemExit("hand-guiding not started (the arm stays enabled and holds its pose)")
            if not rob.change(ip, "StartDrag()", 6, timeout=5.0): raise SystemExit(f"StartDrag failed (mode {rob.mode(ip)})")
        print(f"   HAND-GUIDING ON (light flashes blue): you can move the {name} arm by hand.\n"
              "   First time: in free air, let go for a second - if it drifts, press Ctrl+C (the motors then hold it).\n")
        yield
    finally:
        print(f"\n   leaving hand-guiding: {DM.leave_drag(rob, ip)}")
        stop.set()
        try: os.remove(hb)                     # tells the watchdog we finished cleanly
        except OSError: pass


# ------------------------------------------------------------------ steps
def ask_size(d):
    prev = d.get("size_m")
    print("STEP 1 - sponge size (measure the TOP face with a ruler)")
    if prev:
        ans = input(f"   Last time: long edge {prev[0] * 1e3:.1f} mm, short edge {prev[1] * 1e3:.1f} mm. Same sponge? [Y/n] ").strip().lower()
        if ans in ("", "y", "yes"): return np.array(prev)
    def num(q):
        while True:
            try:
                v = float(input(q).strip())
                if 5 < v < 300: return v
            except ValueError: pass
            print("   please type a length in mm, e.g. 46.5")
    L = num("   LONG edge of the top face [mm]: "); W = num("   SHORT edge of the top face [mm]: ")
    if W > L: L, W = W, L
    return np.array([L, W]) * 1e-3


def show(d):
    if "size_m" in d: print(f"sponge top: {d['size_m'][0] * 1e3:.1f} x {d['size_m'][1] * 1e3:.1f} mm")
    for arm in ("right", "left"):
        if arm in d:
            r = d[arm]; T = np.array(r["T_base_sponge"])
            print(f"[{arm}] sponge centre (top) in the {arm} base: {np.round(T[:3, 3] * 1e3, 1)} mm, long edge yaw "
                  f"{np.degrees(np.arctan2(T[1, 0], T[0, 0])):.1f} deg; edge {r['checks']['edge_measured_mm']:.1f} mm "
                  f"(ruler {r['checks']['edge_expected_mm']:.1f}), corner height difference {r['checks']['height_difference_mm']:.1f} mm")
    if "T_right_left" in d:
        T = np.array(d["T_right_left"])
        print(f"right base <- left base: translation {np.round(T[:3, 3] * 1e3, 1)} mm, rotation about z "
              f"{np.degrees(np.arctan2(T[1, 0], T[0, 0])):.1f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["right", "left"])
    ap.add_argument("--show", action="store_true"); ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--fake", action="store_true", help="walk through the prompts; nothing is sent to the robot")
    a = ap.parse_args()
    d = yaml.safe_load(open(OUT)) if os.path.exists(OUT) and not a.fake else {}
    if a.show: show(d); return
    if a.simulate: return simulate()
    if not a.arm: sys.exit("give --arm right or --arm left")
    name, ip = a.arm, ARMS[a.arm]
    tip = np.array(CFG["instrument_cad"]["tip_straight_mm"][name]) * 1e-3
    if a.fake: print("FAKE RUN: nothing is sent to the robot\n")
    rob = DM.Robot(a.fake)
    fake = FakeArm(name, tip) if a.fake else None
    read = fake.next_pose if a.fake else (lambda: nova.get_pose(ip))

    print(f"=== {name.upper()} ARM <-> SPONGE CALIBRATION ({TOOL[name]}) ===\n")
    print(f"Before you start: da Vinci wrist STRAIGHT{'' if name == 'right' else ' and gripper CLOSED'}; emergency stop in reach;"
          f" the {'left' if name == 'right' else 'right'} arm parked away from the sponge.\n")
    size = ask_size(d)
    print(f"\nSTEP 2 - the two corners")
    print("   A and B are the two ends of ONE LONG edge of the sponge's TOP face (look at it now and pick that edge).")
    if "right" in d or "left" in d:
        print("   IMPORTANT: use the SAME corner A and the SAME corner B as for the other arm, in the same order.")
    print("   Touch LIGHTLY: the tip sits on the corner, the foam must not dent.\n")
    print(f"STEP 3 - hand-guiding the {name} arm")
    pts = {}
    with hand_guiding(rob, ip, name, a.fake):
        for corner in ("A", "B"):
            while True:
                input(f">>> MOVE the {name} arm by hand so the {TOOL[name]} sits exactly on corner {corner}.\n"
                      f"    Then take your hands OFF the arm and press ENTER ")
                p = still_pose(read)
                if p is None:
                    print("    The arm was still moving: let go completely and press ENTER again "
                          "(if it keeps drifting by itself, Ctrl+C: the payload setting is wrong)"); continue
                pts[corner] = (p, tip_base(p, tip))
                print(f"    corner {corner} recorded: {np.round(pts[corner][1] * 1e3, 1)} mm in the {name} base\n")
                if fake: fake.k += 1
                break
        print(f">>> Now move the {name} arm UP and away from the sponge by hand, then press ENTER "
              "(it will hold that pose when hand-guiding ends) ")
        input()
    print("\nSTEP 4 - result")
    side = d.get("side")
    if side is None:
        ans = ""
        while ans not in ("l", "r"):
            ans = input("   Looking DOWN on the sponge, standing at corner A and facing corner B:\n"
                        "   is the sponge on your LEFT or your RIGHT? [l/r] ").strip().lower()
        side = 1 if ans == "l" else -1
    T, checks = sponge_frame(pts["A"][1], pts["B"][1], size, side)
    print(f"   edge A-B measured by the arm {checks['edge_measured_mm']:.1f} mm, by the ruler {checks['edge_expected_mm']:.1f} mm; "
          f"corner height difference {checks['height_difference_mm']:.1f} mm")
    ok = True
    if abs(checks["edge_measured_mm"] - checks["edge_expected_mm"]) > 4:
        ok = False; print("   WARNING: the edge length differs by > 4 mm: short edge touched? dented foam? wrist not straight?")
    if checks["height_difference_mm"] > 2:
        ok = False; print("   WARNING: the corners differ in height by > 2 mm: a dented corner, or the sponge/robot is not level")
    d["side"], d["size_m"] = side, size.tolist()
    d[name] = dict(T_base_sponge=T.tolist(), corner_A_base_m=pts["A"][1].tolist(), corner_B_base_m=pts["B"][1].tolist(),
                   pose_A=pts["A"][0].tolist(), pose_B=pts["B"][0].tolist(), tip_flange_m=tip.tolist(),
                   tip_source="CAD FK (Omar's note), wrist straight", checks=checks, checks_ok=ok,
                   measured=time.strftime("%Y-%m-%d %H:%M:%S"))
    if "right" in d and "left" in d:
        d["T_right_left"] = (np.array(d["right"]["T_base_sponge"]) @ np.linalg.inv(np.array(d["left"]["T_base_sponge"]))).tolist()
    out = OUT if not a.fake else os.path.join(ROOT, "real", "arm_sponge_fake.yaml")
    yaml.safe_dump(d, open(out, "w"), sort_keys=False, default_flow_style=None)
    print(f"   saved {out}\n"); show(d)
    if "right" in d and "left" not in d:
        print("\nNEXT: python3 scripts/arm_sponge_calib.py --arm left   (same corners A and B, same order; do not move the sponge)")


def simulate():
    """Synthetic check: two bases 1 m apart facing each other, sponge in between; touches with 0.5 mm noise."""
    rng = np.random.default_rng(0); size = np.array([0.0465, 0.0337])
    T_rS = nova.pose_to_T([60, -420, 120, 0, 0, 25]); T_rl = nova.pose_to_T([0, -1000, 0, 0, 0, 180])
    T_lS = np.linalg.inv(T_rl) @ T_rS
    A_S, B_S = np.array([-size[0] / 2, -size[1] / 2, 0, 1]), np.array([size[0] / 2, -size[1] / 2, 0, 1])
    res = {}
    for arm, T in (("right", T_rS), ("left", T_lS)):
        res[arm], chk = sponge_frame((T @ A_S)[:3] + rng.normal(0, 5e-4, 3), (T @ B_S)[:3] + rng.normal(0, 5e-4, 3), size, +1)
        print(f"[{arm}] sponge centre error {np.linalg.norm(res[arm][:3, 3] - T[:3, 3]) * 1e3:.2f} mm, edge {chk['edge_measured_mm']:.1f} mm")
    T_est = res["right"] @ np.linalg.inv(res["left"])
    print(f"right<-left: translation error {np.linalg.norm(T_est[:3, 3] - T_rl[:3, 3]) * 1e3:.2f} mm, rotation error "
          f"{np.degrees(np.arccos(np.clip((np.trace(T_est[:3, :3].T @ T_rl[:3, :3]) - 1) / 2, -1, 1))):.2f} deg")


if __name__ == "__main__":
    main()
