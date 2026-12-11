"""Keyboard jog for ONE Nova 2 arm (default: right, 192.168.5.2) over the Dobot TCP/IP interface, for calibration.
Run it YOURSELF in a terminal (it reads single key presses). E-stop within reach.

    python3 scripts/jog.py              # right arm, speed 5 %
    python3 scripts/jog.py --speed 10   # at most 20 %

Every key press is ONE bounded straight-line move (MovL + Sync, the framing the lab's command server uses):
it reads the current pose, adds the step, refuses anything over 5 mm / 5 deg from that reading, and waits for
the move to finish. Holding a key never streams motion. Rotations turn the flange about the BASE axes, in
place (the knife tip swings: re-centre it with the translation keys).

  translate (base):  w/s +X/-X   a/d +Y/-Y   q/e +Z/-Z        lift 10 mm: z
  rotate (base axes): i/k about X   j/l about Y   u/o about Z
  step size: 1 = 0.1 mm/0.5 deg  2 = 0.5 mm/1 deg  3 = 1 mm/2 deg  4 = 5 mm/5 deg
  record:  r = pivot pose   b = blade pose   h = hand-eye point (asks its number)   p = print pose
  E = enable (type 'enable')   D = disable   x / Esc = quit (arm stays as it is)

Never homes the arm; never runs go_safe_home_both_arms.
"""
import argparse, os, socket, subprocess, sys, termios, time, tty
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect import nova
from dissect.nova import rx, ry, rz
from dissect.dobot import dash, mode, change_state

MAX_MM, MAX_DEG = 5.0 + 1e-6, 5.0 + 1e-6
STEPS = {"1": (0.1, 0.5), "2": (0.5, 1.0), "3": (1.0, 2.0), "4": (5.0, 5.0)}
TRANS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "q": (2, +1), "e": (2, -1)}
ROT = {"i": (rx, +1), "k": (rx, -1), "j": (ry, +1), "l": (ry, -1), "u": (rz, +1), "o": (rz, -1)}
MODES = {1: "init", 2: "brake open", 3: "power off", 4: "disabled", 5: "enabled/idle", 6: "drag",
         7: "running", 8: "recording", 9: "ERROR", 10: "paused", 11: "jogging"}


def move_l(ip, pose, timeout=30.0):
    """MovL to an absolute pose and wait (Sync) on a fresh motion connection."""
    cmd = "MovL(" + ",".join(f"{v:.4f}" for v in pose) + ")"
    with socket.create_connection((ip, 30003), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall(cmd.encode()); r1 = s.recv(4096).decode(errors="ignore").strip()
        if not r1.startswith("0"):
            raise RuntimeError(f"{cmd} rejected: {r1}")
        s.sendall(b"Sync()"); r2 = s.recv(4096).decode(errors="ignore").strip()
    return r1, r2


def getch():
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd); return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def other_local_clients(ip):
    """Other processes on this PC connected to the arm's motion port (e.g. a running command server)."""
    out = subprocess.run(["ss", "-tnp"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if f"{ip}:30003" in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.5.2", help="arm address (default: right arm)")
    ap.add_argument("--speed", type=int, default=5, help="SpeedFactor percent, 1..20 (default 5)")
    a = ap.parse_args()
    if not 1 <= a.speed <= 20: sys.exit("--speed must be 1..20")
    name = {"192.168.5.2": "RIGHT", "192.168.5.1": "LEFT"}.get(a.ip, a.ip)
    if other_local_clients(a.ip):
        sys.exit("another program on this PC is connected to the arm's motion port (command server?): stop it first")
    m = mode(a.ip); print(f"{name} arm {a.ip}: mode {m} ({MODES.get(m, '?')})")
    if m == 9:
        sys.exit(f"arm in ERROR: {dash(a.ip, 'GetErrorID()')[1][:200]} -- clear it on the controller first")
    if m == 4:
        if input(f"enable the {name} arm now? type 'enable': ").strip() != "enable": sys.exit("not enabled")
        if not change_state(a.ip, "EnableRobot()", 5):
            sys.exit(f"arm did not reach enabled/idle (mode {mode(a.ip)})")
        print("enabled")
    elif m != 5:
        sys.exit(f"arm must be disabled (4) or enabled/idle (5); it is in mode {m}")
    code, _ = dash(a.ip, f"SpeedFactor({a.speed})")
    print(f"SpeedFactor({a.speed}) -> {'ok' if code == 0 else code}")
    print(__doc__.split("Every key press")[1].split("Never homes")[0])
    step = "2"
    while True:
        dmm, ddeg = STEPS[step]
        print(f"\r[{name} step {dmm} mm / {ddeg} deg] key: ", end="", flush=True)
        k = getch()
        if k in ("x", "\x1b", "\x03"):
            print("\nquit (the arm is left as it is: enabled arms hold position)"); break
        if k in STEPS:
            step = k; continue
        if k == "p":
            print("\npose", np.round(nova.get_pose(a.ip), 3)); continue
        if k in ("r", "b", "h"):
            print()
            if k == "r": args = ["pivot", "--record"]
            elif k == "b": args = ["blade", "--record"]
            else:
                n = input("hand-eye point number: ").strip()
                if not n.isdigit(): print("not a number"); continue
                args = ["handeye", "--record", "--point", n]
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "real_calibrate.py"), *args, "--ip", a.ip])
            continue
        if k == "D":
            print()
            if input("disable the arm? type 'disable': ").strip() == "disable":
                print("disabled (brakes hold)" if change_state(a.ip, "DisableRobot()", 4) else "DisableRobot NOT confirmed")
            continue
        if k == "E":
            print()
            if mode(a.ip) == 4 and input("type 'enable': ").strip() == "enable":
                print("enabled" if change_state(a.ip, "EnableRobot()", 5) else "EnableRobot NOT confirmed")
            continue
        if k not in TRANS and k not in ROT and k != "z":
            continue
        m = mode(a.ip)
        if m != 5:
            print(f"\narm not enabled/idle (mode {m} {MODES.get(m, '?')}): no move"); continue
        cur = nova.get_pose(a.ip)
        T = nova.pose_to_T(cur)
        if k in TRANS:
            ax, sg = TRANS[k]; T[ax, 3] += sg * dmm * 1e-3
        elif k == "z":
            T[2, 3] += 0.005                        # two 5 mm moves below
        else:
            f, sg = ROT[k]; T[:3, :3] = f(np.radians(sg * ddeg)) @ T[:3, :3]
        tgt = nova.unwrap_pose(nova.T_to_pose(T), cur)
        Rc, Rt = nova.pose_to_T(cur)[:3, :3], nova.pose_to_T(tgt)[:3, :3]
        dp = np.linalg.norm(tgt[:3] - cur[:3])
        da = np.degrees(np.arccos(np.clip((np.trace(Rc.T @ Rt) - 1) / 2, -1, 1)))     # true rotation angle
        if dp > MAX_MM or da > MAX_DEG:
            print(f"\nREFUSED: step {dp:.2f} mm / {da:.2f} deg exceeds the 5 mm / 5 deg limit"); continue
        try:
            move_l(a.ip, tgt)
            if k == "z":
                cur2 = nova.get_pose(a.ip); tgt2 = cur2.copy(); tgt2[2] += 5.0; move_l(a.ip, tgt2)
            now = nova.get_pose(a.ip)
            print(f"\n  pose {np.round(now, 2)}   (target error {np.linalg.norm(now[:3] - (tgt2 if k == 'z' else tgt)[:3]):.2f} mm)")
        except Exception as e:
            print(f"\nMOVE FAILED: {e}  -- check the arm/controller before continuing")


if __name__ == "__main__":
    main()
