"""Hand-guiding ("drag", compliant) mode for the Nova 2 arms: the arm compensates gravity and you move it by hand.
Run it YOURSELF in a terminal. E-stop within reach.

    python3 scripts/drag_mode.py                 # right arm
    python3 scripts/drag_mode.py --arm left
    python3 scripts/drag_mode.py --arm both
    python3 scripts/drag_mode.py --stop          # only leave drag mode (all arms in drag)
    python3 scripts/drag_mode.py --simulate      # whole flow incl. the watchdog, NOTHING sent to the robot

It checks the arm (refuses on an error), enables it only after you type 'enable', enters drag mode only after you
type 'drag', shows mode + pose once per second, and leaves drag mode when you press ENTER.

SAFETY - the arm keeps its position whatever happens to this script:
  * disabled arm: joint brakes hold it.  Enabled arm: the motors hold it.  Drag mode: gravity compensation only.
  * Leaving drag mode = StopDrag -> the motors hold the pose. If StopDrag fails, DisableRobot -> the brakes hold it.
  * In this process: ENTER, Ctrl+C, an exception, `kill`, or closing the terminal -> leave drag mode.
  * A separate WATCHDOG process (own session, survives the terminal and a crash or `kill -9` of this script) gets a
    heartbeat every 0.5 s; if the heartbeat stops for 2 s while an arm is in drag mode, it leaves drag mode itself.
    Its log: real/drag_watchdog.log
  * Power loss / e-stop: handled by the controller (brakes).

CAUTION: the payload (instrument + drive pack) set on the controller was never measured. With a wrong payload the
arm drifts slowly up or down when you let go in drag mode. Test it first: in free air, let go for a moment and
watch. If it drifts, press ENTER (motors hold) and set the payload on the controller before using drag mode.
"""
import argparse, atexit, os, signal, subprocess, sys, threading, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect.dobot import ARMS, MODES, DashboardError, change_state, mode as real_mode, errors
from dissect import nova

HB_DIR = os.path.join(ROOT, "real")
WD_LOG = os.path.join(HB_DIR, "drag_watchdog.log")
HB_STALE = 2.0                 # s without heartbeat -> the watchdog acts
HB_PERIOD = 0.5


# ------------------------------------------------------------------ robot access (real or simulated)
class Robot:
    """Real dashboard, or a simulation that never sends anything (state kept in a file so the watchdog sees it)."""
    def __init__(self, simulate):
        self.sim = simulate
        self.sim_file = os.path.join(HB_DIR, ".drag_sim_state")

    def mode(self, ip):
        if not self.sim: return real_mode(ip)
        try: return int(dict(l.split() for l in open(self.sim_file)).get(ip, 4))
        except (OSError, ValueError): return 4

    def _sim_set(self, ip, m):
        d = {}
        try: d = dict(l.split() for l in open(self.sim_file))
        except OSError: pass
        d[ip] = str(m); open(self.sim_file, "w").write("".join(f"{k} {v}\n" for k, v in d.items()))

    def change(self, ip, cmd, want, timeout=15.0):
        if not self.sim: return change_state(ip, cmd, want, timeout)
        print(f"   [simulate] would send {cmd} to {ip}"); self._sim_set(ip, want); return True

    def pose(self, ip):
        return np.zeros(6) if self.sim else nova.get_pose(ip)


def leave_drag(rob, ip, log=print):
    """Drag -> motors hold (StopDrag). If that fails: DisableRobot -> brakes hold. Returns a status string."""
    try:
        if rob.mode(ip) != 6:
            return "not in drag mode"
    except DashboardError as e:
        log(f"   mode read failed ({e}); sending StopDrag anyway")
    try:
        if rob.change(ip, "StopDrag()", 5, timeout=5.0):
            return "StopDrag ok: motors hold the pose"
    except Exception as e:
        log(f"   StopDrag error: {e}")
    try:
        if rob.change(ip, "DisableRobot()", 4, timeout=5.0):
            return "StopDrag FAILED -> DisableRobot ok: brakes hold the pose"
    except Exception as e:
        log(f"   DisableRobot error: {e}")
    return "COULD NOT LEAVE DRAG MODE: press the arm's end button briefly or use the e-stop"


# ------------------------------------------------------------------ watchdog (separate process)
def watchdog(parent_pid, hb_file, ips, simulate):
    rob = Robot(simulate)
    def log(m):
        with open(WD_LOG, "a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {m}\n")
    log(f"started for parent {parent_pid}, arms {ips}, simulate={simulate}")
    while True:
        alive = True
        try: os.kill(parent_pid, 0)
        except ProcessLookupError: alive = False
        except PermissionError: pass
        if not os.path.exists(hb_file):
            if not alive:
                log("heartbeat file removed and parent gone: parent exited cleanly"); return
            # the file vanished while the parent still runs (e.g. deleted by hand): keep guarding
            log("heartbeat file missing but the parent is ALIVE: recreating it and continuing to guard")
            try: open(hb_file, "w").close()
            except OSError: pass
            time.sleep(0.3); continue
        age = time.time() - os.path.getmtime(hb_file)
        if not alive or age > HB_STALE:
            log(f"parent {'DEAD' if not alive else f'silent for {age:.1f} s'}: leaving drag mode")
            for ip in ips:
                log(f"{ip}: {leave_drag(rob, ip, log)}")
            try: os.remove(hb_file)
            except OSError: pass
            return
        time.sleep(0.3)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["right", "left", "both"], default="right")
    ap.add_argument("--stop", action="store_true", help="only stop drag mode on every arm that is in it")
    ap.add_argument("--simulate", action="store_true", help="send nothing to the robot (tests the flow and the watchdog)")
    ap.add_argument("--watchdog", nargs=2, metavar=("PARENT_PID", "HB_FILE"), help=argparse.SUPPRESS)
    ap.add_argument("--ips", nargs="*", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.watchdog:
        watchdog(int(a.watchdog[0]), a.watchdog[1], a.ips, a.simulate); return
    rob = Robot(a.simulate)
    names = ["right", "left"] if a.arm == "both" or a.stop else [a.arm]
    if a.stop:
        for n in names: print(f"[{n}] {leave_drag(rob, ARMS[n])}")
        return
    if a.simulate: print("SIMULATION: nothing is sent to the robot\n")

    # heartbeat file + watchdog, BEFORE anything is enabled or made compliant
    hb_dir = os.path.join(HB_DIR, "simulate") if a.simulate else HB_DIR       # tests never share files with real sessions
    os.makedirs(hb_dir, exist_ok=True)
    hb_file = os.path.join(hb_dir, f".drag_heartbeat_{os.getpid()}")
    open(hb_file, "w").close()
    stop_hb = threading.Event()
    def beat():
        while not stop_hb.is_set():
            try: os.utime(hb_file)
            except OSError: pass
            stop_hb.wait(HB_PERIOD)
    threading.Thread(target=beat, daemon=True).start()
    wd = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--watchdog", str(os.getpid()), hb_file,
                           "--ips", *[ARMS[n] for n in names]] + (["--simulate"] if a.simulate else []),
                          start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"watchdog running (pid {wd.pid}): if this script dies, it takes the arm out of drag mode within {HB_STALE:.0f} s")

    cleaned = []
    def cleanup(*_):
        if cleaned: return
        cleaned.append(True)
        for n in names:
            try: print(f"\n[{n}] {leave_drag(rob, ARMS[n])}")
            except Exception as e: print(f"\n[{n}] leaving drag mode failed: {e} - the watchdog will retry")
        stop_hb.set()
        try: os.remove(hb_file)          # tells the watchdog we exited cleanly
        except OSError: pass
    atexit.register(cleanup)
    def on_signal(signum, _frame):
        raise SystemExit(f"signal {signal.Signals(signum).name}")       # -> atexit cleanup leaves drag mode
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, on_signal)            # explicit: also when started with Ctrl+C ignored (background)

    print(__doc__.split("CAUTION:")[1].strip().replace("\n", " "), "\n")
    for n in names:
        ip = ARMS[n]; m = rob.mode(ip)
        print(f"[{n}] {ip}: mode {m} ({MODES.get(m, '?')})")
        if m == 9:
            sys.exit(f"[{n}] arm in ERROR: {errors(ip)[:200]} -- clear it on the controller first")
        if m == 6:
            print(f"[{n}] already in drag mode"); continue
        if m == 4:
            if input(f"[{n}] enable this arm? type 'enable': ").strip() != "enable": sys.exit("not enabled")
            if not rob.change(ip, "EnableRobot()", 5):
                sys.exit(f"[{n}] did not reach enabled/idle (mode {rob.mode(ip)})")
            print(f"[{n}] enabled (motors hold the pose)")
        elif m != 5:
            sys.exit(f"[{n}] must be disabled (4) or enabled/idle (5), is {m} ({MODES.get(m, '?')})")
        if input(f"[{n}] hold the arm, then type 'drag' to make it compliant: ").strip() != "drag":
            sys.exit("drag mode not started (the arm stays enabled: motors hold it)")
        if not rob.change(ip, "StartDrag()", 6, timeout=5.0):
            sys.exit(f"[{n}] StartDrag failed (mode {rob.mode(ip)}): {'' if a.simulate else errors(ip)[:200]}")
        print(f"[{n}] DRAG MODE: move it by hand")

    done = threading.Event()
    threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
    print("\nENTER = leave drag mode (motors hold the pose)\n")
    while not done.is_set():
        line = []
        for n in names:
            try:
                m = rob.mode(ARMS[n]); p = rob.pose(ARMS[n])
                line.append(f"{n}: {MODES.get(m, m)}  xyz {np.round(p[:3], 1)} mm")
            except Exception as e:
                line.append(f"{n}: read failed ({type(e).__name__})")
        print("\r" + " | ".join(line) + " " * 10, end="", flush=True)
        done.wait(1.0)
    cleanup()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C")          # atexit cleanup leaves drag mode
