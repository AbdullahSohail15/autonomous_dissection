"""Dobot Nova 2 dashboard helpers (port 29999), shared by drag_mode.py, jog.py and calibrate_gui.py.

The dashboard can drop a connection (empty reply) when several programs talk to it at once (e.g. the calibration
window polling the pose while drag_mode.py sends a command). Read-only commands are retried; state-changing
commands go through change_state(), which checks the robot mode before re-sending anything.
"""
import socket, time

ARMS = {"right": "192.168.5.2", "left": "192.168.5.1"}
MODES = {1: "init", 2: "brake open", 3: "power off", 4: "disabled", 5: "enabled/idle", 6: "drag (hand-guiding)",
         7: "running", 8: "recording", 9: "ERROR", 10: "paused", 11: "jogging"}


class DashboardError(RuntimeError):
    pass


def _once(ip, cmd, timeout):
    with socket.create_connection((ip, 29999), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall(cmd.encode()); data, t0 = b"", time.monotonic()
        while b";" not in data and time.monotonic() - t0 < timeout:
            chunk = s.recv(4096)
            if not chunk: break
            data += chunk
    r = data.decode(errors="ignore").strip()
    if not r:
        raise DashboardError(f"{cmd}: empty reply (dashboard busy or connection dropped)")
    head = r.split(",", 1)[0].strip()
    if not head.lstrip("-").isdigit():
        raise DashboardError(f"{cmd}: unexpected reply {r[:120]!r}")
    body = r[r.index("{") + 1:r.rindex("}")] if "{" in r and "}" in r else ""
    return int(head), body


def dash(ip, cmd, timeout=5.0, retries=3):
    """Send one dashboard command -> (code, body). Retries on transport errors / empty replies.
    Use change_state() instead for EnableRobot / DisableRobot / StartDrag / StopDrag."""
    last = None
    for k in range(retries):
        try:
            return _once(ip, cmd, timeout)
        except (OSError, DashboardError) as e:
            last = e; time.sleep(0.3 * (k + 1))
    raise DashboardError(f"{cmd}: no valid reply after {retries} tries ({last})")


def mode(ip):
    return int(dash(ip, "RobotMode()")[1])


def wait_mode(ip, want, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            m = mode(ip)
        except DashboardError:
            time.sleep(0.3); continue
        if m == want: return True
        if m == 9: return False
        time.sleep(0.3)
    return False


def change_state(ip, cmd, want, timeout=15.0, attempts=2):
    """Send a state-changing command and confirm the resulting mode. Re-sends only if the mode shows it did not
    take effect (never blindly). Returns True when mode == want."""
    for _ in range(attempts):
        if mode(ip) == want:
            return True
        try:
            _once(ip, cmd, 5.0)
        except (OSError, DashboardError):
            pass                                   # the command may or may not have arrived: check the mode
        if wait_mode(ip, want, timeout):
            return True
        if mode(ip) == 9:
            return False
    return False


def errors(ip):
    return dash(ip, "GetErrorID()")[1].replace("\n", " ").replace("\t", "")
