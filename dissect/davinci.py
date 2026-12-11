"""da Vinci instrument wrist (roll, pitch, yaw) over CAN, for the autonomous cut.

Reuses the lab's own code from nova2-dual-arm-teleop (davinci_instrument_control): the measured conversion scales and
verified motor signs (orientation_kinematics.joint_angles_to_motor_coordinates) and the pitch->yaw tendon decoupling
(decouple_control.DecoupleControl). Centres are 0 (the boards' encoders are reset to the centres by the lab's
calibration, as in right_gripper_node.py). Boards: right A 0x0A (yaw + grasp), B 0x0B (pitch + roll); left 0x08 / 0x09.

    w = Wrist("right"); w.start()
    w.angles()                 -> (roll, pitch, yaw) [deg] decoded from the encoders, and the grasp preload
    w.move_to(0, 20, 0)        -> slow interpolated move (default 10 deg/s), confirmed on the encoders
    w.stop()                   -> hold the current position

The grasp preload is kept as it is (the closed jaws hold the knife cap). Limits: roll +-90, pitch +-60, yaw +-60 deg
(tighter than the lab's 300/65/87.5). Refuses to start if another program is commanding the boards.
"""
import os, sys, threading, time
import numpy as np
import can

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nova2-dual-arm-teleop", "ros2_ws", "src",
                   "davinci_instrument_control")
sys.path.insert(0, LAB)
from davinci_instrument_control.decouple_control import DecoupleControl                       # noqa: E402
from davinci_instrument_control import orientation_kinematics as OK                           # noqa: E402

BOARDS = {"right": (0x0A, 0x0B), "left": (0x08, 0x09)}
LIMITS = {"roll": 90.0, "pitch": 60.0, "yaw": 60.0}
POS, SET, SET_SLOW = 0x0500, 0x0600, 0x0400
CLOSED_PRELOAD, OPEN_PRELOAD = 20.0, -75.0
UNLOCK = 0x1000                                               # unlock_rotation (lab can_utils)                     # lab gripper nodes


class Wrist:
    def __init__(self, arm="right", channel="can0"):
        self.arm = arm; self.a_id, self.b_id = BOARDS[arm]
        self.bus = can.interface.Bus(channel=channel, interface="socketcan")
        self.dc = DecoupleControl()
        self.pos = {self.a_id: None, self.b_id: None}; self.t = {self.a_id: 0.0, self.b_id: 0.0}
        self.foreign_cmds = 0
        self.lock = threading.Lock(); self.running = True
        self.cmd = None                                   # last commanded (roll, pitch, yaw)

    # ---------- reading
    def _reader(self):
        while self.running:
            m = self.bus.recv(0.1)
            if m is None or m.dlc != 8: continue
            cmd, bid = m.arbitration_id & 0xFF00, m.arbitration_id & 0xFF
            if bid not in self.pos: continue
            if cmd == POS:
                p = (int.from_bytes(m.data[0:4], "big", signed=True), int.from_bytes(m.data[4:8], "big", signed=True))
                with self.lock: self.pos[bid], self.t[bid] = p, time.monotonic()
            elif cmd in (SET, SET_SLOW):
                self.foreign_cmds += 1                     # somebody else commands this instrument

    def start(self, check_s=1.0):
        threading.Thread(target=self._reader, daemon=True).start()
        time.sleep(check_s)
        if any(v is None for v in self.pos.values()):
            raise RuntimeError(f"no position frames from boards 0x{self.a_id:02X}/0x{self.b_id:02X}: instrument boards off?")
        if self.foreign_cmds:
            raise RuntimeError("another program is commanding this instrument (gripper node / teleop?): stop it first")
        r, p, y, _ = self.angles(); self.cmd = (r, p, y)
        # after a power-cycle the boards come up with rotation LOCKED and ignore position commands (lab calibration.py
        # unlocks first): unlock both boards, holding the current position
        self._send(r, p, y, self.angles()[3])
        for bid in (self.a_id, self.b_id):
            self.bus.send(can.Message(arbitration_id=UNLOCK | bid, data=bytes(8), is_extended_id=True))
        time.sleep(0.2)
        return self

    def counts(self):
        with self.lock:
            if any(time.monotonic() - t > 0.5 for t in self.t.values()):
                raise RuntimeError("instrument position frames are stale")
            return (*self.pos[self.a_id], *self.pos[self.b_id])

    def angles(self):
        """(roll, pitch, yaw) [deg] and grasp preload, decoded exactly as the lab node encodes them."""
        a0, a1, b0, b1 = self.counts()
        a0d, a1d = a0 - self.dc.pitch_coupling_ratio * b0, a1 + self.dc.pitch_coupling_ratio * b0    # undo the decoupling
        yaw_u, preload = (a0d - a1d) / 2.0, -(a0d + a1d)
        return (OK.ROLL_MOTOR_SIGN * b1 * OK.ROLL_DEG_PER_UNIT, OK.PITCH_MOTOR_SIGN * b0 * OK.PITCH_DEG_PER_UNIT,
                OK.YAW_MOTOR_SIGN * yaw_u * OK.YAW_DEG_PER_UNIT, preload)

    # ---------- commanding
    def _targets(self, roll, pitch, yaw, preload):
        yaw_u, pitch_off, roll_off = OK.joint_angles_to_motor_coordinates(roll, pitch, yaw)
        a0, a1, b0, b1 = self.dc.process_angle(angle=float(yaw_u), preload=float(preload), pos_B_0=pitch_off,
                                               pos_B_1=roll_off, verbose=False)
        return int(a0), int(a1), int(b0), int(b1)          # centres are 0 after the lab's calibration

    def _send(self, roll, pitch, yaw, preload):
        a0, a1, b0, b1 = self._targets(roll, pitch, yaw, preload)
        self.bus.send(can.Message(arbitration_id=SET | self.a_id, data=a0.to_bytes(4, "big", signed=True) + a1.to_bytes(4, "big", signed=True), is_extended_id=True))
        self.bus.send(can.Message(arbitration_id=SET | self.b_id, data=b0.to_bytes(4, "big", signed=True) + b1.to_bytes(4, "big", signed=True), is_extended_id=True))

    def move_to(self, roll, pitch, yaw, speed=10.0, tol=2.5, timeout=20.0, stop_event=None):
        """Interpolated move at `speed` deg/s (0.2 deg steps), preload unchanged; waits until the encoders arrive."""
        for name, v in (("roll", roll), ("pitch", pitch), ("yaw", yaw)):
            if abs(v) > LIMITS[name]: raise ValueError(f"{name} {v:.1f} deg exceeds the limit +-{LIMITS[name]:.0f}")
        preload = self.angles()[3]
        start = np.array(self.cmd if self.cmd is not None else self.angles()[:3]); goal = np.array([roll, pitch, yaw], float)
        n = max(1, int(np.ceil(np.abs(goal - start).max() / 0.2)))
        dt = 0.2 / speed
        for k in range(1, n + 1):
            if stop_event is not None and stop_event.is_set(): self.stop(); raise RuntimeError("wrist move stopped")
            q = start + (goal - start) * k / n
            self._send(*q, preload); self.cmd = tuple(q); time.sleep(dt)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            r, p, y, _ = self.angles()
            if max(abs(r - roll), abs(p - pitch), abs(y - yaw)) <= tol: return (r, p, y)
            if time.monotonic() - t0 > 2.0 and max(abs(r - start[0]), abs(p - start[1]), abs(y - start[2])) < 0.5 \
                    and np.abs(goal - start).max() > 3.0:
                raise RuntimeError("the da Vinci wrist motors do not respond (encoders did not change): "
                                   "is the instrument motor power on?")
            time.sleep(0.05)
        raise RuntimeError(f"wrist did not reach ({roll:.1f}, {pitch:.1f}, {yaw:.1f}); now {np.round(self.angles()[:3], 1)}")

    def grasp(self, open_percent, speed=40.0, timeout=10.0, stop_event=None):
        """LEFT gripper only: open_percent 0 = closed (preload 20), 100 = open (-75), as the lab's gripper node maps it.
        Orientation is held at the last command. Never on the right arm (its jaws hold the knife cap)."""
        if self.arm != "left": raise RuntimeError("grasp() is only allowed on the left gripper (the right jaws hold the knife)")
        op = float(np.clip(open_percent, 0.0, 100.0))
        goal = CLOSED_PRELOAD + (OPEN_PRELOAD - CLOSED_PRELOAD) * op / 100.0
        r, p, y = self.cmd if self.cmd is not None else self.angles()[:3]
        pre0 = self.angles()[3]
        n = max(1, int(np.ceil(abs(goal - pre0) / 1.0))); dt = 1.0 / speed
        for k in range(1, n + 1):
            if stop_event is not None and stop_event.is_set(): self.stop(); raise RuntimeError("grasp stopped")
            self._send(r, p, y, pre0 + (goal - pre0) * k / n); time.sleep(dt)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if abs(self.angles()[3] - goal) <= 4.0: break
            time.sleep(0.05)
        return self.angles()[3]               # closing on foam may stop short of the goal: that is the grip

    def stop(self):
        """Hold where it is now."""
        r, p, y, pre = self.angles(); self._send(r, p, y, pre); self.cmd = (r, p, y)

    def close(self):
        self.running = False; time.sleep(0.15); self.bus.shutdown()
