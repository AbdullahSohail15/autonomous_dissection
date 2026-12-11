"""Rig load cells: the ESP32 (Espressif USB JTAG/serial, /dev/ttyACM2 on 2026-12-03) streams 8 channels.

Frame (47 bytes, 10 Hz), reverse-engineered 2026-12-03:
  AA 55 | type 01 | len 0x29 (41) | u32 time [ms] | u16 seq | u8 0xFF | u8 0x00 | u8 n=8 | 8 x i32 raw counts | u16 CRC
  CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 2..44 (type .. last channel).
Raw counts only: the count->newton scale is not known yet (calibrate with a known mass: scale_from_mass()).
"""
import glob, os, struct, threading, time
from collections import deque
import numpy as np

FRAME = 47


def crc16_ccitt(data):
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def find_port():
    """The ESP32 by USB vendor/model (ttyACM numbers change)."""
    for p in sorted(glob.glob("/dev/serial/by-id/*")):
        if "Espressif" in p:
            return os.path.realpath(p)
    return "/dev/ttyACM2"


def parse(buf):
    """Split a byte buffer into valid frames -> (list of (t_ms, seq, counts[8]), leftover bytes)."""
    out, i = [], 0
    while True:
        j = buf.find(b"\xaa\x55", i)
        if j < 0 or j + FRAME > len(buf):
            return out, buf[j:] if j >= 0 else b""
        f = buf[j:j + FRAME]
        if f[3] == 41 and crc16_ccitt(f[2:45]) in struct.unpack("<H", f[45:]) + struct.unpack(">H", f[45:]):
            t, seq = struct.unpack_from("<IH", f, 4)
            out.append((t, seq, np.array(struct.unpack_from("<8i", f, 13), float)))
            i = j + FRAME
        else:
            i = j + 1


class LoadCells(threading.Thread):
    """Background reader. tare() then delta() / total(); scale (N per count, per channel) if known."""

    def __init__(self, port=None, scale=None, history=600):
        super().__init__(daemon=True)
        import serial
        self.ser = serial.Serial(port or find_port(), 115200, timeout=0.2)
        self.scale = None if scale is None else np.asarray(scale, float)
        self.hist = deque(maxlen=history)      # (wall time, seq, counts)
        self.zero = np.zeros(8); self.lock = threading.Lock(); self.running = True; self.bad = 0

    def run(self):
        buf = b""
        while self.running:
            buf += self.ser.read(512)
            frames, buf = parse(buf)
            now = time.monotonic()
            with self.lock:
                for t, seq, c in frames:
                    self.hist.append((now, seq, c))

    def latest(self, max_age=0.5):
        with self.lock:
            if not self.hist or time.monotonic() - self.hist[-1][0] > max_age:
                return None                    # stale: treat as a fault
            return self.hist[-1][2].copy()

    def tare(self, seconds=1.0):
        time.sleep(seconds)
        with self.lock:
            now = time.monotonic()
            c = [h[2] for h in self.hist if now - h[0] <= seconds]
        if len(c) < 3:
            raise RuntimeError("no load-cell data for tare")
        self.zero = np.median(c, axis=0)
        return self.zero, np.std(c, axis=0)

    def delta(self):
        c = self.latest()
        return None if c is None else c - self.zero

    def total(self):
        """Sum of the tared channels: newtons if scaled, else raw counts. None if the stream is stale."""
        d = self.delta()
        if d is None:
            return None
        return float((d * self.scale).sum()) if self.scale is not None else float(d.sum())

    def filtered_total(self, n=3):
        """Median of the last n tared totals (rejects single-frame spikes; channel 8 is very noisy)."""
        with self.lock:
            if not self.hist or time.monotonic() - self.hist[-1][0] > 0.5:
                return None
            c = np.array([h[2] for h in list(self.hist)[-n:]]) - self.zero
        tot = (c * self.scale).sum(1) if self.scale is not None else c.sum(1)
        return float(np.median(tot))

    def noise_floor(self, seconds=2.0, n=3):
        """Std of filtered_total at rest (call after tare, robot still)."""
        vals, t0 = [], time.monotonic()
        while time.monotonic() - t0 < seconds:
            v = self.filtered_total(n)
            if v is not None: vals.append(v)
            time.sleep(0.1)
        return float(np.std(vals)) if len(vals) > 5 else float("nan")

    def close(self):
        self.running = False; self.join(1); self.ser.close()
