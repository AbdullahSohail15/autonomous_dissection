"""Capture synchronised stereo pairs from the two EMEET S600 cameras.

    python3 scripts/stereo_capture.py                 # 3 pairs at 1920x1080 into captures/stereo/
    python3 scripts/stereo_capture.py --n 20 --live   # live preview; SPACE saves a pair, q quits (for calibration)

Cameras are found by USB path, not /dev/videoN (the numbers change across reboots).
"""
import argparse, glob, os, time, threading, cv2

def find_by_name(name):
    """Return /dev/video indices (capture nodes) whose card name contains `name`, sorted by USB path."""
    out = []
    for dev in sorted(glob.glob("/sys/class/video4linux/video*")):
        if name not in open(f"{dev}/name").read(): continue
        if open(f"{dev}/index").read().strip() != "0": continue      # skip the metadata node
        out.append((os.path.realpath(f"{dev}/device"), int(dev.rsplit("video", 1)[1])))
    return [i for _, i in sorted(out)]

class Grabber(threading.Thread):
    """Reads frames continuously so .latest() is always the newest frame (with its timestamp)."""
    def __init__(self, idx, w, h):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.t, self.n, self.run_ = None, 0.0, 0, True
        self.lock = threading.Lock()
    def run(self):
        while self.run_:
            if not self.cap.grab(): continue
            t = time.monotonic(); ok, f = self.cap.retrieve()
            if ok:
                with self.lock: self.frame, self.t, self.n = f, t, self.n + 1
    def latest(self):
        with self.lock: return self.frame, self.t
    def stop(self): self.run_ = False; self.join(1); self.cap.release()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--live", action="store_true")
    ap.add_argument("--w", type=int, default=1920); ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "captures", "stereo"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = find_by_name("EMEET")
    print("EMEET capture nodes:", idx, "(first = cam A, second = cam B; left/right is decided in calibration)")
    gs = [Grabber(i, a.w, a.h) for i in idx[:2]]
    for g in gs: g.start()
    time.sleep(2.0)
    n0 = [g.n for g in gs]; time.sleep(2.0)
    print("fps:", [round((g.n - n) / 2.0, 1) for g, n in zip(gs, n0)])
    saved, dts = 0, []
    while saved < a.n:
        (fa, ta), (fb, tb) = gs[0].latest(), gs[1].latest()
        if a.live:
            v = cv2.resize(cv2.hconcat([fa, fb]), None, fx=0.4, fy=0.4)
            cv2.imshow("stereo (SPACE save, q quit)", v); k = cv2.waitKey(1) & 0xFF
            if k == ord("q"): break
            if k != ord(" "): continue
        else: time.sleep(0.5)
        s = time.strftime("%Y%m%d_%H%M%S") + f"_{saved:03d}"
        cv2.imwrite(f"{a.out}/{s}_A.png", fa); cv2.imwrite(f"{a.out}/{s}_B.png", fb)
        dts.append(abs(ta - tb) * 1e3); saved += 1
        print(f"saved pair {s}  |dt| = {dts[-1]:.1f} ms")
    for g in gs: g.stop()
    if dts: print(f"pairs: {saved}, frame-time offset mean {sum(dts)/len(dts):.1f} ms, max {max(dts):.1f} ms")
