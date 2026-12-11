"""Plunge-force test: the knife goes straight DOWN into the sponge in ONE continuous constant-speed MovL while the rig
load cells (10 Hz) and the arm's real-time stream (125 Hz: flange pose, controller TCP-force estimate, joint currents)
are logged. Then hold, retract at the same speed, lift. Output real/force_tests/<time>/: log.csv, plot.png, summary.txt.

    python3 scripts/plunge_force.py                       # sponge centre, depth = min(15 mm, sponge height - 5 mm), 2 mm/s
    python3 scripts/plunge_force.py --depth 10 --speed 1 --offset 5 -8     # 5 mm / -8 mm from the centre (right base x, y)
    python3 scripts/plunge_force.py --check-only          # plan + IK, no motion

Sequence (RIGHT arm only; close scene3d.py first: it holds the camera and polls the arms):
 1 measure the sponge (stereo + SAM, dissect/sponge_detect.py)          4 air test: 15 mm straight down above the point at
 2 lift the knife to 40 mm above the sponge if lower                      the test speed -> real speed -> SpeedL scaled
 3 wrist: blade straight down (instrument_fk.point_down)                  to the target speed
 5 to 5 mm above the point, settle, TARE the load cells
 6 PLUNGE (one MovL) to -depth, hold 1.5 s, RETRACT (one MovL) to +5 mm, lift to +30 mm
Safety: depth capped at sponge height - 5 mm; every pose IK-checked (|J3| >= 8, |J5| >= 5); speed capped at 5 mm/s;
the plunge is stopped (ResetRobot) if the load-cell total exceeds --max-counts or the stream goes stale; Ctrl+C stops.
"""
import argparse, csv, os, socket, struct, sys, threading, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from dissect import nova, instrument_fk as IFK
from dissect.dobot import ARMS, dash, mode
from dissect.loadcells import LoadCells
import goto_corners as GC

IP = ARMS["right"]


class Feedback(threading.Thread):
    """Port 30004, 1440-byte V3 packets (offsets as the lab's disable_both_arms.py / Dobot dobot_api MyType)."""
    def __init__(self, ip):
        super().__init__(daemon=True)
        self.sock = socket.create_connection((ip, 30004), timeout=2)
        self.rows = []; self.lock = threading.Lock(); self.running = True; self.last = None
    def run(self):
        buf = bytearray()
        while self.running:
            try: chunk = self.sock.recv(4096)
            except socket.timeout: continue
            if not chunk: break
            buf.extend(chunk)
            while len(buf) >= 1440:
                p = bytes(buf[:1440]); del buf[:1440]
                if struct.unpack_from("<q", p, 0)[0] != 1440 or struct.unpack_from("<Q", p, 48)[0] != 0x123456789ABCDEF:
                    buf.clear(); break                                   # misaligned: resync on the next packet
                r = (time.monotonic(), np.array(struct.unpack_from("<6d", p, 624)),      # ToolVectorActual (flange pose)
                     np.array(struct.unpack_from("<6d", p, 720)),                        # TCP force (controller)
                     np.array(struct.unpack_from("<6d", p, 528)))                        # joint currents
                with self.lock: self.rows.append(r); self.last = r
    def stop(self): self.running = False; self.sock.close()


def movl(ip, pose, speed_l=None, timeout=120.0):
    """One MovL (+ optional per-move SpeedL %) and Sync; returns the Sync reply."""
    cmd = "MovL(" + ",".join(f"{v:.4f}" for v in pose) + (f",SpeedL={int(speed_l)}" if speed_l else "") + ")"
    with socket.create_connection((ip, 30003), timeout=10) as s:
        s.sendall(cmd.encode()); code, text = GC._reply(s, 10)
        if code != 0: raise RuntimeError(f"MovL rejected ({text}): {cmd}")
        s.sendall(b"Sync()"); return GC._reply(s, timeout)


def ik_ok(poses, j0):
    jp = j0
    for what, pose in poses:
        code, body = dash(IP, "InverseSolution(" + ",".join(f"{v:.4f}" for v in pose) + ",0,0,1," + ",".join(f"{v:.4f}" for v in jp) + ")")
        j = [float(v) for v in body.split(",")] if code == 0 and body else []
        if not j or not any(j): raise RuntimeError(f"'{what}': no IK solution")
        if abs(j[2]) < 8 or abs(j[4]) < 5: raise RuntimeError(f"'{what}': near a singularity (J3 {j[2]:.0f}, J5 {j[4]:.0f})")
        if np.abs(np.array(j) - jp).max() > 25: raise RuntimeError(f"'{what}': joint jump")
        jp = j


def two_segment(x, y):
    """Best breakpoint of a continuous 2-segment linear fit -> (x_break, slope1, slope2)."""
    best = None
    for k in range(5, len(x) - 5):
        xb = x[k]; A = np.c_[np.ones_like(x), x, np.maximum(x - xb, 0)]
        c, res, *_ = np.linalg.lstsq(A, y, rcond=None); sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]: best = (sse, xb, c[1], c[1] + c[2])
    return best[1:] if best else (np.nan, np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=float, default=15.0, help="plunge depth below the sponge top [mm] (capped)")
    ap.add_argument("--speed", type=float, default=2.0, help="plunge speed [mm/s] (max 5)")
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), help="point = sponge centre + (dx, dy) [mm], right base")
    ap.add_argument("--max-counts", type=float, default=400000, help="stop the plunge above this load-cell total [counts]")
    ap.add_argument("--no-detect", action="store_true", help="use the saved sponge (calib/sponge_top.yaml)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--live", action="store_true", help="live plot window (force vs time and vs depth)")
    ap.add_argument("--record", help="with --live: record the live chart to this .mp4")
    a = ap.parse_args()
    speed = min(a.speed, 5.0)
    if mode(IP) != 5: sys.exit("right arm must be enabled and idle (mode 5)")
    from dissect.davinci import Wrist
    w = Wrist("right").start()
    lc = LoadCells(history=50000); lc.start(); time.sleep(1.0)
    if lc.latest() is None: sys.exit("no load-cell data (ESP32 /dev/ttyACM2)")
    if not a.no_detect:
        from dissect import sponge_detect
        print("measuring the sponge ...", flush=True); d = sponge_detect.detect()
        print(f"  sponge {d['size_mm'][0]:.0f} x {d['size_mm'][1]:.0f} mm, {d['height_m'] * 1e3:.0f} mm tall")
    sp = yaml.safe_load(open(os.path.join(ROOT, "calib", "sponge_top.yaml")))
    C = np.array(sp["top_corners_m"]); H = float(sp.get("height_m", 0.02))
    n = np.cross(C[1] - C[0], C[2] - C[0]); n /= np.linalg.norm(n); n = n if n[2] > 0 else -n
    c = C.mean(0); pt = c + np.r_[np.array(a.offset) * 1e-3, 0]; pt = pt - ((pt - c) @ n) * n
    depth = min(a.depth, H * 1e3 - 5.0)
    if depth < 2: sys.exit(f"sponge too thin for a plunge ({H * 1e3:.0f} mm)")
    print(f"point {np.round(pt * 1e3, 1)} mm (right base), depth {depth:.1f} mm, target {speed:.1f} mm/s")
    cur = nova.get_pose(IP); T = nova.pose_to_T(cur); R = T[:3, :3]
    j0 = [float(v) for v in dash(IP, "GetAngle()")[1].split(",")]
    w0 = w.angles()[:3]
    ang, resid = IFK.point_down("right", T, start=w0, use_roll=False)
    if resid > 2: ang, resid = IFK.point_down("right", T, start=w0, use_roll=True)
    if resid > 3: sys.exit(f"the wrist cannot point the blade down from this arm orientation ({resid:.0f} deg)")
    off0, off = IFK.flange_to_tip("right", *w0)[:3, 3], IFK.flange_to_tip("right", *ang)[:3, 3]
    tip0 = (T @ np.r_[off0, 1])[:3]
    poses, ref = [], cur
    def P(what, tip, o):
        nonlocal ref
        pose = GC.flange_for_tip(tip, R, o, ref); ref = pose; poses.append((what, pose)); return pose
    safe = c[2] + 0.040
    p_lift = P("lift", np.r_[tip0[:2], max(tip0[2], safe)], off0)
    p_over = []
    start = (nova.pose_to_T(p_lift) @ np.r_[off, 1])[:3]; tgt = pt + 0.025 * n
    k = max(1, int(np.ceil(np.linalg.norm(tgt - start) / 0.03)))
    for i in range(1, k + 1): p_over.append(P(f"travel {i}/{k}", start + (tgt - start) * i / k, off))
    p_air = P("air test end (10 mm above)", pt + 0.010 * n, off)
    p_pre = P("5 mm above", pt + 0.005 * n, off)
    p_bot = P(f"bottom ({depth:.1f} mm deep)", pt - depth * 1e-3 * n, off)
    p_up = P("retract (5 mm above)", pt + 0.005 * n, off)
    p_out = P("lift 30 mm", pt + 0.030 * n, off)
    ik_ok(poses, j0)
    print(f"plan OK: {len(poses)} poses IK-checked; wrist -> {np.round(ang, 1)} (blade {resid:.1f} deg from vertical)")
    if a.check_only:
        w.close(); lc.close(); return
    fb = Feedback(IP); fb.start()
    marks = []
    live = None
    if a.live:
        import matplotlib; matplotlib.use("TkAgg"); import matplotlib.pyplot as plt
        plt.ion(); fig, ax = plt.subplots(1, 2, figsize=(13, 5)); fig.canvas.manager.set_window_title("plunge force (live)")
        l_ft, = ax[0].plot([], [], lw=1.5); ax0b = ax[0].twinx(); l_dt, = ax0b.plot([], [], color="gray", lw=1)
        l_fd, = ax[1].plot([], [], ".-", ms=4); ax[1].axvline(0, color="k", lw=0.5)
        ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("force [counts]"); ax0b.set_ylabel("depth below top [mm]")
        ax[1].set_xlabel("depth below the sponge top [mm]"); ax[1].set_ylabel("force [counts]")
        ax[1].set_title("force vs depth"); txt = fig.suptitle("")
        live = dict(plt=plt, fig=fig, ax=ax, ax0b=ax0b, l_ft=l_ft, l_dt=l_dt, l_fd=l_fd, txt=txt, t0=time.monotonic(),
                    rec=(dict(out=os.path.abspath(a.record), tmp=os.path.abspath(a.record) + ".avi", w=None, n=0) if a.record else None))
    def mark(name): marks.append((time.monotonic(), name)); print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
    stop_evt = threading.Event()
    done = threading.Event()

    def motion():
      try:
          dash(IP, "SpeedFactor(10)")
          mark("lift"); movl(IP, p_lift)
          mark("wrist: blade down"); w.move_to(*ang, speed=10.0)
          for p in p_over: movl(IP, p)
          # air test: 15 mm at SpeedFactor 1 + SpeedL 10 -> measure the real speed
          dash(IP, "SpeedFactor(1)"); t0 = time.monotonic(); mark("air speed test"); movl(IP, p_air, speed_l=10)
          with fb.lock: rows = [r for r in fb.rows if r[0] >= t0]
          z = np.array([r[1][2] for r in rows]); t = np.array([r[0] for r in rows])
          # speed over the whole move (packets arrive in bursts: no per-sample derivative): from 10 % to 90 % of the travel
          v_air = np.nan
          if len(z) > 10 and abs(z[-1] - z[0]) > 5:
              frac = (z - z[0]) / (z[-1] - z[0])
              ta, tb = t[np.argmax(frac > 0.1)], t[np.argmax(frac > 0.9)]
              if tb > ta: v_air = 0.8 * abs(z[-1] - z[0]) / (tb - ta)
          if not (0.2 <= v_air <= 30): raise RuntimeError(f"air test speed {v_air:.2f} mm/s is implausible: not plunging")
          speed_l = int(np.clip(round(10 * speed / v_air), 1, 100)) if np.isfinite(v_air) and v_air > 0 else 1
          print(f"  air test: {v_air:.2f} mm/s at SpeedL 10 -> SpeedL {speed_l} for {speed:.1f} mm/s")
          dash(IP, "SpeedFactor(10)"); movl(IP, p_pre); dash(IP, "SpeedFactor(1)")
          time.sleep(1.0); zero, sd = lc.tare(1.5); mark("tared")
          # guard: stop the arm if the load-cell total gets too large or stale
          def guard():
              while not stop_evt.is_set():
                  tot = lc.total()
                  if tot is None or abs(tot) > a.max_counts:
                      dash(IP, "ResetRobot()"); print(f"\nGUARD STOP: load-cell total {tot}", flush=True); stop_evt.set(); return
                  time.sleep(0.05)
          g = threading.Thread(target=guard, daemon=True); g.start()
          t_move = (depth + 5.0) / max(speed, 0.1)
          mark("PLUNGE"); movl(IP, p_bot, speed_l=speed_l, timeout=3 * t_move + 30)
          mark("hold"); time.sleep(1.5)
          mark("RETRACT"); movl(IP, p_up, speed_l=speed_l, timeout=3 * t_move + 30)
          mark("retracted"); stop_evt.set()
          dash(IP, "SpeedFactor(10)"); movl(IP, p_out); mark("done")
      except KeyboardInterrupt:
          dash(IP, "ResetRobot()"); print("Ctrl+C: arm stopped")
      except Exception as e:
          dash(IP, "ResetRobot()"); print(f"STOPPED: {e}", flush=True)
          try:                                   # never leave the knife in the foam: straight up, slowly
              time.sleep(0.5); dash(IP, "SpeedFactor(3)"); movl(IP, p_up); movl(IP, p_out); mark("recovered: knife lifted")
          except Exception as e2:
              print(f"RECOVERY LIFT FAILED: {e2} -> lift with U in the GUI or by hand guiding", flush=True)
      finally:
        done.set()

    threading.Thread(target=motion, daemon=True).start()
    try:
        while not done.is_set():
            if live: draw_live(live, fb, lc, marks, pt, n, off)
            time.sleep(0.2)
    except KeyboardInterrupt:
        dash(IP, "ResetRobot()"); print("Ctrl+C: arm stopped", flush=True); stop_evt.set()
    finally:
        stop_evt.set(); time.sleep(0.3); fb.stop()
        save(fb, lc, marks, pt, n, off, depth, speed, ang)
        w.close(); lc.close()
        if live:
            draw_live(live, fb, lc, marks, pt, n, off, final=True)
            r = live.get("rec")
            if r and r["w"] is not None:
                r["w"].release()
                fps = (r["n"] - 1) / max(r.get("t1", 1) - r.get("t0", 0), 1e-3) if r["n"] > 1 else 5
                import subprocess
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-r", f"{fps:.3f}", "-i", r["tmp"], "-c:v", "libx264", "-preset", "slow",
                                "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", r["out"]])
                if os.path.exists(r["out"]): os.remove(r["tmp"])
                print(f"chart video saved: {r['out']} ({r['n']} frames, {fps:.1f} fps real time)", flush=True)
            print("live plot: close its window to exit", flush=True)
            live["plt"].ioff(); live["plt"].show()


def draw_live(lv, fb, lc, marks, pt, n, off, final=False):
    with fb.lock: rows = list(fb.rows[-4000:])
    with lc.lock: L = list(lc.hist)
    if len(rows) < 2 or not L: lv["plt"].pause(0.01); return
    tz = np.array([r[0] for r in rows]); hz = np.array([(nova.pose_to_T(r[1]) @ np.r_[off, 1])[:3] @ n for r in rows]) - pt @ n
    tl = np.array([t for t, _, _ in L]); F = np.array([(c - lc.zero).sum() for _, _, c in L])
    k = tl >= tz[0]; tl, F = tl[k], F[k]
    if len(tl) == 0: lv["plt"].pause(0.01); return
    D = -np.interp(tl, tz, hz) * 1e3; t0 = lv["t0"]
    lv["l_ft"].set_data(tl - t0, F); lv["l_dt"].set_data(tz - t0, -hz * 1e3)
    tared = any(m == "tared" for _, m in marks)
    if tared:
        tt = [t for t, m in marks if m == "tared"][0]; s = tl >= tt
        lv["l_fd"].set_data(D[s], F[s])
    for a_ in (lv["ax"][0], lv["ax0b"], lv["ax"][1]): a_.relim(); a_.autoscale_view()
    phase = marks[-1][1] if marks else "-"
    lv["txt"].set_text(f"{phase}   depth {D[-1]:+.1f} mm   force {F[-1]:.0f} counts" + ("   (DONE)" if final else ""))
    if lv.get("rec") is not None:                       # record the chart: render now and keep the frame
        lv["fig"].canvas.draw()
        fr = np.asarray(lv["fig"].canvas.buffer_rgba())[..., :3]
        import cv2
        if lv["rec"]["w"] is None:
            h, w_ = fr.shape[:2]; lv["rec"]["size"] = (w_ // 2 * 2, h // 2 * 2)
            lv["rec"]["w"] = cv2.VideoWriter(lv["rec"]["tmp"], cv2.VideoWriter_fourcc(*"MJPG"), 5, lv["rec"]["size"])
        lv["rec"]["w"].write(cv2.cvtColor(np.ascontiguousarray(fr[:lv["rec"]["size"][1], :lv["rec"]["size"][0]]), cv2.COLOR_RGB2BGR))
        lv["rec"]["n"] += 1; lv["rec"].setdefault("t0", time.monotonic()); lv["rec"]["t1"] = time.monotonic()
    lv["fig"].canvas.draw_idle(); lv["plt"].pause(0.01)


def save(fb, lc, marks, pt, n, off, depth, speed, ang):
    out = os.path.join(ROOT, "real", "force_tests", time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out, exist_ok=True)
    with fb.lock: rows = list(fb.rows)
    with lc.lock: L = list(lc.hist)
    if not rows or not L: print("nothing logged"); return
    tz = np.array([r[0] for r in rows])
    tipz = np.array([(nova.pose_to_T(r[1]) @ np.r_[off, 1])[:3] @ n for r in rows]) - pt @ n          # height above the top
    phase_of = lambda t: ([m for tm, m in marks if tm <= t] or ["-"])[-1]
    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "phase", "tip_height_mm", "depth_mm", "loadcell_total"] + [f"lc{i}" for i in range(8)]
                    + ["robot_fz", "robot_fx", "robot_fy"] + [f"i{j}" for j in range(1, 7)])
        t00 = L[0][0]
        for t, _, cnt in L:
            if t < tz[0] or t > tz[-1]: continue
            h = float(np.interp(t, tz, tipz)) * 1e3; k = int(np.searchsorted(tz, t)); k = min(k, len(rows) - 1)
            d = cnt - lc.zero
            wr.writerow([f"{t - t00:.3f}", phase_of(t), f"{h:.3f}", f"{-h:.3f}", f"{d.sum():.0f}"] + [f"{v:.0f}" for v in d]
                        + [f"{rows[k][2][2]:.3f}", f"{rows[k][2][0]:.3f}", f"{rows[k][2][1]:.3f}"] + [f"{v:.3f}" for v in rows[k][3]])
    # analysis on the plunge
    tm = {m: t for t, m in marks}
    if "PLUNGE" not in tm: print(f"log saved: {out}"); return
    t1 = tm.get("hold", tz[-1])
    sel = [(t, c) for t, _, c in L if tm["PLUNGE"] <= t <= t1]
    td = np.array([t for t, _ in sel]); F = np.array([(c - lc.zero).sum() for _, c in sel])
    D = -np.interp(td, tz, tipz) * 1e3                                            # depth below the top [mm]
    ins = D > 0
    lines = [f"plunge at {np.round(pt * 1e3, 1)} mm, target depth {depth:.1f} mm, {speed:.1f} mm/s, wrist {np.round(ang, 1)}",
             f"samples in the plunge: {len(F)} (load cells 10 Hz)"]
    if ins.sum() > 12:
        xb, s1, s2 = two_segment(D[ins], F[ins])
        lines += [f"stiffness change (2-segment fit) at {xb:.1f} mm depth: slope {s1:.0f} -> {s2:.0f} counts/mm (x{s2 / s1 if s1 else np.nan:.1f})"]
        dF = np.diff(F[ins]); thr = 4 * np.median(np.abs(dF - np.median(dF))) / 0.6745 + 1
        drops = [(D[ins][i + 1], dF[i]) for i in range(len(dF)) if dF[i] < -thr]
        lines += ["force drops (puncture-like): " + (", ".join(f"{dd:.1f} mm ({v:.0f})" for dd, v in drops) if drops else "none")]
        lines += [f"peak force {F.max():.0f} counts at {D[int(np.argmax(F))]:.1f} mm"]
    else:
        lines += ["too few samples inside the sponge for the analysis"]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    try:
        from matplotlib.figure import Figure                     # no pyplot: does not disturb the live window
        fig = Figure(figsize=(13, 4.8)); ax = fig.subplots(1, 2)
        allt = np.array([t for t, _, _ in L]); allF = np.array([(c - lc.zero).sum() for _, _, c in L])
        k = (allt >= tz[0]) & (allt <= tz[-1])
        ax[0].plot(allt[k] - allt[k][0], allF[k], lw=1.5, label="load cells (sum)")
        ax2 = ax[0].twinx(); ax2.plot(tz - allt[k][0], -tipz * 1e3, color="gray", lw=1, label="knife depth")
        for tmk, m in marks: ax[0].axvline(tmk - allt[k][0], color="k", lw=0.5, alpha=0.4)
        ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("force [counts]"); ax2.set_ylabel("depth below top [mm]")
        ax[0].set_title("force and knife depth vs time")
        ax[1].plot(D, F, ".-", ms=4)
        if ins.sum() > 12 and np.isfinite(xb): ax[1].axvline(xb, color="r", ls="--", label=f"stiffness change {xb:.1f} mm")
        ax[1].axvline(0, color="k", lw=0.5); ax[1].set_xlabel("depth below the sponge top [mm]"); ax[1].set_ylabel("force [counts]")
        ax[1].set_title("plunge: force vs depth"); ax[1].legend(loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(out, "plot.png"), dpi=110)
    except Exception as e:
        lines.append(f"(plot failed: {e})")
    print("\n".join(lines)); print(f"saved: {out}/ (log.csv, plot.png, summary.txt)")


if __name__ == "__main__":
    main()
