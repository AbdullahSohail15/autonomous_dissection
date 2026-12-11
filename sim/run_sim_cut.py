"""Autonomous straight cut in the SOFA twin (sofa_twin_cluster live sim, coarse mesh, zero-width cutting).

    python3 sim/run_sim_cut.py --p0 -20 -8 --p1 20 8            # foam-frame mm on the top face
    python3 sim/run_sim_cut.py --p0 -20 -8 --p1 20 8 --full     # offline-resolution mesh (slow)

Plans with dissect/planner.py (same code and config/task.yaml as the real robot), maps the foam frame to
the SOFA world (top-face centre at (0, 0, rig TOP), x along the 86 mm edge), runs teleop/live_sim.py
--autopilot --geometric-cut headless (no forces are used: the blade edge cuts what it sweeps), then
reports tracking and how much of the line was cut.
"""
import argparse, os, sys, subprocess, time, yaml, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from dissect.planner import plan_cut, to_world
TWIN = os.path.realpath(os.path.join(ROOT, "..", "sofa_twin_cluster"))
SIM_FOAM = (0.086, 0.071, 0.021)          # rig.SPONGE_SIZE
SIM_TOP = 0.021                           # rig_tools.TOP

ap = argparse.ArgumentParser()
ap.add_argument("--p0", type=float, nargs=2, default=[-20, -8]); ap.add_argument("--p1", type=float, nargs=2, default=[20, 8])
ap.add_argument("--full", action="store_true"); ap.add_argument("--depth-mm", type=float)
ap.add_argument("--dir-window", type=float, default=0.5, help="cutter direction window [s] (slow cuts need > 0.1)")
ap.add_argument("--out", default=os.path.join(HERE, "outputs", time.strftime("cut_%Y%m%d_%H%M%S")))
a = ap.parse_args(); a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
if a.depth_mm: cfg["cut"]["depth_mm"] = a.depth_mm
plan = plan_cut(np.array(a.p0) * 1e-3, np.array(a.p1) * 1e-3, SIM_FOAM, cfg["cut"])
T = np.eye(4); T[2, 3] = SIM_TOP
tip_w, rot_w = to_world(plan, T)
apf = os.path.join(a.out, "autopilot.npz")
np.savez(apf, t=plan.t, tip=tip_w, rot=rot_w, phase=plan.phase, phases=np.array(plan.phases),
         p0=a.p0, p1=a.p1, cfg=yaml.safe_dump(cfg))
print(f"plan: {plan.t[-1]:.1f} s, phases {plan.phases}, depth {cfg['cut']['depth_mm']} mm, tilt {cfg['cut']['tilt_deg']} deg")
cmd = [os.path.expanduser("~/sofa/bin/sofa-python"), os.path.join(TWIN, "teleop", "live_sim.py"), "--autopilot", apf,
       "--no-pace", "--cut-dir-window", str(a.dir_window),
       "--geometric-cut", "--t-end", f"{plan.t[-1] + 1.0:.2f}", "--out", a.out] + (["--full"] if a.full else [])
t0 = time.time()
with open(os.path.join(a.out, "sim.log"), "w") as log:
    r = subprocess.run(cmd, cwd=TWIN, stdout=log, stderr=subprocess.STDOUT)
print(f"sim exit {r.returncode} after {time.time() - t0:.0f} s (log: {a.out}/sim.log)")
if r.returncode: sys.exit(r.returncode)

d = np.load(os.path.join(a.out, "sim.npz"), allow_pickle=True)
t = d["t"]; cmd_tip = d["blade_cmd"]
# actual blade tip = blade pose (pivot, quat) applied to the tip offset
pose = d["blade_pose"]                     # (N, 7): pivot xyz + quaternion (x, y, z, w)
def qrot(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
knife_tip = np.load(os.path.join(TWIN, "assets", "scalpel.npz"))["scalpel_tip"]
act = np.array([p[:3] + qrot(p[3:7]) @ knife_tip for p in pose])
err = np.linalg.norm(act - cmd_tip, axis=1) * 1e3
ph = np.interp(t, plan.t, plan.phase, right=len(plan.phases) - 1).round().astype(int)
print("phase      tip tracking error mean/max [mm]")
for k, n in enumerate(plan.phases):
    m = ph == k
    if m.any():
        print(f"{n:9s}  {err[m].mean():6.2f} / {err[m].max():6.2f}")
faces = d["faces_cut"] if "faces_cut" in d.files else None
print("cut faces at the end:", int(faces[-1]) if faces is not None else "n/a")
# cut extent along the line: points on the planned line that the actual tip passed below the surface
u = (np.array(a.p1) - np.array(a.p0)) * 1e-3; Lc = np.linalg.norm(u); u /= Lc
below = act[:, 2] < SIM_TOP - 0.001
s = (act[below, :2] - np.array(a.p0) * 1e-3) @ u
print(f"tip below the surface along the line: {max(0, s.min())*1e3:.1f} .. {min(Lc, s.max())*1e3:.1f} mm of {Lc*1e3:.1f} mm; "
      f"min tip z {(act[:, 2].min() - SIM_TOP)*1e3:.1f} mm (planned {-cfg['cut']['depth_mm']:.1f})")
# cut coverage along the line: tip position when each new face opened
p0m, u2 = np.array(a.p0) * 1e-3, u
new = np.flatnonzero(np.diff(faces)) + 1 if faces is not None else np.array([], int)
if len(new):
    along = (act[new, :2] - p0m) @ u2
    print(f"faces opened while the tip was {max(0, along.min())*1e3:.1f} .. {min(Lc, along.max())*1e3:.1f} mm along the line "
          f"(last at t = {t[new[-1]]:.1f} s)")
np.savez(os.path.join(a.out, "summary.npz"), t=t, act=act, cmd=cmd_tip, err_mm=err, phase=ph)
