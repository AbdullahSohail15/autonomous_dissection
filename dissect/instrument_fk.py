"""Flange -> instrument tip forward kinematics (Omar Abdelshafi Mohamed, "Forward Kinematics of the Dual-Arm Surgical
Instruments", Nov 2026). Dobot flange frame (Tool 0) {0} -> tip frame {4}; z4 points along the blade / jaws to the tip.
    0T4 = 0T1 * Rz(t1),(0,0,c) * Rx(t2),R(0,0,d) * Ry(t3),R(0,0,e)
Joints: t1 = instrument roll, t2 = wrist pitch, t3 = wrist yaw. The sign between the encoder angles (dissect/davinci.py)
and t1..t3 is NOT confirmed yet (lab robots.yaml: wrist_axis_signs null): config/task.yaml instrument_cad.wrist_signs.
"""
import numpy as np

A, B, C, D = 20.68e-3, 31.85e-3, 571.5e-3, 9.0e-3
E = {"right": 26.6e-3, "left": 9.6e-3}
T01 = {"right": np.array([[0, 0, -1, 0], [0, 1, 0, A], [1, 0, 0, B], [0, 0, 0, 1]], float),
       "left": np.array([[0, 0, 1, 0], [0, -1, 0, -A], [1, 0, 0, B], [0, 0, 0, 1]], float)}


def _T(R, p):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T


def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def flange_to_tip(arm, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, signs=(1, 1, 1)):
    t1, t2, t3 = np.radians([signs[0] * roll_deg, signs[1] * pitch_deg, signs[2] * yaw_deg])
    return (T01[arm] @ _T(rz(t1), [0, 0, C]) @ _T(rx(t2), rx(t2) @ [0, 0, D]) @ _T(ry(t3), ry(t3) @ [0, 0, E[arm]]))


if __name__ == "__main__":
    for arm in ("right", "left"):
        print(arm, "zero-angle tip (mm):", np.round(flange_to_tip(arm)[:3, 3] * 1e3, 2))
    # PDF eq. 38 check at a random pose
    t1, t2, t3 = np.radians([20.0, -30.0, 15.0]); c1, s1, c2, s2, c3, s3 = np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), np.cos(t3), np.sin(t3)
    eq38 = np.array([-571.5 - 9 * c2 - 26.6 * c2 * c3, 20.68 - 9 * c1 * s2 + 26.6 * s1 * s3 - 26.6 * c1 * s2 * c3,
                     31.85 + 9 * s1 * s2 + 26.6 * c1 * s3 + 26.6 * s1 * s2 * c3])
    print("right, (20, -30, 15) deg: chain", np.round(flange_to_tip('right', 20, -30, 15)[:3, 3] * 1e3, 3), "vs PDF eq.38", np.round(eq38, 3))


def chain(arm, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, signs=(1, 1, 1)):
    """Frames {1} (shaft start at the box), {2} (shaft end / pitch axis), {3} (yaw axis), {4} (tip) in the flange frame."""
    t1, t2, t3 = np.radians([signs[0] * roll_deg, signs[1] * pitch_deg, signs[2] * yaw_deg])
    F1 = T01[arm]; F2 = F1 @ _T(rz(t1), [0, 0, C]); F3 = F2 @ _T(rx(t2), rx(t2) @ [0, 0, D]); F4 = F3 @ _T(ry(t3), ry(t3) @ [0, 0, E[arm]])
    return F1, F2, F3, F4


def point_down(arm, T_base_flange, start=(0.0, 0.0, 0.0), signs=(1, 1, 1), limits=(90.0, 60.0, 60.0), use_roll=True):
    """Wrist angles (roll, pitch, yaw) [deg] that make the blade axis z4 point straight down (-z of the base),
    preferring small changes from `start`. Returns (angles, residual angle from vertical [deg])."""
    from scipy.optimize import minimize
    R = T_base_flange[:3, :3]
    def angle_from_down(x):
        z4 = R @ flange_to_tip(arm, *x, signs=signs)[:3, 2]
        return np.degrees(np.arccos(np.clip(-z4[2], -1, 1)))
    best = None
    seeds = [np.array(start, float)] + [np.array([r, p, y], float) for r in ((start[0],) if not use_roll else (start[0], -45, 45))
                                        for p in (-40, 0, 40) for y in (-40, 0, 40)]
    bounds = [(-limits[0], limits[0]) if use_roll else (start[0], start[0]), (-limits[1], limits[1]), (-limits[2], limits[2])]
    for x0 in seeds:
        f = lambda x: angle_from_down(x) ** 2 + 1e-3 * np.sum((np.asarray(x) - start) ** 2)
        r = minimize(f, np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds]), bounds=bounds, method="L-BFGS-B")
        if best is None or r.fun < best.fun: best = r
    return tuple(best.x), angle_from_down(best.x)


def align_blade(arm, T_base_flange, edge_dir, edge_axis=(0, 1, 0), start=(0.0, 0.0, 0.0), signs=(1, 1, 1),
                limits=(90.0, 60.0, 60.0), down=(0, 0, -1)):
    """Wrist angles that point the blade axis z4 along `down` AND turn the tip-frame axis `edge_axis` (where the cutting
    edge faces) towards the horizontal direction `edge_dir` (base frame). Returns (angles, axis error deg, heading error deg)."""
    from scipy.optimize import minimize
    R = T_base_flange[:3, :3]
    down = np.asarray(down, float) / np.linalg.norm(down)
    e = np.asarray(edge_dir, float); e = e - (e @ down) * down; e /= np.linalg.norm(e)
    ea = np.asarray(edge_axis, float) / np.linalg.norm(edge_axis)
    def errs(x):
        R4 = R @ flange_to_tip(arm, *x, signs=signs)[:3, :3]
        ax = np.degrees(np.arccos(np.clip(R4[:, 2] @ down, -1, 1)))
        h = R4 @ ea; h = h - (h @ down) * down
        hd = np.degrees(np.arccos(np.clip(h @ e / max(np.linalg.norm(h), 1e-9), -1, 1)))
        return ax, hd
    bounds = [(-limits[0], limits[0]), (-limits[1], limits[1]), (-limits[2], limits[2])]
    best = None
    for r0 in (-80, -40, 0, 40, 80):
        for p0 in (-45, 0, 45):
            for y0 in (-45, 0, 45):
                f = lambda x: sum(v ** 2 for v in errs(x)) + 1e-4 * np.sum((np.asarray(x) - start) ** 2)
                res = minimize(f, [r0, p0, y0], bounds=bounds, method="L-BFGS-B")
                if best is None or res.fun < best.fun: best = res
    ax, hd = errs(best.x)
    return tuple(float(v) for v in best.x), ax, hd
