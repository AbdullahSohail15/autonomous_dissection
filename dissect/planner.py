"""Knife trajectory for a straight cut between two points on the foam top (frame-agnostic).

Everything is in the FOAM frame F: origin at the centre of the top face, z out of the foam (up),
x along its long edge, metres. A backend maps F to its world (SOFA world, or the Nova 2 base).

Knife body frame (same as the SOFA scalpel, sofa_twin_cluster/scenes/tools.py): the tool runs along
body -z (tip below the wrist), the blade is a plate in body x-z, flat faces +-y, cutting edge facing +x.
For a cut along unit vector u the edge leads: body x = cos(t) u + sin(t) z, body z = cos(t) z - sin(t) u
(t = tilt back from vertical), body y = z x x (horizontal, normal to the cut plane).
"""
from dataclasses import dataclass, field
import numpy as np


def knife_rotation(u, tilt):
    u = np.asarray(u, float); u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    xb = np.cos(tilt) * u + np.sin(tilt) * z
    zb = np.cos(tilt) * z - np.sin(tilt) * u
    return np.column_stack([xb, np.cross(zb, xb), zb])


def min_jerk(a, b, v_peak, dt):
    """Samples from a to b (excluding a) with a min-jerk profile whose peak speed is v_peak."""
    L = np.linalg.norm(b - a)
    if L < 1e-9:
        return np.empty((0, 3))
    T = max(1.875 * L / v_peak, dt)
    s = np.arange(1, int(np.ceil(T / dt)) + 1) * dt / T
    s = np.clip(s, 0, 1); s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return a + s[:, None] * (b - a)


@dataclass
class Plan:
    t: np.ndarray                  # (N,) s
    tip: np.ndarray                # (N, 3) knife tip in F
    rot: np.ndarray                # (3, 3) knife body rotation in F (constant during the task)
    phase: np.ndarray              # (N,) phase index into `phases`
    phases: list = field(default_factory=list)
    waypoints: dict = field(default_factory=dict)

    def segment(self, name):
        k = self.phases.index(name); m = self.phase == k
        return self.t[m], self.tip[m]


def plan_cut(p0, p1, foam_size, cfg):
    """p0, p1: cut start/end on the top face, F coords [m] (z ignored). foam_size: (L, W, H) [m].
    cfg: the `cut` section of config/task.yaml. Raises ValueError if the cut is unsafe or degenerate."""
    mm = 1e-3
    p0 = np.array([p0[0], p0[1], 0.0]); p1 = np.array([p1[0], p1[1], 0.0])
    L, W, H = foam_size
    lim = np.array([L / 2, W / 2]) - cfg["edge_margin_mm"] * mm
    for name, p in (("start", p0), ("end", p1)):
        if np.any(np.abs(p[:2]) > lim):
            raise ValueError(f"cut {name} {np.round(p[:2] / mm, 1)} mm is outside the top face minus the margin "
                             f"(|x| <= {lim[0] / mm:.1f}, |y| <= {lim[1] / mm:.1f} mm)")
    if np.linalg.norm(p1 - p0) < 3 * mm:
        raise ValueError("cut shorter than 3 mm")
    depth = cfg["depth_mm"] * mm
    if not 0 < depth < H - 2 * mm:
        raise ValueError(f"cut depth {depth / mm:.1f} mm must be > 0 and leave 2 mm of the {H / mm:.1f} mm foam")
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    R = knife_rotation(u, np.radians(cfg["tilt_deg"]))
    z = np.array([0.0, 0.0, 1.0]); dt = 1.0 / cfg["rate_hz"]
    wp = {"hover": p0 + cfg["hover_mm"] * mm * z, "entry": p0 + cfg["entry_mm"] * mm * z,
          "start": p0 - depth * z, "end": p1 - depth * z, "exit": p1 + cfg["hover_mm"] * mm * z}
    segs = [("approach", wp["hover"], wp["entry"], cfg["v_travel_mm_s"]),
            ("plunge", wp["entry"], wp["start"], cfg["v_plunge_mm_s"]),
            ("cut", wp["start"], wp["end"], cfg["v_cut_mm_s"]),
            ("retract", wp["end"], wp["exit"], cfg["v_retract_mm_s"])]
    tips, ph = [wp["hover"][None]], [0]
    for k, (name, a, b, v) in enumerate(segs):
        s = min_jerk(a, b, v * mm, dt); tips.append(s); ph += [k] * len(s)
    tip = np.vstack(tips)
    return Plan(np.arange(len(tip)) * dt, tip, R, np.array(ph), [s[0] for s in segs], wp)


def to_world(plan, T_world_foam):
    """Tip positions and knife rotation in a world frame given the 4x4 foam pose."""
    Rw, tw = T_world_foam[:3, :3], T_world_foam[:3, 3]
    return plan.tip @ Rw.T + tw, Rw @ plan.rot
