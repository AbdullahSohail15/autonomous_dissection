"""Two-arm collision check with capsules (segments with a radius), in the RIGHT-arm base frame (m).

Each arm: Nova links (joint origins from the URDF FK, radius 55 mm), the instrument drive box (flange -> box end,
45 mm), the shaft (box end -> wrist, 5 mm) and the wrist + jaws / blade (wrist -> clevis -> tip, 6 mm). The left arm is
mapped with right <- left (calib/diag_corners.yaml). gap() = smallest surface distance between any part of one arm and
any part of the other (negative = overlap).
"""
import numpy as np
from dissect import nova_fk, instrument_fk as IFK

R_LINK, R_BOX, R_SHAFT, R_TIP = 0.055, 0.045, 0.005, 0.004     # tip: knife cap / closed jaws
BOX_LEN = 0.1845
BOX_SIGN = {"right": -1.0, "left": +1.0}
MOUNT = {"right": np.array([0, 20.68, 31.85]) * 1e-3, "left": np.array([0, -20.68, 31.85]) * 1e-3}


def capsules(arm, q_deg, wrist=(0.0, 0.0, 0.0), T_to_right=np.eye(4), signs=(1, 1, 1)):
    """[(name, p0, p1, radius)] for one arm."""
    to = lambda p: (T_to_right @ np.r_[p, 1])[:3]
    frames = nova_fk.joint_frames(q_deg); Tf = frames[-1]
    pts = [np.zeros(3)] + [F[:3, 3] for F in frames]
    caps = [(f"link{i}", to(pts[i]), to(pts[i + 1]), R_LINK) for i in range(len(pts) - 1)
            if np.linalg.norm(pts[i + 1] - pts[i]) > 1e-4]
    sg, m = BOX_SIGN[arm], MOUNT[arm]
    box_end = (Tf @ np.r_[sg * BOX_LEN, m[1], m[2], 1])[:3]
    F1, F2, F3, F4 = [Tf @ F for F in IFK.chain(arm, *wrist, signs=signs)]
    caps += [("box", to(Tf[:3, 3]), to(box_end), R_BOX), ("shaft", to(box_end), to(F2[:3, 3]), R_SHAFT),
             ("wrist", to(F2[:3, 3]), to(F3[:3, 3]), R_TIP), ("tip", to(F3[:3, 3]), to(F4[:3, 3]), R_TIP)]
    return caps


def seg_seg(p1, q1, p2, q2):
    """Closest distance between segments [p1, q1] and [p2, q2]."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12: return float(np.linalg.norm(r))
    if a < 1e-12: s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12: t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2; den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0: t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1: t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def gap(caps_a, caps_b):
    """(smallest surface distance [m], name in A, name in B)."""
    best = (np.inf, "", "")
    for na, p0, p1, ra in caps_a:
        for nb, s0, s1, rb in caps_b:
            g = seg_seg(p0, p1, s0, s1) - ra - rb
            if g < best[0]: best = (g, na, nb)
    return best
