"""Diagonal-corner calibration (user's procedure, 2026-12-10). NO camera, read-only (one GetPose per arm).

Round 1: right tip on corner P, left tip on the diagonally opposite corner Q  ->  python3 scripts/diag_corners.py --round 1
Round 2: swapped: right tip on Q, left tip on P                               ->  python3 scripts/diag_corners.py --round 2
Third corner (one of the two not touched yet), any arm:                           python3 scripts/diag_corners.py --third right
Solve:                                                                            python3 scripts/diag_corners.py --solve
The third corner fixes which of the two mirror rectangles is real, and measures both edge lengths (no ruler).
Each arm then knows both ends of the diagonal (P, Q) in its own base -> sponge top centre (midpoint) and diagonal
direction; the two arms share P and Q -> right base <- left base (rotation about the vertical + translation, both
bases z up). Tip = GetPose x CAD tip offset (Omar's FK note, da Vinci wrist straight). Result: calib/diag_corners.yaml
"""
import argparse, os, sys, time
import numpy as np, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from dissect import nova
from dissect.dobot import ARMS, MODES, mode

OUT = os.path.join(ROOT, "calib", "diag_corners.yaml")
CFG = yaml.safe_load(open(os.path.join(ROOT, "config", "task.yaml")))
WHERE = {1: {"right": "P", "left": "Q"}, 2: {"right": "Q", "left": "P"}}


def record(d, rnd):
    rec = {}
    for arm in ("right", "left"):
        ip = ARMS[arm]; m = mode(ip)
        pose = nova.get_pose(ip)                       # enabled and holding: one encoder reading is exact
        tip = np.array(CFG["instrument_cad"]["tip_straight_mm"][arm]) * 1e-3
        p = (nova.pose_to_T(pose) @ np.r_[tip, 1.0])[:3]
        rec[arm] = dict(corner=WHERE[rnd][arm], pose=pose.tolist(), tip_base_m=p.tolist(), mode=int(m), tip_flange_m=tip.tolist())
        print(f"{arm:5s} arm (mode {m} {MODES.get(m, '?')}): on corner {WHERE[rnd][arm]}  flange {np.round(pose, 2)}  "
              f"-> tip {np.round(p * 1e3, 1)} mm in the {arm} base")
    d[f"round{rnd}"] = dict(arms=rec, recorded=time.strftime("%Y-%m-%d %H:%M:%S"))
    yaml.safe_dump(d, open(OUT, "w"), sort_keys=False, default_flow_style=None)
    print(f"saved round {rnd} -> {OUT}")


def record_third(d, arm):
    ip = ARMS[arm]; pose = nova.get_pose(ip)
    tip = np.array(CFG["instrument_cad"]["tip_straight_mm"][arm]) * 1e-3
    p = (nova.pose_to_T(pose) @ np.r_[tip, 1.0])[:3]
    d.setdefault("third", {})[arm] = dict(pose=pose.tolist(), tip_base_m=p.tolist(), mode=int(mode(ip)),
                                          recorded=time.strftime("%Y-%m-%d %H:%M:%S"))
    yaml.safe_dump(d, open(OUT, "w"), sort_keys=False, default_flow_style=None)
    print(f"{arm} arm on the third corner: tip {np.round(p * 1e3, 1)} mm in the {arm} base -> saved")


def third_corner(d, res):
    """With P, Q (diagonal) and a third corner T: mirror sign, edge lengths, right-angle check, 4th corner."""
    out = {}
    for arm, t in d.get("third", {}).items():
        P, Q, T = np.array(res[arm]["P_m"]), np.array(res[arm]["Q_m"]), np.array(t["tip_base_m"])
        u, v = (P - T)[:2], (Q - T)[:2]
        ang = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        # which side of the diagonal P->Q is T on (seen from above): + = left
        side = np.sign(np.cross(np.r_[(Q - P)[:2], 0], np.r_[(T - P)[:2], 0])[2])
        L, W = sorted([np.linalg.norm(u), np.linalg.norm(v)], reverse=True)
        out[arm] = dict(third_side=int(side), edge_P_mm=float(np.linalg.norm(u) * 1e3), edge_Q_mm=float(np.linalg.norm(v) * 1e3),
                        angle_deg=float(ang), height_vs_diag_mm=float((T[2] - 0.5 * (P[2] + Q[2])) * 1e3),
                        fourth_corner_m=(P + Q - T).tolist(), L_mm=float(L * 1e3), W_mm=float(W * 1e3))
        print(f"[{arm:5s}] third corner: edges {np.linalg.norm(u) * 1e3:.1f} mm (to P) and {np.linalg.norm(v) * 1e3:.1f} mm (to Q), "
              f"angle {ang:.1f} deg (90 expected), height vs P/Q {out[arm]['height_vs_diag_mm']:+.1f} mm, "
              f"on the {'LEFT' if side > 0 else 'RIGHT'} of P->Q; 4th corner {np.round((P + Q - T) * 1e3, 1)} mm")
    return out


def solve(d):
    r1, r2 = d["round1"]["arms"], d["round2"]["arms"]
    pts = {arm: {r1[arm]["corner"]: np.array(r1[arm]["tip_base_m"]), r2[arm]["corner"]: np.array(r2[arm]["tip_base_m"])}
           for arm in ("right", "left")}
    res = {}
    for arm in ("right", "left"):
        P, Q = pts[arm]["P"], pts[arm]["Q"]
        c, v = 0.5 * (P + Q), Q - P
        yaw = np.arctan2(v[1], v[0])
        T = np.eye(4); T[:3, :3] = nova.rz(yaw); T[:3, 3] = c          # frame D: top centre, x along P->Q, z up
        res[arm] = dict(P_m=P.tolist(), Q_m=Q.tolist(), centre_m=c.tolist(), diagonal_yaw_deg=float(np.degrees(yaw)),
                        diagonal_mm=float(np.linalg.norm(v) * 1e3), height_difference_mm=float(abs(v[2]) * 1e3),
                        T_base_diag=T.tolist())
    T_rl = np.array(res["right"]["T_base_diag"]) @ np.linalg.inv(np.array(res["left"]["T_base_diag"]))
    resid = {k: float(np.linalg.norm((T_rl @ np.r_[pts["left"][k], 1])[:3] - pts["right"][k]) * 1e3) for k in ("P", "Q")}
    for arm in ("right", "left"):
        r = res[arm]
        print(f"[{arm:5s}] sponge top centre {np.round(np.array(r['centre_m']) * 1e3, 1)} mm (in the {arm} base), diagonal P->Q "
              f"{r['diagonal_mm']:.1f} mm at yaw {r['diagonal_yaw_deg']:.1f} deg, height difference P/Q {r['height_difference_mm']:.1f} mm")
    print(f"right base <- left base: translation {np.round(T_rl[:3, 3] * 1e3, 1)} mm, rotation about z "
          f"{np.degrees(np.arctan2(T_rl[1, 0], T_rl[0, 0])):.1f} deg")
    print(f"check - left-arm corners mapped into the right base vs the right arm's own: P {resid['P']:.1f} mm, Q {resid['Q']:.1f} mm")
    print(f"check - diagonal length: right {res['right']['diagonal_mm']:.1f} mm vs left {res['left']['diagonal_mm']:.1f} mm "
          f"(difference {abs(res['right']['diagonal_mm'] - res['left']['diagonal_mm']):.1f} mm)")
    third = third_corner(d, res)
    d["result"] = dict(arms=res, T_right_left=T_rl.tolist(), residual_mm=resid, third_corner=third,
                       frame="D: centre of the sponge top (midpoint of diagonal P-Q), x along P->Q, z up (base z)",
                       solved=time.strftime("%Y-%m-%d %H:%M:%S"))
    yaml.safe_dump(d, open(OUT, "w"), sort_keys=False, default_flow_style=None)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=[1, 2]); ap.add_argument("--solve", action="store_true")
    ap.add_argument("--third", choices=["right", "left"], help="record this arm's tip on a third corner")
    a = ap.parse_args()
    d = yaml.safe_load(open(OUT)) if os.path.exists(OUT) else {}
    if a.round: record(d, a.round)
    if a.third: record_third(d, a.third)
    if a.solve: solve(d)
    if not (a.round or a.solve or a.third): ap.print_help()
