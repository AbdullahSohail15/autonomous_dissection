"""LEFT gripper holds the sponge next to the cut line while the RIGHT knife cuts; two-arm collision check of the whole plan.

Grasp point G: on the sponge top, `off` mm beside the cut line (on the left arm's side), at a fraction f of A->B.
Left steps (pose in the LEFT base, tip in the RIGHT base for drawing):
  [joint move to the bent-elbow park if the left arm is stretched]  -> wrist: jaws straight down, jaw width along the line
  -> open -> approach 15 mm above G -> down to PINCH mm into the foam -> close -> lift 2 mm (tension)
  ... right cut ...
  -> open -> lift 20 mm -> close
Collision: every step is simulated (joints from the controller IK, wrist angles), the moving arm interpolated in 8 samples
against the other arm's capsules (dissect/collision.py). Required gaps: instrument tip/wrist vs tip/wrist >= 3 mm,
any other instrument part >= 10 mm, anything involving a Nova link or the drive box >= 30 mm.
"""
import numpy as np
from dissect import nova, nova_fk, instrument_fk as IFK, collision as COL
from dissect.dobot import ARMS, dash

PARK_J = [67.225670, 33.896442, 89.982735, -123.746239, -67.198593, 37.849888]      # lab left teleop start
PINCH, TENSION, APPROACH, RELEASE_UP = 0.003, 0.002, 0.015, 0.020
OFFSETS = (0.011, 0.013, 0.015, 0.020)
FRACTIONS = (0.5, 0.35, 0.65, 0.2, 0.8)
WAIT_UP = 0.040                     # the knife waits this high above the sponge while the left grasps
SPEED_L, SPEED_L_SLOW = 5, 3
GAP_TIP, GAP_INSTR, GAP_BIG = 0.003, 0.010, 0.030
SMALL, INSTR = {"wrist", "tip"}, {"shaft", "wrist", "tip"}
OPEN_PCT = 70.0
YAWS = (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100)          # left flange turns about the vertical tried [deg]


def required(na, nb):
    if na in SMALL and nb in SMALL: return GAP_TIP
    if na in INSTR and nb in INSTR: return GAP_INSTR
    return GAP_BIG


def worst_gap(caps_a, caps_b):
    """(margin = gap - required, gap, name a, name b) of the worst pair."""
    best = (np.inf, 0, "", "")
    for na, p0, p1, ra in caps_a:
        for nb, s0, s1, rb in caps_b:
            g = COL.seg_seg(p0, p1, s0, s1) - ra - rb
            m = g - required(na, nb)
            if m < best[0]: best = (m, g, na, nb)
    return best


def ik_chain(ip, poses, j0, min_j3=8.0, min_j5=5.0, max_step=20.0):
    """Controller IK, each target seeded with the previous solution. Returns the joint list."""
    out, j_prev = [], list(j0)
    for what, pose in poses:
        code, body = dash(ip, "InverseSolution(" + ",".join(f"{v:.4f}" for v in pose) + ",0,0,1," +
                          ",".join(f"{v:.4f}" for v in j_prev) + ")")
        j = [float(v) for v in body.split(",")] if code == 0 and body else []
        if not j or not any(j): raise RuntimeError(f"left '{what}': no IK solution")
        if abs(j[4]) < min_j5 or abs(j[2]) < min_j3: raise RuntimeError(f"left '{what}': singular (J3 {j[2]:.0f}, J5 {j[4]:.0f})")
        if np.max(np.abs(np.array(j) - j_prev)) > max_step: raise RuntimeError(f"left '{what}': joint jump")
        out.append(j); j_prev = j
    return out


def simulate(plan, start, T_rl, signs=(1, 1, 1)):
    """start = {arm: dict(q, w, open)}. Walk the plan; return (worst margin, gap, step text, part a, part b)."""
    st = {a: dict(v) for a, v in start.items()}
    to_r = {"right": np.eye(4), "left": T_rl}

    def caps(a, q, w, op):
        c = COL.capsules(a, q, w, to_r[a], signs if a == "right" else (1, 1, 1))
        if op: c = [(n, p0, p1, r + (0.004 if n == "tip" else 0)) for n, p0, p1, r in c]      # open jaws are wider
        return c
    worst = (np.inf, 0, "start", "", "")
    for s in plan:
        a = s.get("arm", "right"); o = "left" if a == "right" else "right"
        q0, w0, op = np.array(st[a]["q"]), np.array(st[a]["w"]), st[a]["open"]
        q1 = np.array(s["j"]) if "j" in s else q0
        w1 = np.array(s["angles"]) if s["kind"] == "wrist" else w0
        if s["kind"] == "grip": op = op or s["open"] > 0
        if s["kind"] in ("confirm",): continue
        co = caps(o, st[o]["q"], st[o]["w"], st[o]["open"])
        for t in np.linspace(0, 1, 9):
            m = worst_gap(caps(a, q0 + t * (q1 - q0), tuple(w0 + t * (w1 - w0)), op), co) if a == "right" else \
                worst_gap(co, caps(a, q0 + t * (q1 - q0), tuple(w0 + t * (w1 - w0)), op))
            if m[0] < worst[0]:
                pa, pb = (m[2], m[3])
                worst = (m[0], m[1], s["what"], pa, pb)
        st[a]["q"], st[a]["w"] = list(q1), tuple(w1)
        if s["kind"] == "grip": st[a]["open"] = s["open"] > 0
    return worst


def left_steps(cut, G_r, wL_tgt, R_L, jL0, park_j, wL_now, T_lr):
    """Grasp (pre) and release (post) steps for grasp point G (right base)."""
    T_rl = np.linalg.inv(T_lr)
    n_r = cut.n
    to_l = lambda p: (T_lr @ np.r_[p, 1])[:3]
    off = IFK.flange_to_tip("left", *wL_tgt)[:3, 3]
    pre, post, ref = [], [], None
    if park_j is not None:
        pre.append(dict(arm="left", kind="joint", what="left: joint move to the bent-elbow posture", pose=list(park_j), j=list(park_j)))
    ref = nova.get_pose(ARMS["left"])
    if park_j is not None:
        ref = np.array([float(v) for v in dash(ARMS["left"], "PositiveSolution(" + ",".join(f"{v:.4f}" for v in park_j) + ",0,0)")[1].split(",")[:6]])

    last = {"tip": None}

    def mov(lst, what, tip_r, spd):
        nonlocal ref
        if last["tip"] is None:                          # where the tip is when the first MovL starts (after the wrist turn)
            last["tip"] = (T_rl @ np.r_[(nova.pose_to_T(ref) @ np.r_[off, 1])[:3], 1])[:3]
        d = np.linalg.norm(tip_r - last["tip"]); n = int(np.ceil(d / 0.030)) if d > 0.030 else 1
        for k in range(1, n + 1):                        # long travel: <= 30 mm segments
            t = last["tip"] + (tip_r - last["tip"]) * k / n
            T = np.eye(4); T[:3, :3] = R_L; T[:3, 3] = to_l(t) - R_L @ off
            pose = nova.unwrap_pose(nova.T_to_pose(T), ref); ref = pose
            lst.append(dict(arm="left", kind="arm", what=what if k == n else f"{what} (via {k}/{n})", pose=pose, speed=spd, tip=t))
        last["tip"] = tip_r
    if max(abs(a - b) for a, b in zip(wL_tgt, wL_now)) > 1.0:
        pre.append(dict(arm="left", kind="wrist", what="left wrist: jaws straight down, along the line", angles=tuple(wL_tgt)))
    pre.append(dict(arm="left", kind="grip", what="left: open the jaws", open=OPEN_PCT))
    mov(pre, f"left: approach {APPROACH * 1e3:.0f} mm above the grasp point", G_r + APPROACH * n_r, SPEED_L)
    mov(pre, f"left: down {PINCH * 1e3:.0f} mm into the foam", G_r - PINCH * n_r, SPEED_L_SLOW)
    pre.append(dict(arm="left", kind="grip", what="left: CLOSE (grasp the foam)", open=0.0))
    mov(pre, f"left: lift {TENSION * 1e3:.0f} mm (hold)", G_r - (PINCH - TENSION) * n_r, SPEED_L_SLOW)
    pre.append(dict(arm="left", kind="confirm", what="CHECK the left grip",
                    msg="CHECK: is the LEFT gripper holding the foam beside the line (orange circle), jaws closed along the line, "
                        "clear of the knife?  GO = yes, start cutting;  X = no, abort (STOP first if it must not stay)"))
    post.append(dict(arm="left", kind="grip", what="left: open (release)", open=OPEN_PCT))
    mov(post, f"left: lift {RELEASE_UP * 1e3:.0f} mm away", G_r + RELEASE_UP * n_r, SPEED_L)
    post.append(dict(arm="left", kind="grip", what="left: close the jaws", open=0.0))
    return pre, post


def plan_assist(cut, right_steps, jR0, wR0):
    """Insert the left grasp into the right plan. Returns (plan, info) or raises with the reason."""
    ipL = ARMS["left"]
    T_rl = np.array(cut.d["result"]["T_right_left"]); T_lr = np.linalg.inv(T_rl)
    qL = [float(v) for v in dash(ipL, "GetAngle()")[1].split(",")]
    wL_now = tuple(float(v) for v in cut.lwrist.angles()[:3]) if cut.lwrist is not None else (0.0, 0.0, 0.0)
    if cut.lwrist is None: raise RuntimeError("no left wrist connection (CAN)")
    park_j = None
    if abs(qL[2]) < 30:                                  # stretched: go to the bent-elbow park first
        pS = np.array([float(v) for v in dash(ipL, "PositiveSolution(" + ",".join(f"{v:.4f}" for v in PARK_J) + ",0,0)")[1].split(",")[:6]])
        TS = nova.pose_to_T(pS); cL = (T_lr @ np.r_[cut.c, 1])[:3]
        offc = IFK.flange_to_tip("left", *wL_now)[:3, 3]
        toward = -cL[:2] / np.linalg.norm(cL[:2])
        T = np.eye(4); T[:3, :3] = TS[:3, :3]; T[:3, 3] = np.r_[cL[:2] + 0.05 * toward, cL[2] + 0.06] - TS[:3, :3] @ offc
        park_j = ik_chain(ipL, [("park", nova.unwrap_pose(nova.T_to_pose(T), pS))], PARK_J, max_step=60)[0]
        R_L, jL_seed = nova_fk.joint_frames(park_j)[-1][:3, :3], park_j
    else:
        R_L, jL_seed = nova_fk.joint_frames(qL)[-1][:3, :3], qL
    R_L0 = R_L
    errs = []
    for yaw_deg in YAWS:
        R_L = IFK.rz(np.radians(yaw_deg)) @ R_L0         # turn the left instrument's approach about the vertical
        T_fl = np.eye(4); T_fl[:3, :3] = R_L
        u = cut.B - cut.A; L = np.linalg.norm(u); u /= L
        left_base_r = T_rl[:3, 3]
        side = np.cross(cut.n, u); side /= np.linalg.norm(side)
        if (left_base_r - cut.c) @ side < 0: side = -side                       # the left arm's side of the line first
        best = None
        for s_u in (u, -u):
            ang, ax, hd = IFK.align_blade("left", T_fl, T_lr[:3, :3] @ s_u, edge_axis=(0, 1, 0), start=wL_now,
                                          down=-(T_lr[:3, :3] @ cut.n))
            if best is None or ax + hd < best[1] + best[2]: best = (ang, ax, hd)
        wL_tgt, ax, hd = best
        if ax > 5 or hd > 8:
            errs.append(f"turn {yaw_deg:+d}: jaws cannot point down along the line"); continue
        # right plan split: prep (up to and including the CHECK pause) / cut
        k = next((i + 1 for i, s in enumerate(right_steps) if s["kind"] == "confirm"), 0)
        r_prep, r_cut = right_steps[:k], right_steps[k:]
        start = dict(right=dict(q=list(jR0), w=tuple(wR0), open=False), left=dict(q=list(qL), w=wL_now, open=False))
        for off, sd in [(o, sg) for o in OFFSETS for sg in (1, -1)]:
            for f in FRACTIONS:
                G = cut.A + f * L * u + off * sd * side
                if not cut.inside(G, 0.004): continue
                try:
                    pre, post = left_steps(cut, G, wL_tgt, R_L, jL_seed, park_j, wL_now, T_lr)
                    movs = [s for s in pre + post if s["kind"] == "arm"]
                    js = ik_chain(ipL, [(s["what"], s["pose"]) for s in movs], jL_seed)
                    for s, j in zip(movs, js): s["j"] = j
                except RuntimeError as e:
                    errs.append(f"turn {yaw_deg:+d}, {off * 1e3:.0f} mm/{f:.2f}: {e}"); continue
                plan = r_prep + pre + r_cut + post
                m = simulate(plan, start, T_rl, cut.signs)
                if m[0] >= 0:
                    return plan, dict(G=G, off=off, f=f, side="left arm's" if sd > 0 else "knife's", gap=m[1], pair=(m[3], m[4]), at=m[2], wL=wL_tgt, park=park_j is not None, turn=yaw_deg)
                errs.append(f"turn {yaw_deg:+d}, {off * 1e3:.0f} mm/{f:.2f}: collision at '{m[2]}' (right {m[3]} - left {m[4]} {m[1] * 1e3:.0f} mm)")
    raise RuntimeError("no safe grasp point (" + (f"{len(errs)} tried: " + "; ".join(sorted(errs, key=lambda e: -float(e.rsplit(" ", 2)[-2]) if e.endswith("mm)") else 1e9)[:3]) if errs else
                                                   "none fits on the sponge beside this line") + ")")
