"""Robot calibration maths: pivot (knife tip in the flange), blade orientation, hand-eye (base <- camera)."""
import numpy as np


def pivot(Ts):
    """Ts: flange poses (4x4, base frame) all touching ONE fixed point with different orientations.
    Solves R_i p_tip + t_i = p_world. Returns p_tip (flange frame), p_world (base), per-pose residual [m]."""
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in Ts])
    b = np.hstack([-T[:3, 3] for T in Ts])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = (A @ x - b).reshape(-1, 3)
    return x[:3], x[3:], np.linalg.norm(r, axis=1)


def rigid_fit(P, Q):
    """Kabsch/Umeyama without scale: R, t minimising |R P_i + t - Q_i|. Returns 4x4 and residuals [m]."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))       # 3x3 only
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = cq - R @ cp
    return T, np.linalg.norm(P @ R.T + T[:3, 3] - Q, axis=1)


def knife_in_flange(T_flange_ref, p_tip, R_knife_ref=np.eye(3)):
    """Knife body frame in the flange frame, from one taught pose where the knife body axes were
    aligned with R_knife_ref (base frame): default = edge along base +x, tool axis along base +z."""
    T = np.eye(4); T[:3, :3] = T_flange_ref[:3, :3].T @ R_knife_ref; T[:3, 3] = p_tip
    return T
