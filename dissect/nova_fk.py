"""Nova 2 forward kinematics of every joint frame (for drawing the arm links).

Joint origins from Dobot's URDF (dobot_rviz/nova2_robot.urdf), as in the lab branch's
nova2_slave_control/kinematics.py (giakhuyendihoc). Joints in degrees, positions in m.
"""
import numpy as np

_JOINTS = [((0.0, 0.0, 0.2234), (0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (1.5708, 1.5708, 0.0)),
           ((-0.28, 0.0, 0.0), (0.0, 0.0, 0.0)), ((-0.22501, 0.0, 0.1175), (0.0, 0.0, -1.5708)),
           ((0.0, -0.12, 0.0), (1.5708, 0.0, 0.0)), ((0.0, 0.088004, 0.0), (-1.5708, 0.0, 0.0))]


def _rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def _ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def _rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _origin(xyz, rpy):
    T = np.eye(4); T[:3, :3] = _rz(rpy[2]) @ _ry(rpy[1]) @ _rx(rpy[0]); T[:3, 3] = xyz; return T


_ORIGINS = [_origin(*j) for j in _JOINTS]


def joint_frames(q_deg):
    """4x4 frames of joints 1..6 (after their rotation) in the base frame; the last one is the flange."""
    T, out = np.eye(4), []
    for o, a in zip(_ORIGINS, np.radians(q_deg)):
        Rz = np.eye(4); Rz[:3, :3] = _rz(a); T = T @ o @ Rz; out.append(T.copy())
    return out
