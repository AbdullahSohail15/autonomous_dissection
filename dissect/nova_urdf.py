"""Dobot Nova 2 URDF (visual meshes + FK) for the GUI, without SOFA.

Reads sofa_twin_cluster/assets/dobot_nova2/nova2_robot.urdf (official Dobot URDF + STL meshes, MIT).
link_poses(q_deg) -> [4x4 of base_link, Link1..Link6] in the arm base (m). Flange = Link6 frame.
"""
import os, xml.etree.ElementTree as ET
import numpy as np

ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sofa_twin_cluster", "assets", "dobot_nova2")


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class NovaURDF:
    def __init__(self, urdf=os.path.join(ASSET, "nova2_robot.urdf")):
        root = ET.parse(urdf).getroot()
        self.links, self.joints, self.meshes = ["base_link"], [], {}
        for j in root.findall("joint"):
            if j.get("type") != "revolute": continue
            o = j.find("origin")
            T = np.eye(4); T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy").split()])
            T[:3, 3] = [float(v) for v in o.get("xyz").split()]
            self.joints.append((T, np.array([float(v) for v in j.find("axis").get("xyz").split()])))
            self.links.append(j.find("child").get("link"))
        for link in root.findall("link"):
            m = link.find("visual/geometry/mesh")
            if m is not None:
                self.meshes[link.get("name")] = os.path.join(ASSET, "meshes", os.path.basename(m.get("filename")))

    def link_poses(self, q_deg):
        T, out = np.eye(4), [np.eye(4)]
        for (To, axis), a in zip(self.joints, np.radians(q_deg)):
            R = np.eye(4); R[:3, :3] = _axis_angle(axis, a); T = T @ To @ R; out.append(T.copy())
        return out
