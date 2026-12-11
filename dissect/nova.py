"""Dobot Nova 2 helpers: pose readback (dashboard GetPose), pose <-> matrix, ServoP streaming over ROS 2.

Pose = [x, y, z, rx, ry, rz] in mm and degrees (Dobot TCP/IP V3). Rotation convention ASSUMED:
R = Rz(rz) Ry(ry) Rx(rx) (fixed-axis X then Y then Z), the Dobot CR/Nova convention. The pivot
calibration checks it: a wrong convention gives a residual of millimetres instead of ~0.3 mm.
"""
import socket, time, math
import numpy as np

DASHBOARD_PORT = 29999


def rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_to_T(p):
    """[mm, deg] -> 4x4 in metres."""
    a = np.radians(p[3:6]); T = np.eye(4)
    T[:3, :3] = rz(a[2]) @ ry(a[1]) @ rx(a[0]); T[:3, 3] = np.asarray(p[:3], float) * 1e-3
    return T


def T_to_pose(T):
    R = T[:3, :3]
    ryv = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(ryv)) > 1e-6:
        rxv = math.atan2(R[2, 1], R[2, 2]); rzv = math.atan2(R[1, 0], R[0, 0])
    else:                                       # gimbal lock
        rxv = 0.0; rzv = math.atan2(-R[0, 1], R[1, 1])
    return np.r_[T[:3, 3] * 1e3, np.degrees([rxv, ryv, rzv])]


def unwrap_pose(p, ref):
    """Keep Euler angles continuous with a reference pose (avoid +-180 deg jumps in ServoP)."""
    p = np.array(p, float)
    p[3:] = ref[3:] + (p[3:] - ref[3:] + 180.0) % 360.0 - 180.0
    return p


def get_pose(ip, timeout=3.0):
    """Current TCP pose [mm, deg] from the dashboard (retries if the dashboard drops the connection)."""
    from .dobot import dash
    code, body = dash(ip, "GetPose()", timeout=timeout)
    if code != 0:
        raise RuntimeError(f"GetPose failed (code {code})")
    vals = body.split(",")
    if len(vals) != 6:
        raise RuntimeError(f"unexpected GetPose reply: {body[:80]}")
    return np.array([float(v) for v in vals])


class ServoStreamer:
    """Publishes poses to the arm's command server (/nova2_<arm>/move_pose_rpy -> ServoP)."""

    def __init__(self, topic):
        import rclpy
        from std_msgs.msg import Float64MultiArray
        self.rclpy, self.Msg = rclpy, Float64MultiArray
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("autonomous_dissection_streamer")
        self.pub = self.node.create_publisher(Float64MultiArray, topic, 10)
        t0 = time.monotonic()
        while self.pub.get_subscription_count() == 0 and time.monotonic() - t0 < 3.0:
            time.sleep(0.05)
        if self.pub.get_subscription_count() == 0:
            raise RuntimeError(f"no subscriber on {topic}: start the arm's command server first")

    def send(self, pose):
        self.pub.publish(self.Msg(data=[float(v) for v in pose]))

    def close(self):
        self.node.destroy_node()
