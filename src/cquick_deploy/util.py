"""小工具：四元数/重力/倾角（numpy，纯函数）。"""

from __future__ import annotations

import math

import numpy as np


def quat_apply(quat_wxyz, v) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    v = np.asarray(v, dtype=np.float64).reshape(3)
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, v)
    return (v + w * t + np.cross(u, t)).astype(np.float32)


def quat_apply_inverse(quat_wxyz, v) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    q_conj = q * np.array([1.0, -1.0, -1.0, -1.0])
    return quat_apply(q_conj, v)


def projected_gravity(quat_wxyz) -> np.ndarray:
    """世界 −Z 旋到机体系（契约字段 projected_gravity_b）。"""
    return quat_apply_inverse(quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))


def tilt_from_gravity(grav) -> float:
    """倾角（度）：重力在机体系与 −Z 的夹角。"""
    gz = float(np.asarray(grav).reshape(-1)[2])
    return math.degrees(math.acos(max(-1.0, min(1.0, -gz))))


def tilt_deg_from_quat(quat_wxyz) -> float:
    return tilt_from_gravity(projected_gravity(quat_wxyz))


def tilt_deg_from_rpy(rpy) -> float:
    r, p, _y = [float(x) for x in np.asarray(rpy).reshape(-1)[:3]]
    return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(p) * math.cos(r)))))
