from __future__ import annotations

import numpy as np
import pytest

from cquick_deploy.guard import Guard
from cquick_deploy.source import FixedSource, InteractiveSource, TimelineSource
from cquick_deploy.util import projected_gravity, quat_apply_inverse, tilt_from_gravity, tilt_deg_from_quat

ENV = {"vx": [-0.5, 2.75], "vy": [-0.5, 0.5], "wz": [-1.0, 1.0]}
GUARD = {"tilt_warn_deg": 35, "tilt_stop_deg": 60, "stop_mode": "walking"}


def test_guard_clamp_and_levels() -> None:
    g = Guard.from_cfg(ENV, GUARD)
    c, changed = g.clamp_command([3.0, -1.0, 2.0])
    assert changed
    np.testing.assert_allclose(c, [2.75, -0.5, 1.0])
    c2, changed2 = g.clamp_command([1.0, 0.2, 0.3])
    assert not changed2
    assert g.level(10) == "ok" and g.level(40) == "warn" and g.level(61) == "stop"
    with pytest.raises(ValueError):
        Guard.from_cfg(ENV, {**GUARD, "tilt_warn_deg": 70})


def test_util_quaternion() -> None:
    # 绕 z 转 90°：机体系下重力仍为 (0,0,-1)
    a = np.pi / 2
    q = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    np.testing.assert_allclose(projected_gravity(q), [0, 0, -1], atol=1e-6)
    # 绕 y 转 90°（前倾 90°）：世界 −Z 在机体系 = (−1, 0, 0)（前向 x 指上）
    q2 = [np.cos(a / 2), 0, np.sin(a / 2), 0]
    pg = projected_gravity(q2)
    assert abs(tilt_from_gravity(pg) - 90.0) < 1e-4
    assert abs(tilt_deg_from_quat([1, 0, 0, 0])) < 1e-6
    np.testing.assert_allclose(quat_apply_inverse([1, 0, 0, 0], [0.3, -0.2, 0.1]), [0.3, -0.2, 0.1], atol=1e-6)


def test_sources() -> None:
    s = FixedSource([1.2, 0, 0])
    np.testing.assert_allclose(s.at(99.0), [1.2, 0, 0])

    tl = TimelineSource([(0.0, 1.2, 0, 0), (4.0, 0, 0, 0), (6.5, 1.2, 0, 0)])
    np.testing.assert_allclose(tl.at(0.0), [1.2, 0, 0])
    np.testing.assert_allclose(tl.at(3.99), [1.2, 0, 0])
    np.testing.assert_allclose(tl.at(4.0), [0, 0, 0])
    np.testing.assert_allclose(tl.at(6.5), [1.2, 0, 0])
    np.testing.assert_allclose(tl.at(100.0), [1.2, 0, 0])

    inter = InteractiveSource()
    inter._set([0.3, 0.0, 0.0])
    np.testing.assert_allclose(inter.at(0.0), [0.3, 0, 0])
    inter.close()


def test_timeline_csv(tmp_path) -> None:
    p = tmp_path / "t.csv"
    p.write_text("# comment\nt,vx,vy,wz\n0,0.5,0,0\n2.0,0,0,0.4\n", encoding="utf-8")
    tl = TimelineSource.from_csv(p)
    np.testing.assert_allclose(tl.at(0.1), [0.5, 0, 0])
    np.testing.assert_allclose(tl.at(2.1), [0, 0, 0.4])
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.csv"
        bad.write_text("0 1 2\n", encoding="utf-8")
        TimelineSource.from_csv(bad)
