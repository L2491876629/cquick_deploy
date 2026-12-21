from __future__ import annotations

import numpy as np
import pytest

from cquick_deploy.source import JoystickSource

KW = dict(vx_max=2.75, vy_max=0.5, wz_max=1.0, deadzone=0.1)


def test_joystick_map_axes_center_and_deadzone() -> None:
    np.testing.assert_allclose(JoystickSource.map_axes([0.0, 0.0, 0.0, 0.0], **KW), [0, 0, 0])
    np.testing.assert_allclose(JoystickSource.map_axes([0.05, -0.05, 0.0, 0.08], **KW), [0, 0, 0], atol=1e-6)


def test_joystick_map_axes_directions() -> None:
    # 左摇杆推到前（pygame 上为负）→ vx 正；左右 → vy；右摇杆右 → wz 负（同上游 _scale 取负号）
    np.testing.assert_allclose(JoystickSource.map_axes([0.0, -1.0, 0.0, 0.0], **KW), [2.75, 0, 0])
    np.testing.assert_allclose(JoystickSource.map_axes([0.0, 1.0, 0.0, 0.0], **KW), [-2.75, 0, 0])
    np.testing.assert_allclose(JoystickSource.map_axes([-1.0, 0.0, 0.0, 0.0], **KW), [0, 0.5, 0])
    np.testing.assert_allclose(JoystickSource.map_axes([0.0, 0.0, 0.5, -1.0], **KW), [0, 0, 1.0])
    # 只有 3 个轴时用 axes[2] 当转向
    np.testing.assert_allclose(JoystickSource.map_axes([0.0, 0.0, -1.0], **KW), [0, 0, 1.0])


def test_joystick_no_hardware_raises_friendly() -> None:
    try:
        import pygame  # noqa: F401
    except Exception:
        pytest.skip("未安装 pygame")
    try:
        JoystickSource(vx_max=2.75, vy_max=0.5, wz_max=1.0)
    except RuntimeError as e:
        assert "手柄" in str(e) or "pygame" in str(e)
    else:  # 这台机器真的插着手柄
        pytest.skip("本机有手柄，跳过无硬件分支")
