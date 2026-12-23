from __future__ import annotations

import pytest

from cquick_deploy.real_control import RealHybridControl


def _ctrl():
    return RealHybridControl(vx_max=2.75, vy_max=0.5, wz_max=1.0, start_thread=False, print_fn=lambda *a, **k: None)


def test_real_hybrid_keys_and_lines() -> None:
    c = _ctrl()
    c.feed_char("w")
    assert c.get_vx_cmd() == pytest.approx(0.1, abs=1e-5)
    msg = c.apply_line("1.2 0 0")
    assert msg and "1.20" in msg
    assert c.get_vx_cmd() == pytest.approx(1.2 / 2.75, abs=1e-5)
    c.feed_char("w")
    assert c.get_vx_cmd() * 2.75 == pytest.approx(1.475, abs=1e-4)
    c.feed_char("s")
    assert c.get_vx_cmd() * 2.75 == pytest.approx(1.2, abs=1e-4)
    # space 在空缓冲是单键归零；行命令 0 回车也归零
    for ch in "1.0 0 -0.4":
        c.feed_char(ch)
    msg = c.feed_char("\r")
    assert msg and "-0.40" in msg
    assert c.get_vx_cmd() == pytest.approx(1.0 / 2.75, abs=1e-5)
    assert c.get_vyaw_cmd() == pytest.approx(-0.4, abs=1e-5)
    c.feed_char(" ")
    assert c.get_vx_cmd() == 0.0 and c.get_vyaw_cmd() == 0.0
    c.apply_line("0")
    assert c.get_vx_cmd() == 0.0 and c.get_vy_cmd() == 0.0 and c.get_vyaw_cmd() == 0.0
    c.feed_char("x")
    c.feed_char("r")
    assert c.start_custom_mode() and c.start_rl_gait()
    c.close()


def test_real_hybrid_buffer_does_not_trigger_keys() -> None:
    c = _ctrl()
    c.feed_char("w")
    v0 = c.get_vx_cmd()
    c.feed_char("1")
    c.feed_char("q")  # 缓冲里的字母被忽略，不应左转
    assert c.get_vyaw_cmd() == 0.0
    c.feed_char("\x7f")
    c.feed_char("\r")
    assert c.get_vx_cmd() == v0
    c.close()
