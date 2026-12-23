from __future__ import annotations

import numpy as np
import pytest

from cquick_deploy.source import HybridSource


def test_hybrid_keys_and_line_share_command() -> None:
    s = HybridSource(vx_max=2.75, vy_max=0.5, wz_max=1.0, start_line_thread=False)
    assert s.feed_key("w") is not None
    assert s.at(0)[0] == pytest.approx(0.275, abs=1e-4)
    msg = s.apply_line("1.2 0 0")
    assert msg and "1.20" in msg
    assert s.at(0).tolist() == pytest.approx([1.2, 0.0, 0.0], abs=1e-4)
    # 键盘从行命令的值上继续加减（归一化步进 0.1 -> 0.275 m/s）
    s.feed_key("w")
    assert s.at(0)[0] == pytest.approx(1.475, abs=1e-4)
    s.feed_key("s")
    assert s.at(0)[0] == pytest.approx(1.2, abs=1e-4)
    # 行命令归零
    s.apply_line("stop")
    assert s.at(0).tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    s.feed_key("q")
    assert s.at(0)[2] == pytest.approx(0.1, abs=1e-4)
    # 行 q 是退出；查看器 q 仍是左转
    s.apply_line("q")
    assert s.quit_requested
    s.close()
