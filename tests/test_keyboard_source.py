from __future__ import annotations

import numpy as np
import pytest

from cquick_deploy.source import KeyboardSource


def test_apply_norm_keys() -> None:
    z = np.zeros(3, dtype=np.float32)
    assert KeyboardSource.apply_norm(z, "w").tolist() == pytest.approx([0.1, 0, 0])
    assert KeyboardSource.apply_norm(KeyboardSource.apply_norm(z, "w"), "w")[0] == pytest.approx(0.2)
    assert KeyboardSource.apply_norm(z, "s")[0] == pytest.approx(-0.1)
    assert KeyboardSource.apply_norm(z, "a")[1] == pytest.approx(0.1)
    assert KeyboardSource.apply_norm(z, "d")[1] == pytest.approx(-0.1)
    assert KeyboardSource.apply_norm(z, "q")[2] == pytest.approx(0.1)
    assert KeyboardSource.apply_norm(z, "e")[2] == pytest.approx(-0.1)
    # 上限夹在 ±1
    full = np.array([1.0, -1.0, 1.0], dtype=np.float32)
    assert KeyboardSource.apply_norm(full, "w")[0] == pytest.approx(1.0)
    assert KeyboardSource.apply_norm(full, "e")[2] == pytest.approx(0.9)
    # 空格归零
    assert KeyboardSource.apply_norm(np.array([0.7, -0.3, 0.5]), " ").tolist() == [0, 0, 0]
    assert KeyboardSource.apply_norm(np.array([0.7, -0.3, 0.5]), "space").tolist() == [0, 0, 0]
    # 不认识的键 → None
    assert KeyboardSource.apply_norm(z, "z") is None
    # 大写也认
    assert KeyboardSource.apply_norm(z, "W")[0] == pytest.approx(0.1)


def test_keys_requires_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(RuntimeError, match="TTY"):
        KeyboardSource(vx_max=2.75, vy_max=0.5, wz_max=1.0)
