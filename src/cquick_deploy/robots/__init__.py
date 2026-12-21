"""机器人注册表：K1 是其中一种；以后加 K1_parallel / T1 就是多一个模块 + 多一份资产。"""

from __future__ import annotations

ROBOT_NAMES = ("k1",)


def get_robot(name: str):
    key = name.strip().lower()
    if key not in ROBOT_NAMES:
        raise KeyError(f"未注册的机器人 {name!r}；已注册：{ROBOT_NAMES}")
    if key == "k1":
        from . import k1

        return k1
    raise KeyError(name)
