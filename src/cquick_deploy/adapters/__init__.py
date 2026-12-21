"""契约适配器注册表：训练侧 metadata → cquick_deploy.contract/v1。

没有适配器的契约，把自己写成 v1 schema 即可（零代码）。
要支持一种新的 metadata 格式，就在本目录加一个模块并 @register。
"""

from __future__ import annotations

from typing import Callable

from ..contract import Contract

_NORMALIZERS: dict[str, Callable[[dict], Contract]] = {}


def register(contract_name: str):
    def deco(fn: Callable[[dict], Contract]):
        _NORMALIZERS[contract_name] = fn
        return fn

    return deco


def known_contracts() -> list[str]:
    return sorted(_NORMALIZERS)


def normalize_metadata(meta: dict) -> Contract:
    name = meta.get("contract")
    if name not in _NORMALIZERS:
        raise ValueError(
            f"没有契约 {name!r} 的适配器（已有：{known_contracts()}）。"
            "两条路：① 把契约改写成 cquick_deploy.contract/v1（见 docs/contracts.md）；"
            "② 在 src/cquick_deploy/adapters/ 加一个适配器。"
        )
    return _NORMALIZERS[name](meta)


# 导入即注册
from . import amp_walk_v3 as _amp_walk_v3  # noqa: E402,F401
