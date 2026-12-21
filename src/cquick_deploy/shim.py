"""垫片：不安装 booster_assets 包，也让上游 booster_deploy 能 import。

上游 `booster_deploy/controllers/mujoco_controller.py` 顶层有
    from booster_assets import BOOSTER_ASSETS_DIR
这里在 `booster_assets` 真装了的时候透明让路；没装时用我们库内的 assets/ 顶替。
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

from .assets import default_assets_root, repo_root


def booster_deploy_root() -> Path:
    return repo_root() / "third_party" / "booster_deploy"


def ensure_booster_deploy_on_path() -> Path:
    """把 third_party/booster_deploy 挂到 sys.path（上游没有 setup.py，不能 pip 装）。"""
    p = booster_deploy_root()
    if not (p / "booster_deploy").is_dir():
        raise RuntimeError(
            f"上游 booster_deploy 不在 {p}。先跑：git submodule update --init --recursive"
        )
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)
    return p


def install_assets_shim(assets_root: Path | None = None) -> types.ModuleType:
    """确保 `import booster_assets` 可用；返回该模块。"""
    if "booster_assets" in sys.modules:
        return sys.modules["booster_assets"]
    if importlib.util.find_spec("booster_assets") is not None:  # 真装了就用真的
        return importlib.import_module("booster_assets")
    root = Path(assets_root) if assets_root is not None else default_assets_root()
    mod = types.ModuleType("booster_assets")
    mod.BOOSTER_ASSETS_DIR = str(root)  # type: ignore[attr-defined]
    mod.__path__ = [str(root)]  # type: ignore[attr-defined]
    mod.__all__ = ["BOOSTER_ASSETS_DIR", "motions"]  # type: ignore[attr-defined]
    sys.modules["booster_assets"] = mod
    return mod


def import_upstream(module: str):
    """按需导入上游模块：先挂路径、再装垫片。例：import_upstream('booster_deploy.utils.registry')"""
    ensure_booster_deploy_on_path()
    install_assets_shim()
    return importlib.import_module(module)
