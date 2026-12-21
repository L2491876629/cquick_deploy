from __future__ import annotations

from pathlib import Path

import pytest


def test_assets_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    from cquick_deploy import shim
    from cquick_deploy.assets import default_assets_root

    monkeypatch.delitem(__import__("sys").modules, "booster_assets", raising=False)
    mod = shim.install_assets_shim()
    assert Path(mod.BOOSTER_ASSETS_DIR) == default_assets_root()
    assert (Path(mod.BOOSTER_ASSETS_DIR) / "robots" / "K1" / "K1_22dof.xml").is_file()


def test_upstream_registry_imports_with_shim() -> None:
    from cquick_deploy import shim

    reg = shim.import_upstream("booster_deploy.utils.registry")
    assert hasattr(reg, "register_task") and hasattr(reg, "get_task")


def test_upstream_mujoco_controller_imports_and_mjcf_loads() -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    from cquick_deploy import shim
    from cquick_deploy.assets import mjcf_for, resolve_assets

    mc = shim.import_upstream("booster_deploy.controllers.mujoco_controller")
    assert hasattr(mc, "MujocoController")

    import mujoco

    root, source = resolve_assets("k1")
    mjcf = mjcf_for("k1", root, source)
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    assert model.nu == 22, model.nu
    assert model.nq == 29, model.nq
