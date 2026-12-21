from __future__ import annotations

from pathlib import Path

import pytest

from cquick_deploy.assets import default_assets_root, default_mjcf, mjcf_for, repo_root, resolve_assets


def test_repo_layout() -> None:
    assert (repo_root() / "pyproject.toml").is_file()
    assert (repo_root() / "third_party" / "booster_deploy" / "booster_deploy").is_dir()
    assert (default_assets_root() / "robots" / "K1" / "LICENSE").is_file()


def test_k1_assets_present() -> None:
    d = default_mjcf("k1")
    assert d.is_file(), d
    meshes = default_mjcf("k1").parent / "meshes"
    n = len(list(meshes.glob("*.STL")))
    assert n >= 50, n
    assert (default_mjcf("k1").parent / "K1_22dof_parallel.xml").is_file()


def test_resolve_library_default() -> None:
    root, source = resolve_assets("k1")
    assert source == "library"
    assert root == default_assets_root()
    assert mjcf_for("k1", root, source).is_file()


def test_resolve_deployment_flat_override(tmp_path: Path) -> None:
    dep = tmp_path / "dep-x"
    (dep / "robot" / "meshes").mkdir(parents=True)
    (dep / "robot" / "K1_22dof.xml").write_text("<mujoco/>")
    root, source = resolve_assets("k1", dep)
    assert source == "deployment"
    assert root == dep / "robot"
    assert mjcf_for("k1", root, source) == dep / "robot" / "K1_22dof.xml"


def test_resolve_deployment_structured_override(tmp_path: Path) -> None:
    dep = tmp_path / "dep-y"
    (dep / "robot" / "robots" / "K1").mkdir(parents=True)
    (dep / "robot" / "robots" / "K1" / "K1_22dof.xml").write_text("<mujoco/>")
    root, source = resolve_assets("k1", dep)
    assert source == "deployment"
    assert mjcf_for("k1", root, source).name == "K1_22dof.xml"


def test_unknown_robot_raises() -> None:
    with pytest.raises(FileNotFoundError):
        resolve_assets("nope")
