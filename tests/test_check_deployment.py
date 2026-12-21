from __future__ import annotations

import json
from pathlib import Path

import pytest

from cquick_deploy.assets import repo_root
from cquick_deploy.check import run_check

DEP_NAME = "amp-b5500-20261221"


def test_committed_deployment_passes_check() -> None:
    dep = repo_root() / "deployments" / DEP_NAME
    if not (dep / "model.onnx").is_file():
        pytest.skip("部署未注册（缺 model.onnx）")
    items = run_check(dep)
    failed = [f"{i.id}: {i.msg}" for i in items if not i.ok]
    assert not failed, failed
    ids = {i.id for i in items}
    assert {"A1 deploy.yaml", "A2 契约", "A3 模型", "A6 关节映射"} <= ids
    assert (dep / "操作手册.md").is_file()


def test_register_writes_task_manual_template(tmp_path: Path) -> None:
    dep_src = repo_root() / "deployments" / DEP_NAME
    if not (dep_src / "model.onnx").is_file():
        pytest.skip("部署未注册")
    payload = json.loads((dep_src / "contract.json").read_text(encoding="utf-8"))
    meta = payload.get("raw_metadata")
    if meta is None:
        pytest.skip("没有原始 metadata 快照")
    contract_tmp = tmp_path / "metadata.json"
    contract_tmp.write_text(json.dumps(meta), encoding="utf-8")

    from cquick_deploy.register import register

    dep = register("newdep-test", dep_src / "model.onnx", contract_tmp, tmp_path / "deployments")
    for f in ("README.md", "操作手册.md", "deploy.yaml", "contract.json", "sha256.txt", "provenance.json", "model.onnx"):
        assert (dep / f).is_file(), f
    manual = (dep / "操作手册.md").read_text(encoding="utf-8")
    assert "newdep-test" in manual and "TODO" in manual and "指令空间" in manual
    readme = (dep / "README.md").read_text(encoding="utf-8")
    assert "操作手册.md" in readme
    items = run_check(dep)
    failed = [f"{i.id}: {i.msg}" for i in items if not i.ok]
    assert not failed, failed
