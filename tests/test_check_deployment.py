from __future__ import annotations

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
