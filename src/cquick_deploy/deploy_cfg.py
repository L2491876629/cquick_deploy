"""部署侧小工具：文件哈希、部署目录定位、deploy.yaml 读取。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

REQUIRED_KEYS = ("deployment", "contract", "model", "period_s", "robot", "command_envelope", "guard", "logging")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deployments_dir(explicit: str | None = None) -> Path:
    """部署根目录：--deployments > $CQUICK_DEPLOY_DEPLOYMENTS > ./deployments"""
    import os

    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("CQUICK_DEPLOY_DEPLOYMENTS")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "deployments").resolve()


def resolve_deployment_ref(ref: str, root: Path | None = None) -> Path:
    """ref 可以是部署名（相对 deployments/）也可以是路径。"""
    p = Path(ref)
    if p.is_dir():
        return p.resolve()
    base = (root or deployments_dir()) / ref
    if base.is_dir():
        return base.resolve()
    raise FileNotFoundError(f"找不到部署：{ref!r}（试过 {p} 和 {base}）")


def list_deployments(root: Path | None = None) -> list[Path]:
    d = root or deployments_dir()
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "deploy.yaml").is_file())


def load_deploy_yaml(deployment_dir: Path) -> dict:
    p = Path(deployment_dir) / "deploy.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"缺 deploy.yaml：{p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"deploy.yaml 不是 mapping：{p}")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"deploy.yaml 缺字段：{missing}")
    return cfg
