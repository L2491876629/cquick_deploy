"""cqd — cquick_deploy 命令入口。

当前（P1）可用：assets / version。
后续阶段加入：register / list / check / sim / real / review / compare。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .assets import default_assets_root, mjcf_for, resolve_assets


def _default_deployments_dir() -> Path:
    """定位顺序：--deployments > $CQUICK_DEPLOY_DEPLOYMENTS > ./deployments"""
    import os

    env = os.environ.get("CQUICK_DEPLOY_DEPLOYMENTS")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "deployments").resolve()


def _cmd_assets(args: argparse.Namespace) -> int:
    robot = args.robot
    dep = Path(args.deployment).resolve() if args.deployment else None
    root, source = resolve_assets(robot, dep)
    mjcf = mjcf_for(robot, root, source, args.mjcf)
    print(f"robot          : {robot}")
    print(f"assets_root    : {root}")
    print(f"source         : {source}  ({'部署目录覆盖' if source == 'deployment' else '库内默认'})")
    print(f"mjcf           : {mjcf}")
    print(f"default_assets : {default_assets_root()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cqd", description="cquick_deploy — K1 部署壳（上游 booster_deploy）")
    p.add_argument("--version", action="version", version=f"cquick_deploy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("assets", help="打印本次会命中的机器人资产（部署覆盖 > 库内默认）")
    a.add_argument("--robot", default="k1")
    a.add_argument("--deployment", default=None, help="部署名或部署目录；给了就先看它下面的 robot/")
    a.add_argument("--mjcf", default="K1_22dof.xml")
    a.set_defaults(func=_cmd_assets)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
