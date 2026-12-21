"""cqd — cquick_deploy 命令入口。

可用：assets / register / list / check。
后续阶段加入：sim / real / review / compare。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .assets import default_assets_root, mjcf_for, resolve_assets


def _cmd_assets(args: argparse.Namespace) -> int:
    robot = args.robot
    dep = Path(args.deployment).resolve() if args.deployment else None
    root, source = resolve_assets(robot, dep, args.mjcf)
    mjcf = mjcf_for(robot, root, source, args.mjcf)
    print(f"robot          : {robot}")
    print(f"assets_root    : {root}")
    print(f"source         : {source}  ({'部署目录覆盖' if source == 'deployment' else '库内默认'})")
    print(f"mjcf           : {mjcf}")
    print(f"default_assets : {default_assets_root()}")
    return 0


def _cmd_register(args: argparse.Namespace) -> int:
    from .deploy_cfg import deployments_dir
    from .register import PRESETS, register

    root = deployments_dir(args.deployments)
    preset = None if args.preset in ("none", "") else args.preset
    if preset is not None and preset not in PRESETS:
        raise SystemExit(f"未知 preset {preset!r}；可用：{sorted(PRESETS)} 或 none")
    dep = register(args.name, Path(args.onnx), Path(args.contract), root, Path(args.from_run) if args.from_run else None, preset)
    print(f"[register] 已生成部署文件夹：{dep}")
    print("[register] 下一步：cqd check " + args.name)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from .deploy_cfg import deployments_dir, list_deployments, load_deploy_yaml

    root = deployments_dir(args.deployments)
    deps = list_deployments(root)
    if not deps:
        print(f"（{root} 下没有部署）")
        return 0
    print(f"deployments @ {root}")
    for d in deps:
        try:
            cfg = load_deploy_yaml(d)
            print(f"  {d.name:28s} contract={cfg['contract'].get('name', '?'):20s} robot={cfg['robot'].get('type', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {d.name:28s} [deploy.yaml 读不出来：{e}]")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .check import print_items, run_check
    from .deploy_cfg import deployments_dir, resolve_deployment_ref

    dep = resolve_deployment_ref(args.deployment, deployments_dir(args.deployments))
    items = run_check(dep)
    ok = print_items(items)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cqd", description="cquick_deploy — K1 部署壳（上游 booster_deploy）")
    p.add_argument("--version", action="version", version=f"cquick_deploy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_deployments_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--deployments", default=None, help="部署根目录（默认 ./deployments）")

    a = sub.add_parser("assets", help="打印本次会命中的机器人资产（部署覆盖 > 库内默认）")
    a.add_argument("--robot", default="k1")
    a.add_argument("--deployment", default=None, help="部署名或部署目录；给了就先看它下面的 robot/")
    a.add_argument("--mjcf", default="K1_22dof.xml")
    a.set_defaults(func=_cmd_assets)

    r = sub.add_parser("register", help="把一个权重+契约装箱成 deployments/<name>/")
    r.add_argument("--name", required=True)
    r.add_argument("--onnx", required=True)
    r.add_argument("--contract", required=True, help="训练 metadata.json 或本库 v1 契约 json")
    r.add_argument("--from-run", default=None, help="训练 run 目录（取 params/ 做 provenance 快照）")
    r.add_argument("--preset", default="cquick_mjlab_k1", help="cquick_mjlab_k1 或 none")
    add_deployments_arg(r)
    r.set_defaults(func=_cmd_register)

    ls = sub.add_parser("list", help="列出 deployments/")
    add_deployments_arg(ls)
    ls.set_defaults(func=_cmd_list)

    c = sub.add_parser("check", help="静态契约闸（PASS/FAIL 逐项）")
    c.add_argument("deployment")
    add_deployments_arg(c)
    c.set_defaults(func=_cmd_check)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
