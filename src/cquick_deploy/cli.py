"""cqd — cquick_deploy 命令入口。

子命令：assets / register / list / check / sim / real / review
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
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
            runs = len(list((d / "runs").glob("*"))) if (d / "runs").is_dir() else 0
            print(f"  {d.name:28s} contract={cfg['contract'].get('name', '?'):20s} robot={cfg['robot'].get('type', '?'):4s} runs={runs}")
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


def _parse_cmd(s: str):
    parts = s.replace(",", " ").split()
    if len(parts) != 3:
        raise SystemExit(f'--cmd 要 3 个数 "vx,vy,wz"（m/s, m/s, rad/s），收到 {s!r}')
    return [float(x) for x in parts]


def _cmd_sim(args: argparse.Namespace) -> int:
    from .deploy_cfg import deployments_dir, resolve_deployment_ref
    from .runtime import load_deployment
    from .sim import run_sim
    from .source import FixedSource, InteractiveSource, TimelineSource

    root = deployments_dir(args.deployments)
    dep = load_deployment(resolve_deployment_ref(args.deployment, root), root)

    if args.cmd and args.timeline:
        raise SystemExit("--cmd 和 --timeline 只能给一个")
    cmd = _parse_cmd(args.cmd) if args.cmd else [0.0, 0.0, 0.0]
    if args.timeline:
        source = TimelineSource.from_csv(args.timeline)
        label0 = "timeline"
    else:
        label0 = f"vx{cmd[0]:.2f}_vy{cmd[1]:.2f}_wz{cmd[2]:.2f}"
        source = FixedSource(cmd)
    if args.keys and args.interactive:
        from .source import HybridSource

        env = dep.envelope
        source = HybridSource(
            vx_max=max(abs(env["vx"][0]), abs(env["vx"][1])),
            vy_max=max(abs(env["vy"][0]), abs(env["vy"][1])),
            wz_max=max(abs(env["wz"][0]), abs(env["wz"][1])),
            initial=cmd,
            console_keys=not args.viewer,  # 查看器模式只有窗口 key_callback 吃键盘，终端留给行输入
        )
        label0 = "keys+line"
    elif args.interactive:
        source = InteractiveSource(initial=cmd)
        label0 = label0 + "-interactive"
    elif args.keys:
        from .source import KeyboardSource

        env = dep.envelope
        source = KeyboardSource(
            vx_max=max(abs(env["vx"][0]), abs(env["vx"][1])),
            vy_max=max(abs(env["vy"][0]), abs(env["vy"][1])),
            wz_max=max(abs(env["wz"][0]), abs(env["wz"][1])),
        )
        label0 = "keys"
    if args.joystick:
        from .source import JoystickSource

        env = dep.envelope
        source = JoystickSource(
            vx_max=max(abs(env["vx"][0]), abs(env["vx"][1])),
            vy_max=max(abs(env["vy"][0]), abs(env["vy"][1])),
            wz_max=max(abs(env["wz"][0]), abs(env["wz"][1])),
            deadzone=float(args.joy_deadzone),
        )
        label0 = "joystick"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = args.label or label0
    run_dir = Path(args.run_dir) if args.run_dir else dep.dir / "runs" / f"{stamp}_sim_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.no_video:
        video = None
    elif args.video and args.video != "auto":
        video = Path(args.video)
    else:
        video = run_dir / "video.mp4"

    pace = args.pace
    if (args.interactive or args.joystick or args.keys) and not args.viewer:
        pace = "realtime"

    try:
        run_sim(
            dep, run_dir, source,
            duration=float(args.duration),
            viewer=bool(args.viewer),
            pace=pace,
            video=video,
            render_every=int(args.render_every),
            width=int(args.width),
            height=int(args.height),
            log_obs=not args.no_log_obs,
        )
    finally:
        source.close()
    return 0


def _cmd_real(args: argparse.Namespace) -> int:
    from .deploy_cfg import deployments_dir, resolve_deployment_ref
    from .real import run_real
    from .runtime import load_deployment

    root = deployments_dir(args.deployments)
    dep = load_deployment(resolve_deployment_ref(args.deployment, root), root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = args.label or "run"
    run_dir = Path(args.run_dir) if args.run_dir else dep.dir / "runs" / f"{stamp}_real_{label}"
    return run_real(dep, run_dir, use_sim_time=bool(args.use_sim_time), sdk_net=str(args.net), hybrid=bool(args.interactive))


def _latest_run(deployment_dir: Path) -> Path:
    runs = sorted(p for p in (deployment_dir / "runs").glob("*") if p.is_dir()) if (deployment_dir / "runs").is_dir() else []
    if not runs:
        raise SystemExit(f"{deployment_dir} 下还没有 runs")
    # 优先取最近一个已落 journal 的 run，避免刚好在跑/刚创建 manifest 的目录导致 review 失败
    complete = [p for p in runs if any(p.glob("journal_*.npz"))]
    return complete[-1] if complete else runs[-1]


def _cmd_review(args: argparse.Namespace) -> int:
    from .deploy_cfg import deployments_dir, resolve_deployment_ref
    from .review import format_summary, write_summary

    target = Path(args.target)
    run_dir: Path | None = None
    if target.is_dir() and (target / "journal_000.npz").is_file() or (target.is_dir() and any(target.glob("journal_*.npz"))):
        run_dir = target
    else:
        try:
            dep_dir = resolve_deployment_ref(args.target, deployments_dir(args.deployments))
            run_dir = _latest_run(dep_dir)
        except FileNotFoundError:
            run_dir = None
    if run_dir is None:
        raise SystemExit(f"找不到 run 目录或部署：{args.target}")
    summary = write_summary(run_dir)
    print(format_summary(summary))
    print(f"[review] summary.json / summary.csv 在 {run_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cqd", description="cquick_deploy — K1 部署壳（上游 booster_deploy）")
    p.add_argument("--version", action="version", version=f"cquick_deploy {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_dep_arg(sp: argparse.ArgumentParser) -> None:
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
    add_dep_arg(r)
    r.set_defaults(func=_cmd_register)

    ls = sub.add_parser("list", help="列出 deployments/")
    add_dep_arg(ls)
    ls.set_defaults(func=_cmd_list)

    c = sub.add_parser("check", help="静态契约闸（PASS/FAIL 逐项）")
    c.add_argument("deployment")
    add_dep_arg(c)
    c.set_defaults(func=_cmd_check)

    sm = sub.add_parser("sim", help="sim2sim（MuJoCo）：窗口/无窗口/离屏全速 + 指令 + 日志 + 复盘")
    sm.add_argument("deployment")
    sm.add_argument("--cmd", default=None, help='"vx,vy,wz"（m/s, m/s, rad/s）；缺省 0,0,0')
    sm.add_argument("--timeline", default=None, help="时间线 CSV：t vx vy wz 每行一个段")
    sm.add_argument("--duration", type=float, default=10.0, help="仿真时长（秒），默认 10")
    sm.add_argument("--viewer", action="store_true", help="开实时窗口（MuJoCo）")
    sm.add_argument("--pace", choices=("fast", "realtime"), default="fast", help="headless 下 全速(fast)/按墙钟实时(realtime)")
    sm.add_argument("--interactive", action="store_true", help='交互终端：敲 "1.2 0 0" 回车生效（自动 realtime）；可与 --keys 同用（混合源，需 --viewer 时窗口键盘+终端行命令）')
    sm.add_argument("--keys", action="store_true", help="单键键盘（不用回车，和真机同一套键）：w/s 前后、a/d 左右、q/e 左右转、space 归零；自动 realtime")
    sm.add_argument("--joystick", action="store_true", help="手柄（pygame，需 uv sync --extra joystick）：左摇杆前后/左右、右摇杆横转向、A=归零；自动 realtime")
    sm.add_argument("--joy-deadzone", type=float, default=0.1)
    sm.add_argument("--video", nargs="?", const="auto", default="auto", help="录像路径；缺省 auto（存 run_dir/video.mp4）；给了路径就存那里")
    sm.add_argument("--no-video", action="store_true", help="不录像")
    sm.add_argument("--render-every", type=int, default=2, help="每 N 个控制拍渲一帧（2 -> 25fps）")
    sm.add_argument("--width", type=int, default=480)
    sm.add_argument("--height", type=int, default=360)
    sm.add_argument("--label", default=None, help="run 目录标签")
    sm.add_argument("--run-dir", default=None, help="直接指定 run 目录")
    sm.add_argument("--no-log-obs", action="store_true", help="日志不存 483 维 obs")
    add_dep_arg(sm)
    sm.set_defaults(func=_cmd_sim)

    rl = sub.add_parser("real", help="sim2real（需 Linux+ROS2+booster SDK：机器人板载或同网段 Linux PC）")
    rl.add_argument("deployment")
    rl.add_argument("--label", default=None)
    rl.add_argument("--run-dir", default=None)
    rl.add_argument("--use-sim-time", action="store_true", help="用计数时钟（无真实机器人时调试用）")
    rl.add_argument("--net", default="127.0.0.1", help="SDK ChannelFactory 网络接口；板载跑用默认 127.0.0.1")
    rl.add_argument("--keys", action="store_true", help="键盘单键（真机默认即键盘；保留此开关与 sim 对齐）")
    rl.add_argument("--interactive", action="store_true", help="混合：键盘单键 + 终端速度行命令（vx vy wz 回车 / 0 回车 / space 归零）")
    add_dep_arg(rl)
    rl.set_defaults(func=_cmd_real)

    rv = sub.add_parser("review", help="复盘：run 目录或部署名（默认取该部署最新一次 run）")
    rv.add_argument("target")
    add_dep_arg(rv)
    rv.set_defaults(func=_cmd_review)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
