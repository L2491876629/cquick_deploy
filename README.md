# cquick_deploy

套在 [`booster_deploy`](third_party/booster_deploy) 外面的**可复用 K1 部署壳**：
一个部署 = 一个文件夹（权重 + 契约 + 决策项），一条命令跑 sim2sim / sim2real，自带状态日志和复盘。

- 上游：`third_party/booster_deploy`（git submodule，**钉死 commit、一字不改**）
- 机器人资产：`assets/robots/K1/`（官方 K1 MJCF/URDF/网格，库内默认；单个部署可在 `deployments/<name>/robot/` 覆盖）
- 许可证：Apache-2.0（见 `LICENSE`、`NOTICE`）

## 安装

Windows（默认运行环境）：

```bash
cd cquick_deploy
uv sync --extra dev            # 建 .venv，装 numpy/mujoco/onnxruntime/scipy/pyyaml/torch/pytest
git submodule update --init --recursive    # 首次 clone 后拉上游（钉 commit）
```

## 命令（`cqd`，在仓库根下敲）

```text
cqd assets  [--robot k1] [--deployment <名>]      # 本次命中的机器人资产（部署覆盖 > 库内默认）
cqd register --name <部署名> --onnx <权重> --contract <契约.json> [--from-run DIR] [--preset cquick_mjlab_k1]
cqd list                                          # 列出 deployments/（含 runs 数）
cqd check <部署名>                                 # 静态契约闸 A1–A11
cqd sim   <部署名> [--cmd "1.2,0,0" | --timeline t.csv] [--duration 10]
                  [--viewer | --pace realtime] [--interactive] [--video|--no-video] [--label L]
cqd review <部署名|run目录>                        # journal → summary.json/csv/png
cqd real  <部署名>                                 # 真机（Linux + ROS2 + SDK）
```

不想激活 venv 时：`uv run cqd ...`，或直接 `.venv\Scripts\cqd.exe ...`。详见 `docs/cli.md`。

## 目录

```text
cquick_deploy/                  ← git 仓库根
├── src/cquick_deploy/          库代码（cli / contract / adapters / robots / sim / real / …）
├── assets/robots/K1/           官方 K1 资产（默认）
├── third_party/booster_deploy/ 上游（submodule，钉 563e7c37）
├── deployments/                具体部署（权重/契约/清单入库；runs/ 不入库）
├── tools/                      子模块/真机推送脚本、离线 wheel
├── docs/                       库文档（cli / contracts / robots）
└── tests/
```

## 状态

- P1（✅）：仓库骨架、上游 submodule（563e7c3）、K1 资产、垫片、`cqd assets`、pytest
- P2（✅）：契约层（v3 adapter + ObsBuilder）、`robots/k1.py`、`cqd register/list/check`、`deployments/amp-b5500-20261221/`（check A1–A11 全 PASS）
- P3（✅）：闸 B 对拍（ONNX↔训练 actor 3.3e-6；ObsBuilder↔训练源码复刻 0.0）
- P4（✅）：sim2sim 壳（窗口/无窗口/离屏/录像/探针）、指令源（固定/时间线/交互）、守卫、50 Hz journal、review；闸 C 全过（无摔倒）
- P5（代码就绪）：`cqd real` 真机壳（上游 Portal 子类 + journal + 守卫 + stop_mode）；尚未上机
- 下一步：P6 真机分级放行（D0–D4）
