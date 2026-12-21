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
cqd register --name <部署名> --onnx <权重> --contract <契约.json>   # 注册一个部署（P2）
cqd list                                          # 列出 deployments/
cqd check <部署名>                                 # 静态契约闸（P2）
cqd sim   <部署名> [--cmd "1.2,0,0" | --timeline t.csv] [--headless --duration 10 --video out.mp4]   # P4
cqd real  <部署名> ...                             # 真机（需 Linux + ROS2），P5
cqd review <run目录>                               # 日志 → summary + 图（P4）
```

不想激活 venv 时：`uv run cqd ...`，或直接 `.venv\Scripts\cqd.exe ...`。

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
- 下一步 P3：与训练侧对拍 · P4：sim2sim 壳 + journal + review · P5/P6：真机壳 + 分级放行
