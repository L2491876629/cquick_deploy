# cqd 命令

在仓库根（`cquick_deploy/`）下运行；不激活 venv 时用 `uv run cqd …` 或 `.venv\Scripts\cqd.exe …`。

部署根目录定位顺序：`--deployments PATH` > 环境变量 `CQUICK_DEPLOY_DEPLOYMENTS` > 当前目录的 `deployments/`。

## assets

打印本次会命中的机器人资产（部署目录的 `robot/` 覆盖 > 库内 `assets/robots/<ROBOT>/`）。

```bash
cqd assets --robot k1
cqd assets --robot k1 --deployment amp-b5500-20261221
```

## register

把一个权重 + 契约装箱成 `deployments/<name>/`（冻结）。

```bash
cqd register --name amp-b5500-20261221 \
    --onnx  <路径>/model_5500.onnx \
    --contract <路径>/params/metadata.json \
    --from-run <训练 run 目录> \
    --preset cquick_mjlab_k1
```

| 选项 | 含义 |
|---|---|
| `--name` | 部署名（不能覆盖已存在的非空部署） |
| `--onnx` | 权重（ONNX，`[1, obs_dim] → [1, act_dim]`） |
| `--contract` | 训练 metadata.json（走 adapter）或本库 v1 契约 json |
| `--from-run` | 可选；把 run 的 `params/` 快照进 `provenance/` |
| `--preset` | `cquick_mjlab_k1`（填 K1 训练 PD/限幅/包络/守卫/日志）或 `none`（标 TODO，check 会拒） |

产出：`model.onnx`、`contract.json`（原始快照 + 归一化 v1）、`deploy.yaml`、`sha256.txt`、`provenance.json`、`README.md`（放行表）、**`操作手册.md`（任务专属手册模板，带 TODO，注册后按本任务补全：指令空间、键位、sim 用例、真机分级）**。

> 手册分层：**工具参考** = 本文件 `docs/cli.md`（所有子命令/选项，跟任务无关）；**实验操作手册** = 每个部署文件夹里的 `操作手册.md`（这份任务专属，因为不同任务的指令空间不同，例如守卫/守门没有速度指令）。

## list

```bash
cqd list
```

## check（静态契约闸 A）

```bash
cqd check amp-b5500-20261221
```

逐项 PASS/FAIL，全 PASS 退出码 0：

| 项 | 查什么 |
|---|---|
| A1 | `deploy.yaml` 必填字段齐全 |
| A2 | `contract.json` 能归一成 v1 契约（obs/act 维度、周期、recipe） |
| A3 | `model.onnx` 存在、sha256 与 `sha256.txt` 一致、单入单出 FLOAT 且维度=契约 |
| A4 | ONNX 内嵌 metadata（contract/action_names/scale/default/observation_dim）与契约一致 |
| A5 | 机器人资产解析命中（打印 library/deployment 来源）、MJCF 能加载（K1: nu=22, nq=29） |
| A6 | 契约动作名 + 排除名 ↔ 机器人 22 关节一一映射（不重不漏） |
| A7 | `robot.gains` 覆盖 22 关节不重不漏，值 > 0 |
| A8 | 契约默认站姿全部落在资产关节范围内 |
| A9 | `command_envelope` 三轴区间合法 |
| A10 | `guard`：0 < warn < stop < 90；`stop_mode ∈ {walking, prepare, damping}` |
| A11 | `period_s` == 契约周期，`logging.rate_hz` == 1/period |

## sim（sim2sim，闸 C）

```bash
cqd sim <部署名> [--cmd "1.2,0,0"] [--timeline FILE] [--duration 10]
                  [--viewer] [--pace fast|realtime] [--interactive]
                  [--video [PATH] | --no-video] [--render-every N] [--width W --height H]
                  [--label L] [--run-dir DIR] [--no-log-obs]
```

| 选项 | 说明 |
|---|---|
| `--cmd "vx,vy,wz"` | 固定指令（m/s、m/s、rad/s）；负值写 `--cmd=-0.5,0,0`（argparse 规则） |
| `--timeline FILE` | 时间线 CSV：`t vx vy wz`；`#` 注释、可带表头；持最后一拍 |
| `--duration S` | 仿真时长，默认 10 |
| `--viewer` | MuJoCo 实时窗口（Windows 原生流畅） |
| `--pace fast|realtime` | headless：全速（默认）或按墙钟 50 Hz |
| `--keys` | **单键键盘（不用按回车）**，键位与真机相同：`w/s` 前进/后退、`a/d` 左移/右移、`q/e` 左/右转、`space` 归零；自动 realtime；需终端 TTY |
| `--interactive` | stdin 行输入：敲 `vx vy wz`（如 `1.2 0 0`）回车生效；`stop` 归零；`q` 退出；自动 realtime |
| `--joystick` | 手柄（pygame，需 `uv sync --extra joystick`）：左摇杆竖→vx、横→vy、右摇杆横→wz、A=归零；自动 realtime；`--joy-deadzone 0.1` |
| `--video [PATH]` / `--no-video` | 默认存 `run_dir/video.mp4`（带录像 ≈14 拍/秒）；`--no-video` ≈220–330 拍/秒 |
| `--label` / `--run-dir` | run 目录标签 / 直接指定 |

run 目录：`deployments/<名>/runs/<时间>_sim_<标签>/`，含 `manifest.json`、`journal_*.npz`（50 Hz，500 拍/块）、`end.json`、`summary.json/csv/png`、`video.mp4`。

**一键跑完整闸 C**（12 例：站/1.2/2.5/2.75/横移/倒走/转向/组合/停启，约 20 s，无视频）：

```bash
uv run python tools/gate_c.py amp-b5500-20261221            # 加 --quick 冒烟 / --video 录像
```
输出一张 markdown 表并写到 `deployments/<名>/runs/gate_c_<时间>.md`；有摔倒退出码 2。

## review

```bash
cqd review <部署名>        # 取该部署最新一次 run
cqd review <run 目录>
```
重算并打印 summary：`fell`、`tilt_max_deg`、分段 `mean_vx/mean_vy/mean_wz` 对 `cmd`、`tau_peak_ratio`、`tau_saturation_steps`、`path_xy_m/net_xy_m/min_height_m`（仿真）。

## real（sim2real）

```bash
cqd real <部署名> [--label L] [--run-dir DIR]
```

只在 **Linux + ROS2 Humble + booster_robotics_sdk_python + evdev + onnxruntime** 的机器上可用（机器人板载或同网段 Linux PC）；其他系统直接报错。
- 进 kCustom 的目标姿态 = 契约默认站姿（同一套 PD 插值）；上游 `RemoteControlService`：手柄优先（左摇杆前后/左右、右摇杆转向、A=进 kCustom、B=起策略；xiaoji 映射见上游注释），无手柄降级键盘 `x`/`r`/`w s a d q e`/`space`。
- 退出按 `deploy.yaml` 的 `guard.stop_mode` 切模式（walking/prepare/damping，默认 walking）。
- 日志：`runs/<时间>_real_<标签>/` 50 Hz journal（q/dq/tau_est、tilt、cmd、raw/target、obs、gyro）。
- 默认实现细节：每拍把 `vel_command` 的归一化值乘上包络上限（vx 2.75 / vy 0.5 / wz 1.0），并在策略侧按包络再钳一次。
