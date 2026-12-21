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

产出：`model.onnx`、`contract.json`（原始快照 + 归一化 v1）、`deploy.yaml`、`sha256.txt`、`provenance.json`、`README.md`（放行表）。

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

## （后续阶段）

`cqd sim` / `cqd real` / `cqd review` / `cqd compare` 在 P4–P5 落地，选项表届时补在这里。
