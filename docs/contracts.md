# 契约（contract）

契约描述「这个权重怎么喂、怎么用」。**不含** PD、力矩限幅、指令包络、守卫阈值——那些是具体部署的决策项，在 `deploy.yaml`。

一个部署文件夹里的 `contract.json` 长这样：

```json
{ "raw_metadata": { …训练侧导出的 metadata 原样… }, "normalized": { …cquick_deploy.contract/v1… } }
```

`normalized` 是本库的唯一消费格式。

## cquick_deploy.contract/v1

```json
{
  "schema": "cquick_deploy.contract/v1",
  "name": "k1_amp_walk_v3",
  "period_s": 0.02,
  "robot": "k1",
  "observation": {
    "recipe": "frame_history_v1",
    "obs_dim": 483,
    "history": 10,
    "history_init": "backfill_first",
    "frame": [
      {"field": "projected_gravity_b", "dim": 3},
      {"field": "gyro_b", "dim": 3},
      {"field": "joint_pos_minus_default", "dim": 20},
      {"field": "prev_action_scaled", "dim": 20}
    ],
    "tail": [
      {"field": "command_twist", "dim": 3},
      {"field": "joint_vel_scaled", "dim": 20, "scale": 0.1}
    ]
  },
  "action": {
    "names": ["Left_Shoulder_Pitch", "…20 个…"],
    "scale": [0.35, "…"],
    "default_joint_pos": [0.0, -1.4, "…"],
    "clip": null
  },
  "excluded_joint_names": ["Head_Yaw", "Head_Pitch"]
}
```

| 字段 | 含义 |
|---|---|
| `period_s` | 策略控制周期（秒）；部署 `period_s` 必须与它一致 |
| `robot` | 机器人注册名（目前 `k1`） |
| `observation.recipe` | 目前只有 `frame_history_v1` |
| `observation.history` | 帧历史长度（0 = 无历史） |
| `observation.history_init` | `backfill_first`：reset 后第一帧铺满全部历史槽（与 mjlab CircularBuffer 一致） |
| `observation.frame` | 每拍一帧，按顺序拼字段；`history` 帧旧→新展平后接 `tail` |
| `observation.tail` | 历史之后追加的字段（如命令、当前关节速度） |
| `action.names` | 动作顺序 = 网络输出的关节顺序（必须能被机器人识别） |
| `action.scale` | 目标角 = `default_joint_pos + scale × raw`（逐关节） |
| `action.default_joint_pos` | 同上（逐关节，长度 = 动作数） |
| `action.clip` | `null` = 不裁（与训练一致）；或 `[lo, hi]` |
| `excluded_joint_names` | 不被策略控、固定为默认角的关节（K1 的两个头关节） |

**必须满足**：`obs_dim = (Σframe.dim) × max(1, history) + Σtail.dim`，否则契约加载就报错。

## 字段词表（frame / tail 都能用）

| field | 维度 | 取值 | 备注 |
|---|---|---|---|
| `projected_gravity_b` | 3 | 机体系投影重力（世界 −Z 旋到机体系） | 真机：IMU 姿态 |
| `gyro_b` | 3 | 机体系角速度 rad/s | 真机：IMU gyro |
| `joint_pos_minus_default` | N | `q_机器人[动作关节] − default_joint_pos` | 契约动作顺序 |
| `joint_pos` / `joint_vel` | N | 同上/关节速度（未减默认、未缩放） | |
| `joint_vel_scaled` | N | `dq_机器人[动作关节] × scale` | 必须写 `scale`（v3 = 0.1） |
| `prev_action_scaled` | N | 上一拍**网络原始输出** × `action.scale`（不裁） | reset 时为 0 |
| `command_twist` | 3 | 机身系命令 `(vx m/s, vy m/s, yaw_rate rad/s)` | 部署包络钳制后 |

## 历史语义（与训练一致，已核对 mjlab 源码）

1. 每拍先构造当前帧；
2. 首次（reset 后）把这一帧复制 `history` 份铺满队列；之后每拍把最旧一帧挤掉、追加新帧；
3. `obs = 队列（旧→新）展平 + tail`；
4. `prev_action_scaled` 用**上一拍**的输出；reset 时为 0；用 `ObsBuilder.commit_action(raw)` 提交；
5. 调用顺序：`reset() → build(state) → commit_action(raw) → build(state) → …`

## 注册新契约的两种方式

**A. 零代码（推荐给其他人）**：把自己的观测/动作写成上面的 v1 JSON，`cqd register --contract my_contract.json`。
只要配方是 `frame_history_v1` 且字段在词表里，就能直接跑。

**B. 加适配器**（训练侧 metadata 格式不同但语义等价）：

1. 在 `src/cquick_deploy/adapters/` 新建 `<name>.py`，用 `@register("<metadata 的 contract 字段>")` 装饰一个 `normalize(meta: dict) -> Contract` 函数；
2. 在 `adapters/__init__.py` 末尾 import 它（照 `amp_walk_v3` 的样子）；
3. 写一个单元测试断言维度/默认角/scale/历史初始化。

## 现有适配器

| metadata `contract` | 适配器 | 说明 |
|---|---|---|
| `k1_amp_walk_v3` | `adapters/amp_walk_v3.py` | 483 = 10×46 + 3 + 20；帧 46 = 重力3+陀螺3+(q−q_def)20+(上拍原始动作×scale)20；无 clip；头 2 关节排除 |
