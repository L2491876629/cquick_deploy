# 机器人

## 注册表

`src/cquick_deploy/robots/__init__.py` 里注册；目前只有 **`k1`**。`deployments/<name>/deploy.yaml` 的 `robot.type` 选它。
加一种机器人（例：`k1_parallel` 并联踝、`t1`）= 新增 `robots/<name>.py` + `assets/robots/<NAME>/`，不改其它层。

## K1

- **关节顺序来源**：上游 `booster_deploy/robots/booster.py` 的 `K1_CFG.joint_names`（22 个，头 2 + 臂 8 + 腿 12）。
  上游 `tasks/locomotion` 里那套交错序的 `policy_joint_names` **不用**。
- **命名归一**（`robots/k1.py::norm_joint`）：小写、去 `_joint`、去 `A/AA` 前缀（仅当后跟 left/right/head）：
  `Left_Hip_Pitch` / `Left_Hip_Pitch` / `left_hip_pitch_joint` → `left_hip_pitch`；
  `AAHead_yaw` → `head_yaw`；`aaleft_shoulder_pitch_joint` → `left_shoulder_pitch`。
- **契约 ↔ 机器人映射**：`map_contract(action_names, excluded_names)`，20 动作 + 2 头必须正好覆盖 22 个，否则报错。
- **资产**：`assets/robots/K1/`（官方 `booster_assets` 的 `robots/K1` 子集：`K1_22dof.xml` / `K1_22dof_parallel.xml` / urdf / 52 个 STL / BSD-3 LICENSE）。
  `assets.py` 解析优先级：`deployments/<name>/robot/`（两种摆法：`robot/robots/K1/K1_22dof.xml` 或 `robot/K1_22dof.xml`）> 库内默认。
- **gains（PD + 力矩限幅）**：写在 `deploy.yaml` 的 7 组里，`match` 用归一化关节名的 glob，必须不重不漏覆盖 22 个关节。

### K1 上游隐含的差异（部署时必须显式对齐，别抄上游的样例任务）

| 项 | 上游 `K1WalkControllerCfg` 样例 | 本库做法 |
|---|---|---|
| 关节顺序 | 交错（左右腿交替） | 契约 `action.names` 按名映射 |
| 默认站姿 | 近全 0，`prepare_state` 膝 0.105 | 契约默认角；`prepare_pose: contract_default` |
| PD | 腿阻尼 2、踝刚度 30、臂 4 | `deploy.yaml` 的 gains（K1 训练值：髋膝 80/4、踝 50/2、臂 10/1、头 4/0.25） |
| 力矩限幅 | 腿 30/35/20/40/20/20 | `deploy.yaml` 的 gains（K1 训练值：腰级硬件峰值 68/76/38.3/112/38.3） |
| `booster_assets` 依赖 | `from booster_assets import BOOSTER_ASSETS_DIR` | `shim.py` 垫片指向库内 `assets/`（真装了 booster_assets 时自动让路） |
