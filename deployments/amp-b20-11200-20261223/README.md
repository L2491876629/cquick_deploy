# amp-b20-11200-20261223

- 契约：`k1_amp_walk_v3`（obs 483 → act 20，period 0.02s）
- 权重：`model.onnx`（sha256 `b753aaba2e6bb70a8657020ab647fab4294cc8c18b5da1963657a13ac7963dc3`）
- 来源：训练 run `k1_amp_walk/2026-12-23_11-39-21_o4_b20_stop_hold/model_11200.pt`（父 b18_10900；B20：奖励不变 + 新增 run_stop_hold 指令；wide DR；主部署候选）
- 注册时间：2026-12-23T17:19:37+08:00
- **本部署操作手册**：[操作手册.md](操作手册.md)（amp_walk 任务专属：命令、键位、超参数、B-Human 让路与恢复、分级放行）
- 源文件元数据：`provenance/`（metadata.json / summary.json / parent.json / train_config.json）

## 放行状态

| 闸 | 状态 | 备注 |
|---|---|---|
| A 静态契约（`cqd check`） | ✅ 2026-12-23 | A1–A11 全 PASS |
| B 对拍（ONNX↔训练 actor / obs↔训练 obs） | ✅ 2026-12-23 | B1 ONNX↔actor max|Δ|=5.245e-6（含归一化：Sub/Div/Gemm/Elu…；除数 vs std+1e-2 maxdiff=0）；B2 `ObsBuilder`↔训练源码复刻 max|Δ|=0.0 |
| C sim2sim | ✅ 2026-12-23 | `tools/gate_c.py amp-b20-11200-20261223`：12 例 0 摔倒；C0 站10s倾角5.1°；1.2→1.14；2.5→2.30（73拍饱和）；2.75→2.51（167拍饱和）；横移/倒走/转向/组合/停启均 fell=False；详表 `runs/gate_c_20261223-172039.md` |
| D 真机 | 🟡 部分通过（2026-12-23，`.162`） | D0/D2 通过；低速/中速+停启稳定（≤2.0 m/s 短时、急停 2 m/s 能停稳）；D5 高速失败（现场：原地加速 >2.5 m/s 摔；日志 2.25/2.5/2.75 均 0.9–2.5s 触 60° guard_stop）；高速转弯场地受限未测；D3 的 0.55/1.1 未单独成段（0.275 已测）；不做全闸放行，限速 ≤2.0 m/s；详见 `K1 AMP行走训练/05-真机数据/20261223-162-amp-b20-11200/README.md` |

## 备注
- B20 训练状态：wide 四档 still 1.0、stop .527–.542（N8，off/light/medium/wide），5s跑→零命令严格直立 4.22s，臂角静止/奔跑对称；30N 压力测试（impact档，3×512 env×1200步）3072 episodes **0摔倒**、max tilt 45.4°。
- 30N 结果只证明“不摔倒”；impact/受击下运动性能会退化，B21/B22 分支未升主父。
- 本部署只冻结 ONNX/契约/增益/包络；后续任何权重/PD/包络改动必须新建部署名（见框架 HANDOFF）。
- 已上真机 `.162`（2026-12-23）：D 部分通过（D0/D2/D4 过，D5 高速摔）；A/B/C 通过不等于全速度真机通过；测试数据在 `K1 AMP行走训练/05-真机数据/20261223-162-amp-b20-11200/`。
