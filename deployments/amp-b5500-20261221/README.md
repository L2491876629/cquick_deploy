# amp-b5500-20261221

- 契约：`k1_amp_walk_v3`（obs 483 → act 20，period 0.02s）
- 权重：`model.onnx`（sha256 `037835ef7eca9a7c14d75abd1f099292d45e3bfb833b97d887006e3fb230e83d`）
- 注册时间：2026-12-21T20:08:13+08:00

## 放行状态

| 闸 | 状态 | 备注 |
|---|---|---|
| A 静态契约（`cqd check`） | ✅ 2026-12-21 | A1–A11 全 PASS |
| B 对拍（ONNX↔训练 actor / obs↔训练 obs） | ✅ 2026-12-21 | B1 ONNX↔actor max 3.3e-6（ONNX 内含归一化）；B2 ObsBuilder↔训练源码复刻 0.0（真 env dump 未做） |
| C sim2sim | ⬜ 未跑 | P4 |
| D 真机 | ⬜ 未跑 | P5/P6 |
