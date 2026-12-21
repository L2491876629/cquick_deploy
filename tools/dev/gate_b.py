"""闸 B（对拍）——开发期一次性工具，**只在有 cquick_mjlab 的 WSL 环境里跑**（库本身不依赖它）。

跑法（WSL Ubuntu-22.04）：
    source ~/cquick_mjlab/scripts/env.sh
    python /mnt/d/K1机器人项目/K1部署框架/cquick_deploy/tools/dev/gate_b.py

查两件事：
  B1  ONNX 与训练 actor（model_*.pt 的 actor_state_dict）同一输入逐元素一致；
      并核对 ONNX 里的归一化除数到底等于什么（证明 normalizer 已在图中，部署不得再归一化）。
  B2  本库 ObsBuilder 的 483 维装配（历史 10 帧旧→新、首帧铺满、prev_action=上拍 raw×scale、
      twist、joint_vel×0.1）与训练源码 `mdp.frame` / `amp_walk/config.py` 的语义一致
      （把源码抄成独立参考实现，喂同一串随机状态逐拍比）。

事实依据（训练源码，2026-12-21 读取）：
  - cquick_mjlab/src/cquick_mjlab/tasks/amp_walk/mdp.py:172-176
      frame = cat(projected_gravity_b, root_link_ang_vel_b, joint_pos-default_joint_pos, raw_action*scale)
      speed = joint_vel * .1
  - config.py:105-107  actor group = history(frame,10,flatten), command(twist), joint_speed
  - mjlab CircularBuffer: reset 后第一次 append 把该值铺满整个历史
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

RUN = Path("/home/ros2/cquick_mjlab/logs/rsl_rl/k1_amp_walk/2026-12-21_11-20-41_o4_q02_v250_t10")
ONNX = RUN / "model_5500.onnx"
CKPT = RUN / "model_5500.pt"
REPO = Path(__file__).resolve().parents[2]  # cquick_deploy/

sys.path.insert(0, str(REPO / "src"))

from cquick_deploy.adapters import normalize_metadata  # noqa: E402
from cquick_deploy.obs import ObsBuilder  # noqa: E402
from cquick_deploy.robots.k1 import map_contract  # noqa: E402
import json  # noqa: E402


def torch_actor(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    W = [sd[f"mlp.{i}.weight"] for i in (0, 2, 4, 6)]
    B = [sd[f"mlp.{i}.bias"] for i in (0, 2, 4, 6)]
    mean = sd["obs_normalizer._mean"]
    std = sd["obs_normalizer._std"]

    def f(x: torch.Tensor) -> torch.Tensor:
        z = (x - mean) / (std + 1e-2)  # rsl_rl EmpiricalNormalization（下面用 ONNX 约束再证）
        for i, (w, b) in enumerate(zip(W, B)):
            z = z @ w.T + b
            if i < 3:
                z = torch.nn.functional.elu(z)
        return z

    return f


def b1_actor_vs_onnx() -> None:
    import onnx
    import onnxruntime as ort

    f = torch_actor(CKPT)
    m = onnx.load(str(ONNX))
    div = [onnx.numpy_helper.to_array(i).reshape(-1) for i in m.graph.initializer if i.name.startswith("onnx::Div")][0]
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
    std = sd["obs_normalizer._std"].numpy().reshape(-1)
    d_norm = float(np.abs(div - (std + 1e-2)).max())
    print(f"[B1] ONNX 归一化除数 vs (std+1e-2): maxdiff = {d_norm:.3e}")
    ops = [n.op_type for n in m.graph.node]
    print(f"[B1] ONNX 节点: {ops}")

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, (64, 483)).astype(np.float32)
    with torch.no_grad():
        y = f(torch.from_numpy(x)).numpy()
    yo = np.concatenate([sess.run(None, {"obs": x[i : i + 1]})[0] for i in range(x.shape[0])])
    diff = float(np.abs(y - yo).max())
    print(f"[B1] actor(torch) vs ONNX 64x483 随机obs：max|Δ| = {diff:.3e}   ({'PASS' if diff < 1e-4 else 'FAIL'} <1e-4)")


def _training_reference_obs(seq_states, seq_raw, contract) -> np.ndarray:
    """独立参考实现：照训练源码 mdp.frame / speed / actor group 写。"""
    n = contract.action_dim
    default = np.array(contract.action.default_joint_pos, dtype=np.float32)
    scale = np.array(contract.action.scale, dtype=np.float32)
    hist: deque[np.ndarray] = deque(maxlen=10)
    prev = np.zeros(n, dtype=np.float32)
    outs = []
    for st, raw in zip(seq_states, seq_raw):
        frame = np.concatenate([
            st["projected_gravity_b"].astype(np.float32),
            st["gyro_b"].astype(np.float32),
            st["joint_pos"].astype(np.float32) - default,   # 训练里 robot 只有 20 关节
            prev * scale,
        ])
        assert frame.size == 46
        if not hist:
            for _ in range(10):
                hist.append(frame)      # CircularBuffer reset 后首帧铺满
        else:
            hist.append(frame)
        obs = np.concatenate([*hist, st["command"].astype(np.float32), st["joint_vel"].astype(np.float32) * 0.1])
        outs.append(obs)
        prev = raw_ = raw
    return np.stack(outs)


def b2_obs_assembly(seed: int = 0, steps: int = 30) -> None:
    meta = json.loads((RUN / "params" / "metadata.json").read_text())
    contract = normalize_metadata(meta)
    mapping = map_contract(contract.action.names, contract.excluded_joint_names)
    ref = _training_reference_obs.__globals__  # noqa: F841
    b = ObsBuilder(contract, mapping)
    b.reset()
    rng = np.random.default_rng(seed)
    # 参考实现用 20 维关节；ObsBuilder 用 22 维机器人顺序，这里把同一份数据摊到 22 维
    q20_all, dq20_all = [], []
    states22, raws = [], []
    for _ in range(steps):
        q20 = rng.normal(0, 0.3, 20).astype(np.float32)
        dq20 = rng.normal(0, 1.0, 20).astype(np.float32)
        q22 = np.zeros(22, dtype=np.float32)
        dq22 = np.zeros(22, dtype=np.float32)
        q22[list(mapping.action_idx)] = q20
        dq22[list(mapping.action_idx)] = dq20
        q20_all.append(q20)
        dq20_all.append(dq20)
        states22.append({
            "projected_gravity_b": rng.normal(0, 1, 3).astype(np.float32),
            "gyro_b": rng.normal(0, 1, 3).astype(np.float32),
            "joint_pos": q22,
            "joint_vel": dq22,
            "command": rng.uniform([-0.5, -0.5, -1], [2.75, 0.5, 1]).astype(np.float32),
        })
        raws.append(rng.normal(0, 1, 20).astype(np.float32))

    # 参考输入：20 维关节（训练 robot 只有 20 关节）
    ref_states = [
        {"projected_gravity_b": s["projected_gravity_b"], "gyro_b": s["gyro_b"],
         "joint_pos": q20_all[i], "joint_vel": dq20_all[i], "command": s["command"]}
        for i, s in enumerate(states22)
    ]
    ref_obs = _training_reference_obs(ref_states, raws, contract)

    maxd = 0.0
    for i, s in enumerate(states22):
        obs = b.build(s)
        maxd = max(maxd, float(np.abs(obs - ref_obs[i]).max()))
        b.commit_action(raws[i])
    print(f"[B2] ObsBuilder vs 训练源码复刻（{steps} 拍随机状态，含首帧铺满/prev_action/尾部） max|Δ| = {maxd:.3e}   ({'PASS' if maxd < 1e-5 else 'FAIL'} <1e-5)")


if __name__ == "__main__":
    b1_actor_vs_onnx()
    b2_obs_assembly()
