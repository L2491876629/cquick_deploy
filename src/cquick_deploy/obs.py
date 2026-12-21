"""观测组装器：契约（frame_history_v1 配方）+ 机器人关节映射 → 逐拍 obs。

语义与训练一致（mjlab amp_walk v3 实测核对）：
  - 每拍先算当前帧 frame = [字段…]，把帧追加进长度 history 的队列；
  - 队列首帧（reset 后第一次）铺满全部 history 槽（mjlab CircularBuffer backfill）；
  - obs = 队列（旧→新）展平 + tail 字段；
  - frame 里的 prev_action_scaled 用「上一拍网络原始输出 × scale」，reset 时为 0。
调用顺序固定：reset() → build(state) → commit_action(raw) → build(state) → …
"""

from __future__ import annotations

import numpy as np

from .contract import Contract, Field
from .robots.k1 import ContractMapping


class ObsBuilder:
    def __init__(self, contract: Contract, mapping: ContractMapping):
        if contract.observation.recipe != "frame_history_v1":
            raise ValueError(f"ObsBuilder 只实现 frame_history_v1，收到 {contract.observation.recipe!r}")
        self.contract = contract
        self.mapping = mapping
        self._history: np.ndarray | None = None      # (history, frame_dim)
        self._prev_raw = np.zeros(contract.action_dim, dtype=np.float32)
        self._scale = np.asarray(contract.action.scale, dtype=np.float32)
        self._default = np.asarray(contract.action.default_joint_pos, dtype=np.float32)
        self._action_idx = np.asarray(mapping.action_idx, dtype=int)

    # ---------------- 状态机 ----------------
    def reset(self) -> None:
        self._history = None
        self._prev_raw = np.zeros(self.contract.action_dim, dtype=np.float32)

    def commit_action(self, raw_action) -> None:
        a = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if a.size != self.contract.action_dim:
            raise ValueError(f"raw_action 长度 {a.size} != {self.contract.action_dim}")
        self._prev_raw = a.copy()

    def target_from_action(self, raw_action) -> np.ndarray:
        """动作 → 20 维目标关节角：q = q_def + scale × raw（契约无 clip 就不裁）。"""
        a = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if self.contract.action.clip is not None:
            lo, hi = self.contract.action.clip
            a = np.clip(a, lo, hi)
        return self._default + self._scale * a

    # ---------------- 字段取值 ----------------
    def _get(self, f: Field, state: dict) -> np.ndarray:
        n = f.dim
        if f.field == "projected_gravity_b":
            v = np.asarray(state["projected_gravity_b"], dtype=np.float32)
        elif f.field == "gyro_b":
            v = np.asarray(state["gyro_b"], dtype=np.float32)
        elif f.field == "joint_pos_minus_default":
            v = np.asarray(state["joint_pos"], dtype=np.float32)[self._action_idx] - self._default
        elif f.field == "prev_action_scaled":
            v = self._prev_raw * self._scale
        elif f.field == "joint_vel_scaled":
            if f.scale is None:
                raise ValueError("joint_vel_scaled 未写 scale")
            v = np.asarray(state["joint_vel"], dtype=np.float32)[self._action_idx] * float(f.scale)
        elif f.field == "joint_pos":
            v = np.asarray(state["joint_pos"], dtype=np.float32)[self._action_idx]
        elif f.field == "joint_vel":
            v = np.asarray(state["joint_vel"], dtype=np.float32)[self._action_idx]
        elif f.field == "command_twist":
            v = np.asarray(state["command"], dtype=np.float32)
        else:  # pragma: no cover - contract.Field 已挡过
            raise ValueError(f"未知字段 {f.field}")
        v = v.reshape(-1).astype(np.float32)
        if v.size != n:
            raise ValueError(f"字段 {f.field} 拿到 {v.size} 维，契约要 {n}")
        return v

    def _pack(self, fields: list[Field], state: dict) -> np.ndarray:
        if not fields:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([self._get(f, state) for f in fields])

    # ---------------- 主入口 ----------------
    def build(self, state: dict) -> np.ndarray:
        spec = self.contract.observation
        frame = self._pack(spec.frame, state)  # (frame_dim,)
        if spec.history > 0:
            if self._history is None:
                if spec.history_init != "backfill_first":
                    raise ValueError(f"未实现的 history_init={spec.history_init!r}")
                self._history = np.tile(frame, (spec.history, 1))  # 首帧铺满
            else:
                self._history = np.concatenate([self._history[1:], frame[None, :]], axis=0)
            head = self._history.reshape(-1)
        else:
            head = frame
        tail = self._pack(spec.tail, state)
        obs = np.concatenate([head, tail]).astype(np.float32)
        if obs.size != self.contract.obs_dim:
            raise AssertionError(f"obs 长度 {obs.size} != {self.contract.obs_dim}")
        return obs
