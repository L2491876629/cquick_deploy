"""k1_amp_walk_v3：AMP 行走训练（cquick_mjlab）导出的 metadata.json → 本库契约 v1。

事实来源（2026-12-21 由训练库 `cquick_mjlab` 的 B5500 模型 metadata 核对）：
  observation_names = frame_0[46] … frame_9[46], twist[3], joint_speed[20]  → 483
  每帧 46 = projected_gravity_b 3 + gyro_b 3 + (q − q_def) 20 + (上一拍原始动作 × scale) 20
  10 帧旧→新；reset 首帧铺满 10 槽（mjlab CircularBuffer backfill）；action_range = null（不裁）
  tail: command twist (vx, vy, yaw_rate) 3；joint_vel × 0.1 20
周期 0.02 s（metadata notes.period）。
"""

from __future__ import annotations

import re

from ..contract import (
    RECIPE_FRAME_HISTORY,
    ActionSpec,
    Contract,
    Field,
    ObservationSpec,
)
from . import register

NAME = "k1_amp_walk_v3"


@register(NAME)
def normalize(meta: dict) -> Contract:
    if meta.get("contract") != NAME:
        raise ValueError(f"不是 {NAME} 的 metadata：contract={meta.get('contract')!r}")

    obs_names = list(meta.get("observation_names", []))
    expect = [f"frame_{i}[46]" for i in range(10)] + ["twist[3]", "joint_speed[20]"]
    if obs_names != expect:
        raise ValueError(f"observation_names 与 v3 约定不一致：{obs_names}")
    if int(meta.get("observation_dim", -1)) != 483:
        raise ValueError(f"observation_dim={meta.get('observation_dim')}，v3 应为 483")
    if meta.get("action_range") is not None:
        raise ValueError(f"v3 约定 action_range=null（不裁），收到 {meta.get('action_range')!r}")

    period_s = 0.02
    notes = meta.get("notes") or {}
    m = re.search(r"([0-9]*\.?[0-9]+)\s*s", str(notes.get("period", "")))
    if m:
        period_s = float(m.group(1))

    frame_note = str(notes.get("frame", ""))
    for token in ("gravity", "gyro", "default", "action"):
        if token not in frame_note:
            raise ValueError(f"metadata notes.frame 缺 {token!r}，不敢按 v3 配方解析：{frame_note!r}")

    obs = ObservationSpec(
        recipe=RECIPE_FRAME_HISTORY,
        obs_dim=483,
        history=10,
        history_init="backfill_first",
        frame=[
            Field("projected_gravity_b", 3),
            Field("gyro_b", 3),
            Field("joint_pos_minus_default", 20),
            Field("prev_action_scaled", 20),
        ],
        tail=[
            Field("command_twist", 3),
            Field("joint_vel_scaled", 20, scale=0.1),
        ],
    )
    act = ActionSpec(
        names=list(meta["action_names"]),
        scale=[float(x) for x in meta["action_scale"]],
        default_joint_pos=[float(x) for x in meta["default_joint_pos"]],
        clip=None,
    )
    if act.dim != int(meta.get("action_dim", act.dim)):
        raise ValueError(f"action_dim={meta.get('action_dim')} 与 action_names 长度 {act.dim} 不一致")

    return Contract(
        name=NAME,
        period_s=period_s,
        observation=obs,
        action=act,
        excluded_joint_names=list(meta.get("excluded_joint_names", [])),
        adhoc={"source_metadata": meta},
    )
