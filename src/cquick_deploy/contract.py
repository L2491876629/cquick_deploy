"""契约（contract）：描述「这个权重怎么喂、怎么用」的机器可读说明书。

本库自有格式 cquick_deploy.contract/v1（见 docs/contracts.md）；
也接受训练侧导出的 metadata.json（k1_amp_walk_v3 …），经 adapters 归一成 v1。
契约**不含** PD / 力矩限幅 / 指令包络 —— 那些是具体部署的决策项，写在 deploy.yaml。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_V1 = "cquick_deploy.contract/v1"
RECIPE_FRAME_HISTORY = "frame_history_v1"

KNOWN_FIELDS = (
    "projected_gravity_b",
    "gyro_b",
    "joint_pos_minus_default",
    "prev_action_scaled",
    "joint_vel_scaled",
    "joint_pos",
    "joint_vel",
    "command_twist",
)


@dataclass
class Field:
    field: str
    dim: int
    scale: float | None = None

    def to_dict(self) -> dict:
        d = {"field": self.field, "dim": int(self.dim)}
        if self.scale is not None:
            d["scale"] = float(self.scale)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Field":
        f = d.get("field")
        if f not in KNOWN_FIELDS:
            raise ValueError(f"契约字段 {f!r} 不认识；支持：{KNOWN_FIELDS}（要新的得加 adapter）")
        return cls(field=f, dim=int(d["dim"]), scale=d.get("scale"))


@dataclass
class ObservationSpec:
    recipe: str
    obs_dim: int
    frame: list[Field]
    tail: list[Field]
    history: int = 0
    history_init: str = "backfill_first"   # 与训练一致：首帧铺满全部历史槽

    def frame_dim(self) -> int:
        return sum(f.dim for f in self.frame)

    def tail_dim(self) -> int:
        return sum(f.dim for f in self.tail)

    def to_dict(self) -> dict:
        return {
            "recipe": self.recipe,
            "obs_dim": self.obs_dim,
            "history": self.history,
            "history_init": self.history_init,
            "frame": [f.to_dict() for f in self.frame],
            "tail": [f.to_dict() for f in self.tail],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ObservationSpec":
        o = cls(
            recipe=d.get("recipe", RECIPE_FRAME_HISTORY),
            obs_dim=int(d["obs_dim"]),
            frame=[Field.from_dict(x) for x in d.get("frame", [])],
            tail=[Field.from_dict(x) for x in d.get("tail", [])],
            history=int(d.get("history", 0)),
            history_init=d.get("history_init", "backfill_first"),
        )
        expect = o.frame_dim() * (o.history or 1) + o.tail_dim()
        if expect != o.obs_dim:
            raise ValueError(f"契约 obs_dim={o.obs_dim} 与配方算出的 {expect} 不符")
        return o


@dataclass
class ActionSpec:
    names: list[str]
    scale: list[float]
    default_joint_pos: list[float]
    clip: list[float] | None = None

    def __post_init__(self) -> None:
        n = len(self.names)
        if len(self.scale) != n or len(self.default_joint_pos) != n:
            raise ValueError(f"动作名 {n} / scale {len(self.scale)} / default {len(self.default_joint_pos)} 长度不一致")
        if len(set(self.names)) != n:
            raise ValueError("动作名有重复")
        if any(s == 0 for s in self.scale):
            raise ValueError("action_scale 有 0")
        if self.clip is not None and len(self.clip) != 2:
            raise ValueError("clip 只能是 null 或 [lo, hi]")

    @property
    def dim(self) -> int:
        return len(self.names)

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "scale": [float(x) for x in self.scale],
            "default_joint_pos": [float(x) for x in self.default_joint_pos],
            "clip": None if self.clip is None else [float(x) for x in self.clip],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActionSpec":
        return cls(
            names=list(d["names"]),
            scale=[float(x) for x in d["scale"]],
            default_joint_pos=[float(x) for x in d["default_joint_pos"]],
            clip=d.get("clip"),
        )


@dataclass
class Contract:
    name: str
    period_s: float
    observation: ObservationSpec
    action: ActionSpec
    excluded_joint_names: list[str] = field(default_factory=list)
    robot: str = "k1"
    schema: str = SCHEMA_V1
    adhoc: dict[str, Any] = field(default_factory=dict)  # 适配器附加信息（如原 metadata）

    @property
    def obs_dim(self) -> int:
        return self.observation.obs_dim

    @property
    def action_dim(self) -> int:
        return self.action.dim

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "name": self.name,
            "period_s": self.period_s,
            "robot": self.robot,
            "observation": self.observation.to_dict(),
            "action": self.action.to_dict(),
            "excluded_joint_names": list(self.excluded_joint_names),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Contract":
        if d.get("schema") != SCHEMA_V1:
            raise ValueError(f"契约 schema={d.get('schema')!r} 不是 {SCHEMA_V1}")
        return cls(
            name=d["name"],
            period_s=float(d["period_s"]),
            observation=ObservationSpec.from_dict(d["observation"]),
            action=ActionSpec.from_dict(d["action"]),
            excluded_joint_names=list(d.get("excluded_joint_names", [])),
            robot=d.get("robot", "k1"),
            schema=d["schema"],
        )


def normalize_contract(payload: dict) -> Contract:
    """把「契约文件内容」归一成 Contract。

    payload 可以是：
      - 本库 v1 契约：{"schema": "cquick_deploy.contract/v1", ...}
      - 已注册的原始 metadata：{"contract": "k1_amp_walk_v3", ...} → 走 adapters
      - 包装体：{"raw_metadata": {...}, "normalized": {...}}（register 写出的 contract.json）
    """
    if "normalized" in payload and isinstance(payload["normalized"], dict):
        return Contract.from_dict(payload["normalized"])
    if payload.get("schema") == SCHEMA_V1:
        return Contract.from_dict(payload)
    if "contract" in payload:
        from .adapters import normalize_metadata

        return normalize_metadata(payload)
    raise ValueError("不是认识的契约格式：既没有 schema=cquick_deploy.contract/v1，也没有 contract 字段")
