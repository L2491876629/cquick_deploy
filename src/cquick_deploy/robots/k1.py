"""K1 机器人规格：以上游 booster_deploy 的 K1_CFG 为唯一关节顺序来源。

做三件事（都只读上游，不改上游）：
  1. 关节名归一化匹配（训练侧 "Left_Hip_Pitch" / 上游 "Left_Hip_Pitch" / MJCF "left_hip_pitch_joint"
     统一成 "left_hip_pitch"）；
  2. 契约（动作名 + 排除名）→ 机器人 22 关节的一一映射，重名/漏项直接报错；
  3. deploy.yaml 的 gains 组 → 22 维 kp / kd / effort_limit / default_pos / prepare_pos 数组。
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# 归一化后 22 关节里“头”的两个（训练不控，部署固定为默认角）
HEAD_JOINTS = ("head_yaw", "head_pitch")


def norm_joint(name: str) -> str:
    """把任意来源的关节名归一到小写下划线、去 _joint、去 A/AA 前缀。

    'Left_Hip_Pitch' -> 'left_hip_pitch'；'AAHead_yaw' -> 'head_yaw'；
    'left_hip_pitch_joint' -> 'left_hip_pitch'；'Ankle_Pitch' 不受前缀规则影响。
    """
    s = name.strip().lower()
    if s.endswith("_joint"):
        s = s[: -len("_joint")]
    for pref in ("aa", "a"):
        if s.startswith(pref) and s[len(pref):].startswith(("left", "right", "head")):
            return s[len(pref):]
    return s


@lru_cache(maxsize=1)
def k1_joint_names() -> tuple[str, ...]:
    """上游 K1_CFG 的 22 个关节顺序（单一来源）。"""
    from ..shim import import_upstream

    booster = import_upstream("booster_deploy.robots.booster")
    return tuple(booster.K1_CFG.joint_names)


@lru_cache(maxsize=1)
def k1_norm_names() -> tuple[str, ...]:
    return tuple(norm_joint(n) for n in k1_joint_names())


def k1_index(name: str) -> int:
    n = norm_joint(name)
    names = k1_norm_names()
    if n not in names:
        raise KeyError(f"K1 没有关节 {name!r}（归一化 {n!r}）；可用：{list(names)}")
    return names.index(n)


@dataclass(frozen=True)
class ContractMapping:
    """契约的 20 个动作关节 / 排除关节 在机器人 22 关节里的下标。"""

    action_idx: tuple[int, ...]   # 长度 = 契约动作数，顺序 = 契约动作顺序
    excluded_idx: tuple[int, ...]  # 头等不被策略控的关节（固定默认角）

    def full_cover(self, n_robot: int) -> None:
        used = list(self.action_idx) + list(self.excluded_idx)
        if len(set(used)) != len(used):
            raise ValueError(f"契约映射有重复关节：action={self.action_idx}, excluded={self.excluded_idx}")
        missing = sorted(set(range(n_robot)) - set(used))
        if missing:
            names = [k1_norm_names()[i] for i in missing]
            raise ValueError(f"契约没覆盖到 K1 关节：{names}（补到 action 或 excluded_joint_names 里）")


def map_contract(action_names: list[str], excluded_names: list[str]) -> ContractMapping:
    am = tuple(k1_index(n) for n in action_names)
    ex = tuple(k1_index(n) for n in excluded_names)
    m = ContractMapping(action_idx=am, excluded_idx=ex)
    m.full_cover(len(k1_norm_names()))
    return m


@dataclass(frozen=True)
class K1Gains:
    stiffness: np.ndarray      # (22,)
    damping: np.ndarray        # (22,)
    effort_limit: np.ndarray   # (22,)


def gains_from_groups(groups: dict, n_robot: int | None = None) -> K1Gains:
    """deploy.yaml 的 robot.gains 组 → 22 维数组；必须不重不漏覆盖 22 个关节。"""
    names = k1_norm_names()
    n = n_robot or len(names)
    kp = np.full(n, np.nan)
    kd = np.full(n, np.nan)
    eff = np.full(n, np.nan)
    hit = np.zeros(n, dtype=int)
    for gname, g in groups.items():
        pats = g.get("match")
        if not pats:
            raise ValueError(f"gains 组 {gname!r} 缺 match")
        if not all(k in g for k in ("stiffness", "damping", "effort")):
            raise ValueError(f"gains 组 {gname!r} 需要 stiffness/damping/effort 三项")
        idx = [i for i, nm in enumerate(names) if any(fnmatch.fnmatch(nm, p.lower()) for p in pats)]
        if not idx:
            raise ValueError(f"gains 组 {gname!r} 的 match {pats} 没匹配到任何 K1 关节")
        for i in idx:
            hit[i] += 1
            kp[i] = float(g["stiffness"])
            kd[i] = float(g["damping"])
            eff[i] = float(g["effort"])
    dup = [names[i] for i in range(n) if hit[i] > 1]
    miss = [names[i] for i in range(n) if hit[i] == 0]
    if dup or miss:
        raise ValueError(f"gains 组覆盖错误：重复 {dup}，缺失 {miss}")
    return K1Gains(kp, kd, eff)
