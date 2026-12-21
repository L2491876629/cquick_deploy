"""把部署文件夹加载成一个可运行对象（Deployment）并生成上游 ControllerCfg。

上游 booster_deploy 只做被读：JointCfg/ControllerCfg/PolicyCfg 都在这里按 deploy.yaml + 契约 + 资产拼出来。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .assets import mjcf_for, resolve_assets
from .contract import Contract, normalize_contract
from .deploy_cfg import load_deploy_yaml, resolve_deployment_ref
from .robots import get_robot
from .robots.k1 import ContractMapping, K1Gains, gains_from_groups, k1_joint_names, map_contract
from .shim import ensure_booster_deploy_on_path, install_assets_shim

# mjlab HOME_KEYFRAME.pos z（booster_mjlab/robots/booster_k1/k1_constants.py:44）
K1_INIT_Z = 0.5125


@dataclass
class Deployment:
    dir: Path
    cfg: dict
    contract: Contract
    mapping: ContractMapping
    gains: K1Gains
    joint_names: list[str]
    default22: np.ndarray
    assets_root: Path
    assets_source: str
    mjcf: Path
    onnx: Path
    envelope: dict
    guard_cfg: dict
    logging: dict

    @property
    def name(self) -> str:
        return str(self.cfg["deployment"])

    @property
    def action_idx(self) -> list[int]:
        return list(self.mapping.action_idx)

    @property
    def period_s(self) -> float:
        return float(self.contract.period_s)

    @property
    def robot_type(self) -> str:
        return str(self.cfg["robot"].get("type", "k1"))


def load_deployment(deployment: str | Path, deployments_root: Path | None = None) -> Deployment:
    dep_dir = resolve_deployment_ref(str(deployment), deployments_root)
    cfg = load_deploy_yaml(dep_dir)

    contract_payload = __import__("json").loads((dep_dir / cfg["contract"].get("file", "contract.json")).read_text(encoding="utf-8"))
    contract = normalize_contract(contract_payload)

    robot_name = str(cfg["robot"].get("type", "k1"))
    get_robot(robot_name)  # 校验已注册
    mapping = map_contract(contract.action.names, contract.excluded_joint_names)
    gains = gains_from_groups(cfg["robot"]["gains"])

    default22 = np.zeros(len(k1_joint_names()), dtype=np.float32)
    default22[list(mapping.action_idx)] = np.asarray(contract.action.default_joint_pos, dtype=np.float32)

    mjcf_name = str(cfg["robot"].get("mjcf", "K1_22dof.xml"))
    assets_root, source = resolve_assets(robot_name, dep_dir, mjcf_name)
    mjcf = mjcf_for(robot_name, assets_root, source, mjcf_name)

    model_file = cfg["model"].get("file", "model.onnx")
    onnx = dep_dir / model_file
    if not onnx.is_file():
        raise FileNotFoundError(f"部署缺权重：{onnx}")

    return Deployment(
        dir=dep_dir,
        cfg=cfg,
        contract=contract,
        mapping=mapping,
        gains=gains,
        joint_names=list(k1_joint_names()),
        default22=default22,
        assets_root=assets_root,
        assets_source=source,
        mjcf=mjcf,
        onnx=onnx,
        envelope=dict(cfg["command_envelope"]),
        guard_cfg=dict(cfg["guard"]),
        logging=dict(cfg.get("logging", {})),
    )


def build_controller_cfg(dep: Deployment, *, init_z: float = K1_INIT_Z, init_quat=(1.0, 0.0, 0.0, 0.0), decimation: int = 10):
    """生成上游 ControllerCfg（机器人 PD/限幅/默认角/prepare 姿态都来自本部署）。"""
    ensure_booster_deploy_on_path()
    install_assets_shim()

    from booster_deploy.controllers.controller_cfg import (
        BoosterRobotControllerCfg,
        ControllerCfg,
        MujocoControllerCfg,
        PrepareStateCfg,
        VelocityCommandCfg,
    )
    from booster_deploy.robots.booster import K1_CFG

    from .policy import AmpPolicy, CqPolicyCfg

    kp = dep.gains.stiffness.astype(np.float32)
    kd = dep.gains.damping.astype(np.float32)
    eff = dep.gains.effort_limit.astype(np.float32)

    robot_cfg = K1_CFG.replace(
        default_joint_pos=dep.default22.tolist(),
        joint_stiffness=kp.tolist(),
        joint_damping=kd.tolist(),
        effort_limit=eff.tolist(),
        mjcf_path=str(dep.mjcf),
        # 进 kCustom 的插值目标 = 契约默认站姿；插值期间用同一套 PD（不用 350 那套硬撑）
        prepare_state=PrepareStateCfg(stiffness=kp.tolist(), damping=kd.tolist(), joint_pos=dep.default22.tolist()),
    )

    env = dep.envelope
    vel_cfg = VelocityCommandCfg(
        vx_max=float(max(abs(env["vx"][0]), abs(env["vx"][1]))),
        vy_max=float(max(abs(env["vy"][0]), abs(env["vy"][1]))),
        vyaw_max=float(max(abs(env["wz"][0]), abs(env["wz"][1]))),
    )
    policy_cfg = CqPolicyCfg(
        constructor=AmpPolicy,
        checkpoint_path=str(dep.onnx),
        enable_safety_fallback=False,  # 守卫在我们自己的 policy 里（倾角阈值来自 deploy.yaml）
        deployment_dir=str(dep.dir),
    )
    return ControllerCfg(
        policy_dt=dep.period_s,
        robot=robot_cfg,
        vel_command=vel_cfg,
        policy=policy_cfg,
        mujoco=MujocoControllerCfg(
            init_pos=[0.0, 0.0, float(init_z)],
            init_quat=list(init_quat),
            decimation=int(decimation),
            log_states=None,
        ),
        booster=BoosterRobotControllerCfg(),
    )
