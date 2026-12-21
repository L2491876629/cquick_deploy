"""策略：按部署文件夹里的契约做观测 → ONNX（onnxruntime）→ 动作 → 22 关节目标。

不继承任何上游样例策略；只继承上游 Policy 抽象（reset/inference）。
守卫（指令包络 + 倾角判摔）在这里做，因为它是「每拍决策」的一部分。
"""

from __future__ import annotations

import numpy as np
import torch

from .guard import Guard
from .obs import ObsBuilder
from .shim import ensure_booster_deploy_on_path, install_assets_shim
from .util import projected_gravity, tilt_from_gravity

ensure_booster_deploy_on_path()
install_assets_shim()

from booster_deploy.controllers.base_controller import Policy  # noqa: E402
from booster_deploy.controllers.controller_cfg import PolicyCfg  # noqa: E402
from booster_deploy.utils.isaaclab.configclass import configclass  # noqa: E402


@configclass
class CqPolicyCfg(PolicyCfg):
    """在上游 PolicyCfg 基础上只多一个字段：部署文件夹路径。"""

    deployment_dir: str = ""


class AmpPolicy(Policy):
    def __init__(self, cfg: CqPolicyCfg, controller):
        super().__init__(cfg, controller)
        import onnxruntime as ort

        from .runtime import load_deployment

        self.dep = load_deployment(cfg.deployment_dir)
        self.guard = Guard.from_cfg(self.dep.envelope, self.dep.guard_cfg)
        self.builder = ObsBuilder(self.dep.contract, self.dep.mapping)
        self.default22 = self.dep.default22
        self.action_idx = np.asarray(self.dep.mapping.action_idx, dtype=int)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.dep.onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.stop_requested = False
        self.stop_reason = ""
        self.last_step: dict | None = None
        self._last_target22: np.ndarray | None = None

    # ---- 上游接口 ----
    def reset(self) -> None:
        self.builder.reset()
        self.stop_requested = False
        self.stop_reason = ""
        self.last_step = None
        self._last_target22 = None

    def inference(self) -> torch.Tensor:
        data = self.controller.robot.data
        quat = data.root_quat_w.detach().cpu().numpy().astype(np.float32)
        q = data.joint_pos.detach().cpu().numpy().astype(np.float32)
        dq = data.joint_vel.detach().cpu().numpy().astype(np.float32)
        gyro = data.root_ang_vel_b.detach().cpu().numpy().astype(np.float32)

        grav = projected_gravity(quat)
        tilt = tilt_from_gravity(grav)

        vc = self.controller.vel_command
        cmd_raw = (
            np.array([vc.lin_vel_x, vc.lin_vel_y, vc.ang_vel_yaw], dtype=np.float32)
            if vc is not None
            else np.zeros(3, dtype=np.float32)
        )
        cmd, clamped = self.guard.clamp_command(cmd_raw)
        level = self.guard.level(tilt)

        state = {
            "projected_gravity_b": grav,
            "gyro_b": gyro,
            "joint_pos": q,
            "joint_vel": dq,
            "command": cmd,
        }
        obs = self.builder.build(state)
        prev_action = self.builder._prev_raw.copy()

        if level == "stop":
            self.stop_requested = True
            self.stop_reason = f"tilt {tilt:.1f}deg >= {self.guard.tilt_stop_deg}deg"
            target22 = (self._last_target22 if self._last_target22 is not None else self.default22).copy()
            self.last_step = {
                "obs": obs, "raw_action": np.zeros(self.dep.contract.action_dim, np.float32),
                "prev_action": prev_action, "target": target22, "cmd": cmd, "cmd_raw": cmd_raw,
                "tilt_deg": float(tilt), "clamped": float(clamped), "warn": 1.0,
            }
            return torch.from_numpy(target22.astype(np.float32))

        raw = self.session.run(None, {self.input_name: obs[None, :]})[0][0].astype(np.float32)
        self.builder.commit_action(raw)
        t20 = self.builder.target_from_action(raw)
        target22 = self.default22.copy()
        target22[self.action_idx] = t20
        self._last_target22 = target22

        self.last_step = {
            "obs": obs, "raw_action": raw, "prev_action": prev_action, "target": target22,
            "cmd": cmd, "cmd_raw": cmd_raw, "tilt_deg": float(tilt),
            "clamped": float(clamped), "warn": float(level == "warn"),
        }
        return torch.from_numpy(target22.astype(np.float32))
