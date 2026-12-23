"""sim2real 壳：在带 ROS2 + booster SDK 的 Linux 机器（机器人板载或同网段 Linux PC）上跑。

沿用上游 BoosterRobotPortal：/low_state 订阅、/joint_ctrl 发布、500 步插值进 kCustom、
RemoteControlService（手柄优先，无手柄降级键盘 x/r/w s a d q e/space）。
我们只做三件事：套上策略（同一个 AmpPolicy）、写 50 Hz journal、按 deploy.yaml 选停机模式。
"""

from __future__ import annotations

import json
import multiprocessing as mp
import platform
import time
from pathlib import Path

import numpy as np

from .journal import Journal
from .runtime import Deployment, build_controller_cfg


def run_real(
    dep: Deployment,
    run_dir: Path,
    *,
    use_sim_time: bool = False,
    manifest_extra: dict | None = None,
    sdk_net: str = "127.0.0.1",
    hybrid: bool = False,
) -> int:
    if platform.system() != "Linux":
        raise RuntimeError(
            f"cqd real 只能在 Linux + ROS2 Humble + booster_robotics_sdk_python 的机器上跑"
            f"（机器人板载，或同网段 Linux PC 经 DDS 连机器人）；当前系统是 {platform.system()}。"
        )
    try:
        import rclpy  # noqa: F401
        import booster_robotics_sdk_python  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "缺少 ROS2 / booster SDK：先 `source /opt/ros/humble/setup.bash` 和 "
            "`source /opt/booster/BoosterRos2Interface/install/setup.bash`，并装 onnxruntime"
            "（见 cquick_deploy/docs/cli.md 真机一节）。"
            f" 原始错误：{e}"
        ) from e

    from .shim import import_upstream
    from .sim import make_manifest

    rc = import_upstream("booster_deploy.controllers.booster_robot_controller")
    Portal = rc.BoosterRobotPortal
    UpCtrl = rc.BoosterRobotController
    from booster_robotics_sdk_python import ChannelFactory, RobotMode

    # 上游 SDK 要求：B1LocoClient.Init() 前必须先初始化 ChannelFactory（板载默认走回环 127.0.0.1）；
    # 缺这一步时 B1LocoClient 的 rt/LocoApiTopic 无匹配端点，ChangeMode 会报 API call failed code=100。
    ChannelFactory.Instance().Init(0, sdk_net)

    cfg = build_controller_cfg(dep)
    stop_mode = str(dep.guard_cfg.get("stop_mode", "walking"))
    mode_map = {"walking": RobotMode.kWalking, "prepare": RobotMode.kPrepare, "damping": RobotMode.kDamping}
    if stop_mode not in mode_map:
        raise ValueError(f"stop_mode={stop_mode!r} 非法")
    log_obs = bool(dep.logging.get("save_obs", True))
    chunk_steps = int(dep.logging.get("chunk_steps", 500))

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(dep, mode="real", label=run_dir.name, extra={
        "stop_mode": stop_mode,
        "hybrid": hybrid,
        "use_sim_time": use_sim_time,
        "note": "真机：手柄优先 / 键盘 x=进kCustom r=起策略 w/s a/d q/e space=停；日志 50Hz",
        **(manifest_extra or {}),
    })
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    opts = {"run_dir": str(run_dir), "stop_mode": stop_mode, "log_obs": log_obs, "chunk_steps": chunk_steps}

    class RealController(UpCtrl):
        """上游 BoosterRobotController 的循环 + 50 Hz journal + 守卫停机。"""

        def __init__(self, cfg_, portal_, opts_):
            super().__init__(cfg_, portal_)
            self._opts = opts_

        def run(self) -> None:
            self.update_state()
            if self.vel_command is not None:
                self.update_vel_command()
            self.start()
            pol = self.policy
            jrn = Journal(self._opts["run_dir"], None, chunk_steps=int(self._opts["chunk_steps"]),
                          save_obs=bool(self._opts["log_obs"]))
            next_t = self.portal.timer.get_time()
            t0 = next_t
            wall0 = time.perf_counter()
            stop_reason = "exit_event"
            try:
                while self.is_running and not self.portal.exit_event.is_set():
                    if self.portal.timer.get_time() < next_t:
                        time.sleep(0.0002)
                        continue
                    next_t += self.cfg.policy_dt
                    self.update_state()
                    if self.vel_command is not None:
                        self.update_vel_command()
                    self.portal.metrics["policy_step"].mark()
                    targets = self.policy_step()
                    ls = pol.last_step
                    if ls is not None:
                        d = self.robot.data
                        rec = {
                            "t": np.float32(self.portal.timer.get_time() - t0),
                            "cmd": ls["cmd"],
                            "raw_action": ls["raw_action"],
                            "target": ls["target"],
                            "q": d.joint_pos.detach().cpu().numpy(),
                            "dq": d.joint_vel.detach().cpu().numpy(),
                            "tau": d.feedback_torque.detach().cpu().numpy(),
                            "tilt_deg": np.float32(ls["tilt_deg"]),
                            "clamped": np.float32(ls["clamped"]),
                            "warn": np.float32(ls["warn"]),
                            "gyro": d.root_ang_vel_b.detach().cpu().numpy(),
                        }
                        if self._opts["log_obs"] and ls.get("obs") is not None:
                            rec["obs"] = ls["obs"]
                        jrn.append(**rec)
                    if pol.stop_requested:
                        stop_reason = pol.stop_reason or "guard_stop"
                        self.is_running = False
                        self.portal.exit_event.set()
                        break
                    self.ctrl_step(targets)
            finally:
                jrn.close(stop_reason=stop_reason, wall_s=time.perf_counter() - wall0,
                          fell=bool(getattr(pol, "stop_requested", False)))
                self.portal.exit_event.set()

    class RealPortal(Portal):
        def __init__(self, cfg_, opts_):
            self._opts = opts_
            super().__init__(cfg_, use_sim_time=use_sim_time)

        def start_rl_gait_conditionally(self):
            print(self.remoteControlService.get_rl_gait_operation_hint())
            while not self.exit_event.is_set():
                if self.remoteControlService.start_rl_gait():
                    break
                time.sleep(0.1)
            if self.exit_event.is_set():
                return False
            self.inference_process = mp.Process(
                target=_infer_proc, args=(self.cfg, self, self._opts), daemon=True
            )
            self.inference_process.start()
            print(self.remoteControlService.get_operation_hint())
            return True

        def run(self):
            print("Initialization complete.")
            if not self.start_custom_mode_conditionally():
                print("Custom mode initialization cancelled.")
            elif not self.start_rl_gait_conditionally():
                print("RL gait initialization cancelled.")
            else:
                while self.is_running and not self.exit_event.is_set():
                    if self.inference_process is not None and not self.inference_process.is_alive():
                        self.logger.error("Inference process died unexpectedly")
                        self.is_running = False
                        self.exit_event.set()
                        break
                    time.sleep(0.1)
            print(f"[real] 退出，切模式 -> {stop_mode}")
            self.client.ChangeMode(mode_map[stop_mode])

    def _infer_proc(cfg_, portal_, opts_):
        RealController(cfg_, portal_, opts_).run()
        portal_.logger.info("Inference process stopped.")

    if hybrid:
        # 键盘单键 + 终端数字行命令共用 stdin（替代上游只能读单键的 RemoteControlService）；
        # Portal.__init__ 里的 RemoteControlService() 工厂会被替换成 RealHybridControl。
        from .real_control import RealHybridControl

        env = dep.envelope
        def _make_hybrid():
            return RealHybridControl(
                vx_max=max(abs(env["vx"][0]), abs(env["vx"][1])),
                vy_max=max(abs(env["vy"][0]), abs(env["vy"][1])),
                wz_max=max(abs(env["wz"][0]), abs(env["wz"][1])),
            )
        rc.RemoteControlService = _make_hybrid

    print(f"[real] deployment={dep.name}  stop_mode={stop_mode}  run_dir={run_dir}  hybrid={hybrid}")
    print("[real] ⚠️ 吊架/软垫/急停在位、一人在旁；进 kCustom 后按 r 才起策略，space 归零，Ctrl+C 退出")
    with RealPortal(cfg, opts) as portal:
        portal.run()
    return 0
