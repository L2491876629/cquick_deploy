"""sim2sim 壳：在 Windows 上用 MuJoCo 跑一个部署（实时窗口 / 无窗口实时 / 离屏全速）。

复用上游 `MujocoController` 的 model 加载、`update_state`、PD + mj_step 物理循环；
只覆写 `update_vel_command`（不用上游 select stdin）并自己写主循环（支持 headless/录像/日志）。
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .journal import Journal
from .runtime import Deployment, build_controller_cfg
from .source import CommandSource
from .util import quat_apply_inverse


def _make_controller(dep: Deployment):
    from .shim import import_upstream

    mc = import_upstream("booster_deploy.controllers.mujoco_controller")

    class _SimController(mc.MujocoController):
        def update_vel_command(self) -> None:  # 由指令源写 vel_command，这里什么都不做
            return

    cfg = build_controller_cfg(dep)
    return _SimController(cfg)


def _record(ctrl, policy, t_sim: float, save_obs: bool) -> dict:
    ls = policy.last_step
    d = ctrl.robot.data
    qpos = ctrl.mj_data.qpos
    qvel = ctrl.mj_data.qvel
    quat = qpos[3:7].astype(np.float32)
    rec = {
        "t": np.float32(t_sim),
        "cmd": ls["cmd"],
        "raw_action": ls["raw_action"],
        "target": ls["target"],
        "q": d.joint_pos.detach().cpu().numpy(),
        "dq": d.joint_vel.detach().cpu().numpy(),
        "tau": d.feedback_torque.detach().cpu().numpy(),
        "tilt_deg": np.float32(ls["tilt_deg"]),
        "clamped": np.float32(ls["clamped"]),
        "warn": np.float32(ls["warn"]),
        "root_pos": qpos[:3].astype(np.float32).copy(),
        "root_quat": quat.copy(),
        "lin_vel_b": quat_apply_inverse(quat, qvel[:3].astype(np.float32)),
        "ang_vel_b": qvel[3:6].astype(np.float32).copy(),
    }
    if save_obs and ls.get("obs") is not None:
        rec["obs"] = ls["obs"]
    return rec


def make_manifest(dep: Deployment, *, mode: str, label: str, extra: dict | None = None) -> dict:
    return {
        "deployment": dep.name,
        "deployment_dir": str(dep.dir),
        "contract": dep.contract.name,
        "obs_dim": dep.contract.obs_dim,
        "action_dim": dep.contract.action_dim,
        "period_s": dep.period_s,
        "model": str(dep.onnx.name),
        "robot": dep.robot_type,
        "mjcf": str(dep.mjcf),
        "assets_source": dep.assets_source,
        "joint_names": dep.joint_names,
        "joint_stiffness": dep.gains.stiffness.tolist(),
        "joint_damping": dep.gains.damping.tolist(),
        "effort_limit": dep.gains.effort_limit.tolist(),
        "default_joint_pos": dep.default22.tolist(),
        "command_envelope": dep.envelope,
        "guard": dep.guard_cfg,
        "mode": mode,
        "label": label,
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **(extra or {}),
    }


def run_sim(
    dep: Deployment,
    run_dir: Path,
    source: CommandSource,
    *,
    duration: float = 10.0,
    viewer: bool = False,
    pace: str = "fast",
    video: Path | None = None,
    render_every: int = 2,
    width: int = 480,
    height: int = 360,
    log_obs: bool = True,
    manifest_extra: dict | None = None,
) -> dict:
    """跑一次 sim2sim；返回 review 产出的 summary dict。"""
    import mujoco

    from . import review

    save_obs = bool(log_obs and dep.logging.get("save_obs", True))
    manifest = make_manifest(dep, mode="sim", label=str(run_dir.name), extra={
        "source": source.describe(),
        "duration_s": float(duration),
        "video": str(video) if video else None,
        "pace": f"{'viewer' if viewer else 'headless'}/{pace}",
        **(manifest_extra or {}),
    })
    journal = Journal(run_dir, manifest, chunk_steps=int(dep.logging.get("chunk_steps", 500)), save_obs=save_obs)

    ctrl = _make_controller(dep)
    policy = ctrl.policy
    dt = dep.period_s
    n_steps = max(1, int(round(duration / dt)))
    fps = 1.0 / (dt * max(1, render_every))

    renderer = None
    cam = None
    frames: list[np.ndarray] = []
    if video is not None:
        renderer = mujoco.Renderer(ctrl.mj_model, height, width)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(ctrl.mj_model, cam)
        cam.distance = 2.4
        cam.elevation = -18.0
        cam.azimuth = 90.0

    stop_reason = "duration"
    wall0 = time.perf_counter()
    next_t = wall0

    def loop(viewer_obj=None) -> str:
        nonlocal stop_reason, next_t
        ctrl.start()
        for k in range(n_steps):
            t_sim = k * dt
            cmd = source.at(t_sim)
            ctrl.vel_command.lin_vel_x = float(cmd[0])
            ctrl.vel_command.lin_vel_y = float(cmd[1])
            ctrl.vel_command.ang_vel_yaw = float(cmd[2])

            ctrl.update_state()
            targets = ctrl.policy_step()
            journal.append(**_record(ctrl, policy, t_sim, save_obs))

            if policy.stop_requested:
                return policy.stop_reason or "guard_stop"
            if source.quit_requested:
                return "quit"

            ctrl.ctrl_step(targets)

            if renderer is not None and k % render_every == 0:
                cam.lookat[:] = ctrl.mj_data.qpos[:3]
                renderer.update_scene(ctrl.mj_data, camera=cam)
                frames.append(renderer.render().copy())

            if viewer_obj is not None:
                viewer_obj.cam.lookat[:] = ctrl.mj_data.qpos[:3]
                viewer_obj.sync()
                if not viewer_obj.is_running():
                    return "viewer_closed"

            if viewer_obj is not None or pace == "realtime":
                next_t += dt
                wait = next_t - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
        return "duration"

    if viewer:
        # --keys：把 MuJoCo 窗口里的按键也接到 KeyboardSource；同时传 key_callback 会屏蔽查看器自带快捷键
        # （否则按 S 会关掉查看器 = 用户看到的“一按就闪退”）。
        key_cb = None
        if hasattr(source, "feed_key"):
            def key_cb(key: int) -> None:  # GLFW key code -> ASCII（w/a/s/d/q/e/space 等）
                if 32 <= key <= 126:
                    msg = source.feed_key(chr(key))
                    if msg:
                        print(msg)
        with mujoco.viewer.launch_passive(ctrl.mj_model, ctrl.mj_data, key_callback=key_cb) as vw:
            vw.cam.elevation = -18.0
            stop_reason = loop(vw)
    else:
        stop_reason = loop(None)

    wall = time.perf_counter() - wall0
    fell = bool(policy.stop_requested)
    journal.close(stop_reason=stop_reason, wall_s=wall, fell=fell,
                  sim_s=journal.steps * dt, speed_x_realtime=(journal.steps / wall) if wall > 0 else None)
    if renderer is not None:
        renderer.close()

    video_ok = False
    if video is not None and frames:
        video_ok = _write_video(Path(video), frames, fps)

    print(f"[sim] {journal.steps} 拍 / 仿真 {journal.steps * dt:.2f}s / 墙钟 {wall:.2f}s "
          f"（{journal.steps / max(wall, 1e-9):.0f} 拍/秒）  stop_reason={stop_reason}")
    summary = review.write_summary(run_dir)
    print(review.format_summary(summary))
    if video is not None:
        print(f"[sim] 视频{'已存' if video_ok else '未生成'}：{video}")
    print(f"[sim] run 目录：{run_dir}")
    return summary


def _write_video(path: Path, frames: list[np.ndarray], fps: float) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps, quality=8)
        return path.is_file()
    except Exception:
        pass
    try:  # 兜底：帧落 PNG 目录
        import imageio.v2 as imageio

        outdir = path.with_suffix("")
        outdir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames):
            imageio.imwrite(outdir / f"frame_{i:05d}.png", fr)
        print(f"[sim] mp4 合成失败，帧已落：{outdir}")
    except Exception as e:  # noqa: BLE001
        print(f"[sim] 视频写不出来：{e}")
    return False
