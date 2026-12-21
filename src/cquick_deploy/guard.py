"""守卫：指令包络钳制 + 倾角判摔。不改策略输出，只决定「停」。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STOP_MODES = ("walking", "prepare", "damping")


@dataclass(frozen=True)
class Guard:
    vx: tuple[float, float]
    vy: tuple[float, float]
    wz: tuple[float, float]
    tilt_warn_deg: float
    tilt_stop_deg: float
    stop_mode: str = "walking"

    @classmethod
    def from_cfg(cls, envelope: dict, guard: dict) -> "Guard":
        g = cls(
            vx=(float(envelope["vx"][0]), float(envelope["vx"][1])),
            vy=(float(envelope["vy"][0]), float(envelope["vy"][1])),
            wz=(float(envelope["wz"][0]), float(envelope["wz"][1])),
            tilt_warn_deg=float(guard["tilt_warn_deg"]),
            tilt_stop_deg=float(guard["tilt_stop_deg"]),
            stop_mode=str(guard.get("stop_mode", "walking")),
        )
        if not (0 < g.tilt_warn_deg < g.tilt_stop_deg < 90):
            raise ValueError(f"guard 倾角阈值不合理：warn={g.tilt_warn_deg} stop={g.tilt_stop_deg}")
        if g.stop_mode not in STOP_MODES:
            raise ValueError(f"stop_mode={g.stop_mode!r} 不在 {STOP_MODES}")
        return g

    def clamp_command(self, cmd) -> tuple[np.ndarray, bool]:
        """把 (vx, vy, wz) 钳进包络；返回 (钳制后, 是否发生了钳制)。"""
        c = np.asarray(cmd, dtype=np.float32).reshape(3).copy()
        raw = c.copy()
        c[0] = np.clip(c[0], *self.vx)
        c[1] = np.clip(c[1], *self.vy)
        c[2] = np.clip(c[2], *self.wz)
        changed = bool(np.any(np.abs(c - raw) > 1e-6))
        return c, changed

    def level(self, tilt_deg: float) -> str:
        if tilt_deg >= self.tilt_stop_deg:
            return "stop"
        if tilt_deg >= self.tilt_warn_deg:
            return "warn"
        return "ok"
