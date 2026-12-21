"""指令源：往 (vx, vy, wz) 送数。

四种：
  - FixedSource(cmd)        固定指令
  - TimelineSource(rows)    时间线 [(t_s, vx, vy, wz), …]（CSV/JSON 可加载）
  - InteractiveSource       交互 stdin：敲 "1.2 0 0" 回车生效；"stop"/"s" 归零；"q" 退出；"?" 帮助
  - 真机的手柄/键盘由上游 RemoteControlService 提供（见 real.py），不走这里
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np


class CommandSource:
    def at(self, t_s: float) -> np.ndarray:  # pragma: no cover - 接口
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover
        return self.__class__.__name__

    @property
    def quit_requested(self) -> bool:
        return False

    def close(self) -> None:
        return None


class FixedSource(CommandSource):
    def __init__(self, cmd) -> None:
        self._cmd = np.asarray(cmd, dtype=np.float32).reshape(3).copy()

    def at(self, t_s: float) -> np.ndarray:
        return self._cmd.copy()

    def describe(self) -> str:
        return f"fixed({self._cmd[0]:.3f}, {self._cmd[1]:.3f}, {self._cmd[2]:.3f})"


class TimelineSource(CommandSource):
    def __init__(self, rows: list[tuple[float, float, float, float]]) -> None:
        if not rows:
            raise ValueError("时间线是空的")
        rows = sorted(rows, key=lambda r: r[0])
        self._t = np.array([r[0] for r in rows], dtype=np.float64)
        self._c = np.array([[r[1], r[2], r[3]] for r in rows], dtype=np.float32)

    @classmethod
    def from_csv(cls, path: str | Path) -> "TimelineSource":
        rows = []
        for ln in Path(path).read_text(encoding="utf-8").splitlines():
            s = ln.strip().replace(",", " ").replace(";", " ")
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0].lower() in ("t", "time"):
                continue
            if len(parts) != 4:
                raise ValueError(f"时间线行要 4 个数（t vx vy wz）：{ln!r}")
            rows.append(tuple(float(x) for x in parts))  # type: ignore[arg-type]
        return cls(rows)

    def at(self, t_s: float) -> np.ndarray:
        i = int(np.searchsorted(self._t, t_s, side="right")) - 1
        if i < 0:
            return np.zeros(3, dtype=np.float32)
        return self._c[i].copy()

    def describe(self) -> str:
        return "timeline(" + ", ".join(f"t={t:.2f}->{tuple(round(float(x), 3) for x in c)}" for t, c in zip(self._t, self._c)) + ")"


class InteractiveSource(CommandSource):
    """终端逐行输入（跨平台）。初始指令可给；线程阻塞在 stdin，主循环 50 Hz 不受阻。"""

    HELP = "输入 `vx vy wz`（如 1.2 0 0）回车生效；`stop` 归零；`q` 退出；`?` 帮助"

    def __init__(self, initial=(0.0, 0.0, 0.0)) -> None:
        self._cmd = np.asarray(initial, dtype=np.float32).reshape(3).copy()
        self._lock = threading.Lock()
        self._stop = False
        self._quit = False
        self._t = threading.Thread(target=self._loop, daemon=True, name="cqd-interactive")
        print(f"[interactive] {self.HELP}")
        self._t.start()

    @property
    def quit_requested(self) -> bool:
        return self._quit

    def at(self, t_s: float) -> np.ndarray:
        with self._lock:
            return self._cmd.copy()

    def _set(self, v) -> None:
        with self._lock:
            old = self._cmd.copy()
            self._cmd = np.asarray(v, dtype=np.float32).reshape(3)
        print(f"[interactive] cmd {old.tolist()} -> {self._cmd.tolist()}")

    def _loop(self) -> None:
        while not self._stop:
            try:
                line = sys.stdin.readline()
            except Exception:  # stdin 被关闭/不可读（pytest、nohup 等）
                break
            if line == "":  # EOF
                break
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if low in ("q", "quit", "exit"):
                self._quit = True
                print("[interactive] 退出请求")
                break
            if low in ("?", "h", "help"):
                print(f"[interactive] {self.HELP}")
                continue
            if low in ("s", "stop", "zero", "0"):
                self._set((0.0, 0.0, 0.0))
                continue
            parts = s.replace(",", " ").replace(";", " ").split()
            if len(parts) == 3:
                try:
                    self._set([float(x) for x in parts])
                except ValueError:
                    print(f"[interactive] 三个数解析不了：{s!r}；{self.HELP}")
            else:
                print(f"[interactive] 不认识：{s!r}；{self.HELP}")

    def describe(self) -> str:
        return "interactive(stdin)"

    def close(self) -> None:
        self._stop = True
