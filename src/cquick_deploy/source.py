"""指令源：往 (vx, vy, wz) 送数。

四种：
  - FixedSource(cmd)        固定指令
  - TimelineSource(rows)    时间线 [(t_s, vx, vy, wz), …]（CSV/JSON 可加载）
  - InteractiveSource       交互 stdin：敲 "1.2 0 0" 回车生效；"stop"/"s" 归零；"q" 退出；"?" 帮助
  - 真机的手柄/键盘由上游 RemoteControlService 提供（见 real.py），不走这里
"""

from __future__ import annotations

import os
import sys
import threading
import time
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


class JoystickSource(CommandSource):
    """手柄（pygame，跨平台）：左摇杆竖轴 → vx、横轴 → vy；右摇杆横轴 → wz；A 键 → 归零。

    需要 `uv sync --extra joystick`（pygame）。没有手柄时初始化直接报错，改用 --interactive。
    轴序默认与上游 evdev 约定一致（x_axis=左竖、y_axis=左横、yaw_axis=右横），取负号同上游 _scale。
    """

    def __init__(self, *, vx_max: float, vy_max: float, wz_max: float, deadzone: float = 0.1, device_index: int = 0) -> None:
        import os

        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("--joystick 需要 pygame：`uv sync --extra joystick`（或 uv add pygame）") from e
        self._pygame = pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("--joystick：没发现手柄（枚举 0 个）。插上手柄重试，或改用 --interactive（终端敲命令）")
        self.joy = pygame.joystick.Joystick(device_index)
        self.joy.init()
        self.vx_max, self.vy_max, self.wz_max = float(vx_max), float(vy_max), float(wz_max)
        self.deadzone = float(deadzone)
        self._cmd = np.zeros(3, dtype=np.float32)
        self._zero_pressed = False
        self._quit = False
        print(f"[joystick] {self.joy.get_name()}（左摇杆=前后/左右，右摇杆横=转向，A=归零，Ctrl+C 退出）")

    @staticmethod
    def map_axes(axes: list[float], *, vx_max: float, vy_max: float, wz_max: float, deadzone: float = 0.1) -> np.ndarray:
        """把摇杆轴值（[-1,1]）映射成 (vx, vy, wz)；带死区、取负号（pygame 上=负）。"""
        def dz(x: float) -> float:
            return 0.0 if abs(x) < deadzone else float(x)

        vx = -dz(axes[1]) * vx_max if len(axes) > 1 else 0.0
        vy = -dz(axes[0]) * vy_max if len(axes) > 0 else 0.0
        yaw_raw = axes[3] if len(axes) > 3 else (axes[2] if len(axes) > 2 else 0.0)
        wz = -dz(yaw_raw) * wz_max
        return np.array([vx, vy, wz], dtype=np.float32)

    @property
    def quit_requested(self) -> bool:
        return self._quit

    def at(self, t_s: float) -> np.ndarray:
        pg = self._pygame
        for e in pg.event.get():
            if e.type == pg.QUIT:
                self._quit = True
            elif e.type == pg.JOYBUTTONDOWN and e.button == 0:  # A
                self._cmd = np.zeros(3, dtype=np.float32)
                print("[joystick] A -> stop")
        axes = [float(self.joy.get_axis(i)) for i in range(self.joy.get_numaxes())]
        self._cmd = self.map_axes(axes, vx_max=self.vx_max, vy_max=self.vy_max, wz_max=self.wz_max, deadzone=self.deadzone)
        return self._cmd.copy()

    def describe(self) -> str:
        return f"joystick({self.joy.get_name()})"

    def close(self) -> None:
        try:
            self._pygame.joystick.quit()
        except Exception:  # noqa: BLE001
            pass


class KeyboardSource(CommandSource):
    """单键键盘（和真机 RemoteControlService 的键盘键位一模一样，按一下不用回车）。

    w/s：vx ±0.1×包络上限（2.75 → 每按 +0.275 m/s）
    a/d：vy ±0.1×包络上限（0.5 → 每按 +0.05 m/s）
    q/e：wz ±0.1×包络上限（1.0 → 每按 +0.1 rad/s）
    space：三个数全归零；Ctrl+C 退出
    需要 stdin 是终端（TTY）；管道/后台/nohup 里不能用（那用 --interactive 行输入或 --joystick）。
    """

    def __init__(self, *, vx_max: float, vy_max: float, wz_max: float, initial=(0.0, 0.0, 0.0)) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError(
                "--keys 需要真实终端（TTY）：请在终端窗口里前台跑（别用管道/后台/nohup）；"
                "或改用 --interactive（敲三个数回车）或 --joystick。"
            )
        self._max = np.array([float(vx_max), float(vy_max), float(wz_max)], dtype=np.float32)
        self._norm = np.clip(np.asarray(initial, dtype=np.float32) / np.maximum(self._max, 1e-6), -1.0, 1.0).astype(np.float32)
        self._cmd = (self._norm * self._max).astype(np.float32)
        self._lock = threading.Lock()
        self._stop = False
        self._quit = False
        self._is_windows = os.name == "nt"
        self._old_term = None
        self._fd = None
        if not self._is_windows:
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old_term = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        print("[keys] w/s 前进/后退  a/d 左移/右移  q/e 左转/右转  space 归零  Ctrl+C 退出")
        threading.Thread(target=self._loop, daemon=True, name="cqd-keys").start()

    @staticmethod
    def apply_norm(norm, key: str):
        """纯函数：当前归一化指令 + 按键 → 新归一化指令（不认识的键返回 None）。"""
        n = np.asarray(norm, dtype=np.float32).reshape(3).copy()
        k = key.lower()
        if k == "w":
            n[0] = min(1.0, n[0] + 0.1)
        elif k == "s":
            n[0] = max(-1.0, n[0] - 0.1)
        elif k == "a":
            n[1] = min(1.0, n[1] + 0.1)
        elif k == "d":
            n[1] = max(-1.0, n[1] - 0.1)
        elif k == "q":
            n[2] = min(1.0, n[2] + 0.1)
        elif k == "e":
            n[2] = max(-1.0, n[2] - 0.1)
        elif k in (" ", "space"):
            n[:] = 0.0
        else:
            return None
        return n

    def _apply(self, key: str) -> str | None:
        if key in ("\x03",):
            self._quit = True
            return None
        with self._lock:
            n = self.apply_norm(self._norm, key)
            if n is None:
                return None
            self._norm = n
            self._cmd = (self._norm * self._max).astype(np.float32)
            return f"[keys] vx={self._cmd[0]:+.2f} vy={self._cmd[1]:+.2f} wz={self._cmd[2]:+.2f}"

    def feed_key(self, key: str) -> str | None:
        """供 MuJoCo 查看器按键回调调用（窗口聚焦时也能驱动策略）；返回与终端按键相同的提示。"""
        return self._apply(key)

    def _loop(self) -> None:
        if self._is_windows:
            import msvcrt

            while not self._stop and not self._quit:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):  # 方向键等两字节键，丢掉第二字节
                        try:
                            msvcrt.getwch()
                        except Exception:  # noqa: BLE001
                            pass
                        continue
                    msg = self._apply(ch)
                    if msg:
                        print(msg)
                time.sleep(0.01)
        else:
            import select as _sel

            while not self._stop and not self._quit:
                r, _, _ = _sel.select([sys.stdin], [], [], 0.05)
                if r:
                    ch = sys.stdin.read(1)
                    if ch == "":
                        break
                    msg = self._apply(ch)
                    if msg:
                        print(msg)

    @property
    def quit_requested(self) -> bool:
        return self._quit

    def at(self, t_s: float) -> np.ndarray:
        with self._lock:
            return self._cmd.copy()

    def describe(self) -> str:
        return "keys(w/s a/d q/e space)"

    def close(self) -> None:
        self._stop = True
        if (not self._is_windows) and self._old_term is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:  # noqa: BLE001
                pass


class HybridSource(CommandSource):
    """键盘 + 终端行命令混合源（推荐 `--viewer --keys --interactive`）。

    - 键盘：`feed_key()` 由 MuJoCo 查看器 key_callback 调用（w/s a/d q/e space；窗口聚焦时也可用），
      或非查看器模式下由控制台 msvcrt/termios 线程调用；
    - 终端：另一个线程阻塞读 stdin，支持 `vx vy wz` 回车覆盖当前指令、`stop/0` 归零、`?` 帮助、`q/quit` 退出；
    - 两路共用同一份归一化指令状态，互不覆盖监听线程：行命令设绝对指令，键盘在绝对指令上按 10% 步进加减；
      行命令 `q` 退出，查看器里 `q` 仍是左转（不冲突）。
    """

    HELP = ("速度指令格式：`vx vy wz` 回车（单位 m/s, m/s, rad/s；如 `1.2 0 0` 前进1.2、`0 0.3 0` 左移0.3、"
            "`0 0 0.5` 左转0.5、`1.0 0 -0.4` 前进1.0+右转0.4）；`stop`/`0` 归零；`q` 退出；`?` 帮助；"
            "有效范围 vx -0.5~2.75、vy -0.5~0.5、wz -1~1（超出策略侧钳住）；键盘 w/s a/d q/e space 始终可用")

    def __init__(self, *, vx_max: float, vy_max: float, wz_max: float, initial=(0.0, 0.0, 0.0),
                 console_keys: bool = False, start_line_thread: bool = True) -> None:
        self._max = np.array([float(vx_max), float(vy_max), float(wz_max)], dtype=np.float32)
        cmd0 = np.asarray(initial, dtype=np.float32).reshape(3)
        self._norm = np.clip(cmd0 / np.maximum(self._max, 1e-6), -1.0, 1.0).astype(np.float32)
        self._cmd = (self._norm * self._max).astype(np.float32)
        self._lock = threading.Lock()
        self._stop = False
        self._quit = False
        self._is_windows = os.name == "nt"
        self._old_term = None
        self._fd = None
        print(f"[hybrid] {self.HELP}", flush=True)
        print("[keys] w/s 前进/后退  a/d 左移/右移  q/e 左转/右转  space 归零（点击 MuJoCo 窗口后按键）", flush=True)
        if console_keys and not self._is_windows:
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old_term = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        if console_keys:
            threading.Thread(target=self._console_keys_loop, daemon=True, name="cqd-keys").start()
        if start_line_thread:
            threading.Thread(target=self._line_loop, daemon=True, name="cqd-line").start()

    def _set_norm(self, norm) -> np.ndarray:
        with self._lock:
            self._norm = np.clip(np.asarray(norm, dtype=np.float32).reshape(3), -1.0, 1.0).astype(np.float32)
            self._cmd = (self._norm * self._max).astype(np.float32)
            return self._cmd.copy()

    def feed_key(self, key: str) -> str | None:
        with self._lock:
            n = KeyboardSource.apply_norm(self._norm, key)
            if n is None:
                return None
            self._norm = n.astype(np.float32)
            self._cmd = (self._norm * self._max).astype(np.float32)
            return f"[keys] vx={self._cmd[0]:+.2f} vy={self._cmd[1]:+.2f} wz={self._cmd[2]:+.2f}"

    def apply_line(self, line: str) -> str | None:
        s = line.strip()
        if not s:
            return None
        low = s.lower()
        if low in ("q", "quit", "exit"):
            self._quit = True
            return "[line] quit"
        if low in ("?", "h", "help"):
            return f"[line] {self.HELP}"
        if low in ("s", "stop", "zero", "0"):
            c = self._set_norm(np.zeros(3, dtype=np.float32))
            return f"[line] cmd -> vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}"
        parts = s.replace(",", " ").replace(";", " ").split()
        if len(parts) == 3:
            try:
                vals = np.array([float(x) for x in parts], dtype=np.float32)
            except ValueError:
                return "[line] 要 3 个数，例如 1.2 0 0；stop 归零；q 退出"
            c = self._set_norm(vals / np.maximum(self._max, 1e-6))
            return f"[line] cmd -> vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}"
        return "[line] 无法识别；输入 `vx vy wz`、`stop`、`q` 或 `?`"

    def _line_loop(self) -> None:
        while not self._stop:
            try:
                line = sys.stdin.readline()
            except Exception:  # 关闭/非可读 stdin
                break
            if line == "":
                break
            msg = self.apply_line(line)
            if msg:
                print(msg, flush=True)
            if self._quit:
                break

    def _console_keys_loop(self) -> None:
        if self._is_windows:
            import msvcrt
            while not self._stop and not self._quit:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        try:
                            msvcrt.getwch()
                        except Exception:  # noqa: BLE001
                            pass
                        continue
                    msg = self.feed_key(ch)
                    if msg:
                        print(msg, flush=True)
                time.sleep(0.01)
        else:
            import select as _sel
            while not self._stop and not self._quit:
                r, _, _ = _sel.select([sys.stdin], [], [], 0.05)
                if r:
                    ch = sys.stdin.read(1)
                    if ch == "":
                        break
                    msg = self.feed_key(ch)
                    if msg:
                        print(msg, flush=True)

    @property
    def quit_requested(self) -> bool:
        return self._quit

    def at(self, t_s: float) -> np.ndarray:
        with self._lock:
            return self._cmd.copy()

    def describe(self) -> str:
        return "hybrid(keys+line)"

    def close(self) -> None:
        self._stop = True
        if (not self._is_windows) and self._old_term is not None:
            try:
                import termios
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:  # noqa: BLE001
                pass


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
