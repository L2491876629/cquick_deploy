"""真机键盘 + 终端行命令混合遥控源（`cqd real --keys --interactive`）。

替代上游 RemoteControlService（只在 cbreak 下读单键）。同一个 stdin 线程：
- 行缓冲区为空：单键照旧 x/r/w/s/a/d/q/e/space（与真机原键位一致）；
- 敲数字/`.`/`-` 开头进入行缓冲（此时 space 是分隔符不是归零），回车提交 `vx vy wz`
  （m/s, m/s, rad/s），`0` 回车归零，Backspace 删字符；
- 行命令和单键共用同一份归一化指令；归一化上限来自部署 command_envelope。

没有手柄支持（需要手柄时不要加 --interactive；保留上游 RemoteControlService）。
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import time
from typing import Callable

import numpy as np


class RealHybridControl:
    def __init__(
        self,
        *,
        vx_max: float,
        vy_max: float,
        wz_max: float,
        start_thread: bool = True,
        print_fn: Callable[..., None] = print,
    ) -> None:
        self._max = np.array([float(vx_max), float(vy_max), float(wz_max)], dtype=np.float32)
        self._max = np.maximum(self._max, 1e-6)
        self._norm = np.zeros(3, dtype=np.float32)
        self._lock = threading.Lock()
        self._running = True
        self._start_custom = False
        self._start_rl = False
        self._buf: list[str] = []
        self._print = print_fn
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._old_term = None
        self._help = (
            "键盘单键：x=进kCustom r=起策略 w/s=前进/后退 a/d=左移/右移 q/e=左转/右转 space=归零；"
            "速度指令：直接敲 vx vy wz 回车（如 1.2 0 0；单位 m/s,m/s,rad/s；0 回车=归零）；Ctrl+C 退出"
        )
        self._print("[real-hybrid] " + self._help, flush=True)
        if start_thread:
            atexit.register(self.close)
            self._thread = threading.Thread(target=self._stdin_loop, daemon=True, name="cqd-real-hybrid")
            self._thread.start()

    # ---------- 与上游 RemoteControlService 对齐的接口 ----------
    def get_custom_mode_operation_hint(self) -> str:
        return "Press keyboard 'x' to start custom mode（先确认吊架/急停；不要输入数字行）"

    def get_rl_gait_operation_hint(self) -> str:
        return "Press keyboard 'r' to start rl Gait"

    def get_operation_hint(self) -> str:
        return self._help

    def start_custom_mode(self) -> bool:
        return self._start_custom

    def start_rl_gait(self) -> bool:
        return self._start_rl

    def get_vx_cmd(self) -> float:
        with self._lock:
            return float(self._norm[0])

    def get_vy_cmd(self) -> float:
        with self._lock:
            return float(self._norm[1])

    def get_vyaw_cmd(self) -> float:
        with self._lock:
            return float(self._norm[2])

    def _abs_cmd(self) -> np.ndarray:
        return self._norm * self._max

    def _set_norm(self, norm) -> np.ndarray:
        with self._lock:
            self._norm = np.clip(np.asarray(norm, dtype=np.float32).reshape(3), -1.0, 1.0).astype(np.float32)
            return (self._norm * self._max).copy()

    # ---------- 单键/行命令解析（供线程与测试调用） ----------
    def feed_char(self, ch: str) -> str | None:
        """处理一个输入字符，返回要打印的提示（或 None）。"""
        if ch in ("\x03", "\x04"):  # Ctrl+C / Ctrl+D 不在这里处理
            return None

        # 行缓冲模式：数字/符号开头，直到回车
        if self._buf:
            if ch in ("\r", "\n"):
                line = "".join(self._buf).strip()
                self._buf = []
                msg = self.apply_line(line)
                return ("\n" + msg) if msg else "\n"
            if ch in ("\x7f", "\b"):
                if self._buf:
                    self._buf.pop()
                    return "\b \b"  # 终端回显退格
                return None
            if ch in "0123456789.-, ":
                self._buf.append(ch)
                return ch  # 手工回显（cbreak 已关 ECHO）
            # 缓冲中不允许字母直接变键盘指令，避免输入一半误触发
            return None

        # 空缓冲：单键实时
        low = ch.lower() if len(ch) == 1 else ch
        if low == "x":
            self._start_custom = True
            return "[keys] custom mode requested"
        if low == "r":
            self._start_rl = True
            return "[keys] rl gait requested"
        if low == "w":
            return self._key_norm(0, +0.1)
        if low == "s":
            return self._key_norm(0, -0.1)
        if low == "a":
            return self._key_norm(1, +0.1)
        if low == "d":
            return self._key_norm(1, -0.1)
        if low == "q":
            return self._key_norm(2, +0.1)
        if low == "e":
            return self._key_norm(2, -0.1)
        if low == " ":
            c = self._set_norm(np.zeros(3))
            return f"[keys] stop vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}"
        if low == "?":
            return "[help] " + self._help
        if ch in "0123456789.-,":
            self._buf.append(ch)
            return ch
        return None

    def _key_norm(self, axis: int, delta: float) -> str:
        with self._lock:
            n = self._norm.copy()
            n[axis] = float(np.clip(n[axis] + delta, -1.0, 1.0))
            self._norm = n
            c = self._norm * self._max
        return f"[keys] vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}"

    def apply_line(self, line: str) -> str | None:
        s = line.strip()
        if not s:
            return None
        parts = s.replace(",", " ").replace(";", " ").split()
        if len(parts) == 1 and parts[0] == "0":
            parts = ["0", "0", "0"]
        if len(parts) != 3:
            return "[line] 需 3 个数 `vx vy wz`（如 1.2 0 0）；0 回车归零；空格单键仍是 stop"
        try:
            vals = np.array([float(x) for x in parts], dtype=np.float32)
        except ValueError:
            return "[line] 要 3 个数字，如 1.2 0 0"
        c = self._set_norm(vals / self._max)
        return f"[line] cmd -> vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}"

    # ---------- stdin 线程 ----------
    def _stdin_loop(self) -> None:
        try:
            if not sys.stdin.isatty():
                return
            fd = sys.stdin.fileno()
            self._fd = fd
            import termios
            import tty

            self._old_term = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            attrs = termios.tcgetattr(fd)
            attrs[3] &= ~(termios.ECHO | termios.ICANON)  # 手工回显，避免缓冲区不可见/双回显
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            while self._running:
                r, _, _ = select_select(fd, 0.1)
                if not r:
                    continue
                b = os.read(fd, 1)
                if not b:
                    break
                ch = b.decode("utf-8", "ignore")
                msg = self.feed_char(ch)
                if msg:
                    self._print(msg, end="" if (self._buf or msg in ("\b \b",)) else "\n", flush=True)
        except Exception:
            pass
        finally:
            self._restore_term()

    def _restore_term(self) -> None:
        if self._fd is not None and self._old_term is not None:
            try:
                import termios
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
            self._old_term = None

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            try:
                self._thread.join(timeout=1.0)
            except Exception:
                pass
        self._restore_term()


def select_select(fd: int, timeout: float):
    import select
    return select.select([fd], [], [], timeout)
