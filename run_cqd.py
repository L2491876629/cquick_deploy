#!/usr/bin/env python3
"""不安装（不 pip/uv）直接跑 cqd：python3 run_cqd.py <子命令> …

真机（机器人板载，无外网、无 uv）推荐用它：只需 numpy / pyyaml / onnxruntime / evdev / rclpy / booster SDK 已装。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cquick_deploy.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
