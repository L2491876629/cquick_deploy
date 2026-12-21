#!/usr/bin/env bash
# 把 cquick_deploy（不含 .venv / .git / runs）推到机器人板载电脑。
#
# 用法:
#   bash tools/push_robot.sh <user@host> [port]      # 例: bash tools/push_robot.sh booster@192.168.10.102
#
# 本脚本只负责传包；机器人上还需要（一次性，缺什么装什么，见 docs/cli.md 真机一节）：
#   - onnxruntime（aarch64 cp310 wheel，放 tools/wheels/，随包上传后在机器人上 pip install --user）
#   - pyyaml（若缺：pip install --user pyyaml）
#   - source /opt/ros/humble/setup.bash && source /opt/booster/BoosterRos2Interface/install/setup.bash
# 之后在机器人上直接跑：cd ~/cquick_deploy && python3 run_cqd.py check <部署名> && python3 run_cqd.py real <部署名>
#
# ⚠️ 本脚本截至 2026-12-21 尚未在真实机器人网络里实测（没有目标机可连）。
set -euo pipefail

TARGET="${1:?用法: push_robot.sh <user@host> [port]}"
PORT="${2:-22}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DEST:-~/cquick_deploy}"

echo "[push] $ROOT -> $TARGET:$PORT $DEST"
tar -C "$ROOT" \
    --exclude=.venv --exclude=.git --exclude=.pytest_cache --exclude='__pycache__' \
    --exclude='deployments/*/runs' --exclude='*.pyc' \
    -czf - . | ssh -p "$PORT" "$TARGET" "mkdir -p $DEST && tar xzf - -C $DEST && echo '[push] done -> ' $DEST"

if ls "$ROOT"/tools/wheels/*.whl >/dev/null 2>&1; then
  echo "[push] 上传离线 wheel"
  ssh -p "$PORT" "$TARGET" "mkdir -p $DEST/tools/wheels"
  tar -C "$ROOT/tools/wheels" -czf - . | ssh -p "$PORT" "$TARGET" "tar xzf - -C $DEST/tools/wheels"
  echo "[push] 机器人上装：python3 -m pip install --user $DEST/tools/wheels/onnxruntime-*.whl"
fi
echo "[push] 下一步（机器人上）：cd $DEST && python3 run_cqd.py list"
