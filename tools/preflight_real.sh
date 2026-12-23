#!/usr/bin/env bash
# K1 真机 D0 只读预检（不切模式、不发 low_cmd、不改任何配置）。
# 用法（机器人板载）：cd ~/cquick_deploy && bash tools/preflight_real.sh
set +e
echo "== K1 preflight (D0, read-only) =="
uname -a
python3 --version 2>&1 || true
echo
echo "-- ROS2 / SDK env --"
for f in /opt/ros/humble/setup.bash /opt/booster/BoosterRos2Interface/install/setup.bash; do
  if [ -f "$f" ]; then . "$f"; echo "sourced $f"; else echo "MISSING $f"; fi
done
echo "ros2: $(command -v ros2 || echo missing)"
echo
echo "-- Python modules --"
python3 - <<'PY'
mods = ["rclpy","evdev","numpy","yaml","onnxruntime","torch","booster_robotics_sdk_python","booster_interface"]
missing=[]
for m in mods:
  try:
    __import__(m); print(f"  PASS {m}")
  except Exception as e:
    print(f"  FAIL {m}: {e}"); missing.append(m)
print("missing:", missing if missing else "none")
PY
echo
echo "-- topics (must contain /low_state and /joint_ctrl) --"
if command -v ros2 >/dev/null 2>&1; then
  ros2 topic list 2>&1 | grep -E '^/low_state$|^/joint_ctrl$' || echo "  (missing low_state/joint_ctrl; check DDS/ROS2 source)"
  timeout 5 ros2 topic hz /low_state 2>&1 | head -4 || true
else
  echo "  ros2 not found; source /opt/ros/humble/setup.bash first"
fi
echo
echo "-- B-Human service / processes (informational; do not stop here) --"
systemctl --user is-active bhuman.service 2>&1 || true
pgrep -af 'Config/bhuman' 2>&1 || echo "  no Config/bhuman process"
echo
echo "-- cquick_deploy files --"
for f in run_cqd.py deployments/amp-b20-11200-20261223/model.onnx deployments/amp-b20-11200-20261223/deploy.yaml tools/wheels; do
  [ -e "$f" ] && echo "  PASS $f" || echo "  MISSING $f"
done
echo "== preflight done =="
