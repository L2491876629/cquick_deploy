"""cqd register：把一个权重 + 契约装箱成 deployments/<name>/（冻结的部署文件夹）。

做四件事：
  1. 复制权重 → model.onnx，契约 → contract.json（原始 metadata 快照 + 归一化 v1 契约）；
  2. 写 sha256.txt、provenance.json（含训练 run 的 params 快照，若给了 --from-run）；
  3. 写 deploy.yaml（PD/限幅/包络/守卫/日志）；--preset 给现成值，否则标 TODO（check 会拒绝）；
  4. 写 README.md 放置放行状态表。
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from pathlib import Path

import yaml

from .contract import normalize_contract
from .deploy_cfg import sha256_file

# 预设：来自 cquick_mjlab/booster_mjlab 的 K1 训练常量（k1_constants.py）
PRESETS: dict[str, dict] = {
    "cquick_mjlab_k1": {
        "robot": {
            "type": "k1",
            "mjcf": "K1_22dof.xml",
            "prepare_pose": "contract_default",
            "gains": {
                "head": {"match": ["head_yaw", "head_pitch"], "stiffness": 4.0, "damping": 0.25, "effort": 6.0},
                "arm": {"match": ["*shoulder*", "*elbow*"], "stiffness": 10.0, "damping": 1.0, "effort": 14.0},
                "hip_pitch": {"match": ["*hip_pitch"], "stiffness": 80.0, "damping": 4.0, "effort": 68.0},
                "hip_roll": {"match": ["*hip_roll"], "stiffness": 80.0, "damping": 4.0, "effort": 76.0},
                "hip_yaw": {"match": ["*hip_yaw"], "stiffness": 80.0, "damping": 4.0, "effort": 38.3},
                "knee": {"match": ["*knee_pitch"], "stiffness": 80.0, "damping": 4.0, "effort": 112.0},
                "ankle": {"match": ["*ankle_pitch", "*ankle_roll"], "stiffness": 50.0, "damping": 2.0, "effort": 38.3},
            },
        },
        "command_envelope": {"vx": [-0.5, 2.75], "vy": [-0.5, 0.5], "wz": [-1.0, 1.0]},
        "guard": {"tilt_warn_deg": 35, "tilt_stop_deg": 60, "stop_mode": "walking"},
        "logging": {"rate_hz": 50, "chunk_steps": 500, "save_obs": True},
        "notes": {
            "gains_source": "cquick_mjlab booster_mjlab k1_constants.py（训练 PD + 硬件峰值力矩限幅）",
            "envelope_source": "k1_amp_walk_v3 训练命令分布（前进 ≤2.75，倒/侧 0.5，转向 1.0）",
        },
    }
}

_RUN_PARAMS = ("metadata.json", "summary.json", "parent.json", "train_config.json", "env.yaml", "agent.yaml")


def _template_cfg(name: str, contract_name: str, period_s: float, preset: dict | None) -> dict:
    if preset:
        return {
            "deployment": name,
            "contract": {"name": contract_name, "file": "contract.json"},
            "model": {"file": "model.onnx", "backend": "onnxruntime-cpu"},
            "period_s": period_s,
            **preset,
        }
    return {
        "deployment": name,
        "contract": {"name": contract_name, "file": "contract.json"},
        "model": {"file": "model.onnx", "backend": "onnxruntime-cpu"},
        "period_s": period_s,
        "robot": {
            "type": "k1",
            "mjcf": "K1_22dof.xml",
            "prepare_pose": "contract_default",
            "gains": "TODO  # 按 docs/contracts.md 填 7 组 PD/力矩限幅或 --preset cquick_mjlab_k1",
        },
        "command_envelope": {"vx": "TODO", "vy": "TODO", "wz": "TODO"},
        "guard": {"tilt_warn_deg": 35, "tilt_stop_deg": 60, "stop_mode": "walking"},
        "logging": {"rate_hz": 50, "chunk_steps": 500, "save_obs": True},
    }


def register(
    name: str,
    onnx_path: Path,
    contract_path: Path,
    deployments_root: Path,
    from_run: Path | None = None,
    preset: str | None = "cquick_mjlab_k1",
) -> Path:
    onnx_path = Path(onnx_path).resolve()
    contract_path = Path(contract_path).resolve()
    dep = (Path(deployments_root) / name).resolve()
    if dep.exists() and any(dep.iterdir()):
        raise FileExistsError(f"部署已存在且非空：{dep}（换一个名字，或先手工删掉）")
    dep.mkdir(parents=True, exist_ok=True)

    # 1) 权重 + 契约
    shutil.copy2(onnx_path, dep / "model.onnx")
    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    contract = normalize_contract(raw)
    if raw.get("contract") is not None:  # 训练 metadata：留原始快照
        payload = {"raw_metadata": raw, "normalized": contract.to_dict()}
    else:
        payload = {"normalized": contract.to_dict()}
    (dep / "contract.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) sha256 + provenance
    sha_onnx = sha256_file(dep / "model.onnx")
    sha_contract = sha256_file(dep / "contract.json")
    (dep / "sha256.txt").write_text(f"{sha_onnx}  model.onnx\n{sha_contract}  contract.json\n", encoding="utf-8")

    prov = {
        "deployment": name,
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "contract": {"name": contract.name, "adapter": "normalize_metadata" if raw.get("contract") else "v1"},
        "source": {
            "onnx": {"path": str(onnx_path), "sha256": sha_onnx, "bytes": (dep / "model.onnx").stat().st_size},
            "contract": {"path": str(contract_path), "sha256": sha256_file(contract_path)},
        },
        "preset": preset,
    }
    if from_run is not None:
        from_run = Path(from_run).resolve()
        params_dir = from_run / "params"
        copied = []
        if params_dir.is_dir():
            (dep / "provenance").mkdir(exist_ok=True)
            for fn in _RUN_PARAMS:
                src = params_dir / fn
                if src.is_file():
                    shutil.copy2(src, dep / "provenance" / fn)
                    copied.append(fn)
        prov["from_run"] = {"path": str(from_run), "params_copied": copied}
    (dep / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) deploy.yaml
    if preset is not None and preset not in PRESETS:
        raise KeyError(f"未知 preset {preset!r}；可用：{sorted(PRESETS)}")
    cfg = _template_cfg(name, contract.name, contract.period_s, PRESETS.get(preset) if preset else None)
    (dep / "deploy.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # 4) README（放行状态）+ 操作手册.md 模板（任务专属，需按本任务补全）
    (dep / "README.md").write_text(
        f"# {name}\n\n"
        f"- 契约：`{contract.name}`（obs {contract.obs_dim} → act {contract.action_dim}，period {contract.period_s}s）\n"
        f"- 权重：`model.onnx`（sha256 `{sha_onnx}`）\n"
        f"- 注册时间：{prov['created_at']}\n"
        f"- **本部署操作手册**：`操作手册.md`（先补全再上机）\n\n"
        f"## 放行状态\n\n"
        f"| 闸 | 状态 | 备注 |\n|---|---|---|\n"
        f"| A 静态契约（`cqd check`） | ⬜ 未跑 | |\n"
        f"| B 对拍（ONNX↔训练 actor / obs↔训练 obs） | ⬜ 未跑 | |\n"
        f"| C sim2sim | ⬜ 未跑 | |\n"
        f"| D 真机 | ⬜ 未跑 | |\n",
        encoding="utf-8",
    )
    hz = 1.0 / contract.period_s
    (dep / "操作手册.md").write_text(
        f"# {contract.name} 部署操作手册\n\n"
        f"> 部署名：**{name}** ｜ 契约：`{contract.name}` ｜ obs {contract.obs_dim} → 动作 {contract.action_dim}，"
        f"{contract.period_s}s（{hz:.0f} Hz）\n"
        f"> **这是任务专属手册**（不同任务的指令空间不同，不要照抄别的部署）。带 `TODO` 的地方本任务自己填。\n"
        f"> 通用工具 / 全部选项：`cquick_deploy/docs/cli.md`。\n\n"
        f"## 0. 一次性准备\n\n"
        f"```bash\ncd \"D:/K1机器人项目/K1部署框架/cquick_deploy\"\n"
        f"git submodule update --init --recursive\nuv sync --extra dev\n"
        f"uv run cqd check {name}        # 期望 ALL PASS\n```\n\n"
        f"## 1. 这个部署是什么（TODO 填全）\n\n"
        f"| 项 | 值 |\n|---|---|\n"
        f"| 权重 | `model.onnx`（sha256 `{sha_onnx}`） |\n"
        f"| 观测 | {contract.obs_dim} 维：TODO（照 `contract.json` 的 observation 用白话写） |\n"
        f"| 动作 | {contract.action_dim} 个关节：{', '.join(contract.action.names[:6])}{'…' if contract.action.dim > 6 else ''} |\n"
        f"| 指令空间 | TODO：本任务有没有速度指令（vx/vy/wz）或其他输入？没有就写「无，策略无指令输入」 |\n"
        f"| 决策项 | `deploy.yaml`（第 2 节逐项白话解释） |\n\n"
        f"## 2. 超参数（`deploy.yaml`，改完要重新 `cqd check`）\n\n"
        f"| 项 | 值 | 干嘛的 |\n|---|---|---|\n"
        f"| `period_s` | {contract.period_s} | 策略频率 {hz:.0f} Hz |\n"
        f"| `robot.gains` | 见 deploy.yaml | 每关节 kp/kd/力矩上限（TODO：白话解释各组） |\n"
        f"| `command_envelope` | {cfg.get('command_envelope')} | TODO：包络含义（本任务若无指令，写「不适用」并说明） |\n"
        f"| `guard` | {cfg.get('guard')} | 倾角告警/判摔阈值、退出切哪个模式 |\n"
        f"| `logging` | {cfg.get('logging')} | 日志频率 / 分块拍数 / 存不存观测 |\n\n"
        f"## 3. sim2sim（TODO：本任务的用例与判据）\n\n"
        f"```bash\n"
        f"uv run cqd sim {name} --viewer --keys --no-video --label 手动   # 如本任务有键盘控制（TODO 键位/含义）\n"
        f"uv run cqd sim {name} --duration 10 --no-video --label t1        # TODO 换成你要跑的用例\n"
        f"uv run cqd review {name}\n```\n\n"
        f"## 4. sim2real（机器人板载；有 B-Human 时先让它让路，跑完恢复）\n\n"
        f"```bash\n"
        f"# 一次性：本机推包 + 板上装缺的包\n"
        f"bash tools/push_robot.sh <user@host>\n"
        f"# 机器人上：\n"
        f"source /opt/ros/humble/setup.bash && source /opt/booster/BoosterRos2Interface/install/setup.bash\n"
        f"systemctl --user stop bhuman.service; systemctl --user is-active bhuman.service   # 期望 inactive\n"
        f"cd ~/cquick_deploy && python3 run_cqd.py check {name} && python3 run_cqd.py real {name} --label d1\n"
        f"# 退出后恢复：systemctl --user start bhuman.service; pgrep -cf Config/bhuman    # 期望 2\n```\n"
        f"（键位/启动按键按本任务契约写：TODO。分级放行 D0–D4 见 `cquick_deploy/docs/cli.md`。）\n",
        encoding="utf-8",
    )
    return dep
