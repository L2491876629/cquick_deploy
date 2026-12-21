"""静态契约闸（cqd check）：离线检查一个部署文件夹是否自洽、可跑。

每一项返回 (id, ok, msg)；全部 PASS 才算注册成功。不通过就停在这里，不往 sim / real 走。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .assets import mjcf_for, resolve_assets
from .contract import normalize_contract
from .deploy_cfg import load_deploy_yaml, sha256_file
from .onnx_meta import onnx_info
from .robots import get_robot
from .robots.k1 import gains_from_groups, k1_joint_names, map_contract, norm_joint

STOP_MODES = ("walking", "prepare", "damping")


@dataclass
class Item:
    id: str
    ok: bool
    msg: str


class _Check:
    def __init__(self) -> None:
        self.items: list[Item] = []

    def add(self, cid: str, ok: bool, msg: str) -> bool:
        self.items.append(Item(cid, bool(ok), msg))
        return bool(ok)


def run_check(deployment_dir: Path, verbose: bool = False) -> list[Item]:
    dep = Path(deployment_dir).resolve()
    c = _Check()

    # ---- A1 deploy.yaml ----
    try:
        cfg = load_deploy_yaml(dep)
        c.add("A1 deploy.yaml", True, f"deployment={cfg['deployment']}")
    except Exception as e:  # noqa: BLE001
        c.add("A1 deploy.yaml", False, str(e))
        return c.items

    # ---- A2 contract.json ----
    contract = None
    try:
        cp = dep / cfg["contract"].get("file", "contract.json")
        payload = json.loads(cp.read_text(encoding="utf-8"))
        contract = normalize_contract(payload)
        name_ok = contract.name == cfg["contract"].get("name", contract.name)
        c.add(
            "A2 契约",
            name_ok,
            f"name={contract.name} obs={contract.obs_dim} act={contract.action_dim} "
            f"period={contract.period_s}s recipe={contract.observation.recipe}",
        )
    except Exception as e:  # noqa: BLE001
        c.add("A2 契约", False, str(e))

    # ---- A3 model.onnx 文件/哈希/维度 ----
    info = None
    try:
        mp = dep / cfg["model"].get("file", "model.onnx")
        sha = sha256_file(mp)
        sha_txt = (dep / "sha256.txt").read_text(encoding="utf-8") if (dep / "sha256.txt").is_file() else ""
        sha_ok = sha in sha_txt
        info = onnx_info(mp)
        in0, out0 = info["inputs"][0], info["outputs"][0]
        dim_ok = (
            len(info["inputs"]) == 1
            and len(info["outputs"]) == 1
            and in0["type"] == "tensor(float)"
            and out0["type"] == "tensor(float)"
            and (contract is None or (in0["shape"] == [1, contract.obs_dim] and out0["shape"] == [1, contract.action_dim]))
        )
        c.add("A3 模型", sha_ok and dim_ok, f"sha256={'一致' if sha_ok else '不一致'} in={in0['shape']} out={out0['shape']}")
    except Exception as e:  # noqa: BLE001
        c.add("A3 模型", False, str(e))

    # ---- A4 ONNX 内嵌 metadata 与 contract.json 一致 ----
    try:
        assert info is not None and contract is not None
        md = info["metadata"]
        ok = True
        notes = []
        if "contract" in md or "name" in md:
            onnx_name = md.get("contract", md.get("name"))
            ok &= onnx_name == contract.name
            notes.append(f"contract={onnx_name}")
        if "action_names" in md:
            names = [s.strip() for s in md["action_names"].split(",")]
            ok &= names == contract.action.names
            notes.append("action_names 一致" if names == contract.action.names else "action_names 不一致")
        if "action_scale" in md:
            sc = np.array([float(x) for x in md["action_scale"].split(",")])
            ok &= bool(np.allclose(sc, contract.action.scale, atol=1e-6))
            notes.append("action_scale 一致" if ok else "action_scale 不一致")
        if "default_joint_pos" in md:
            dp = np.array([float(x) for x in md["default_joint_pos"].split(",")])
            ok2 = bool(np.allclose(dp, contract.action.default_joint_pos, atol=1e-6))
            ok &= ok2
            notes.append("default 一致" if ok2 else "default 不一致")
        if "observation_dim" in md:
            ok &= int(md["observation_dim"]) == contract.obs_dim
        c.add("A4 ONNX↔契约", ok, "; ".join(notes) or "ONNX 无内嵌 metadata（跳过比对）")
    except Exception as e:  # noqa: BLE001
        c.add("A4 ONNX↔契约", False, str(e))

    # ---- A5 机器人资产（部署覆盖 > 库内默认）----
    robot_name = cfg["robot"].get("type", "k1")
    mjcf_name = cfg["robot"].get("mjcf", "K1_22dof.xml")
    assets_root = source = None
    try:
        robot_mod = get_robot(robot_name)
        assets_root, source = resolve_assets(robot_name, dep, mjcf_name)
        mjcf = mjcf_for(robot_name, assets_root, source, mjcf_name)
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(mjcf))
        c.add(
            "A5 资产",
            True,
            f"robot={robot_name} source={source} mjcf={mjcf.name} nu={model.nu} nq={model.nq} "
            f"({mjcf.parent})",
        )
    except Exception as e:  # noqa: BLE001
        c.add("A5 资产", False, str(e))
        model = None

    # ---- A6 契约关节 ↔ 机器人 22 关节 一一映射 ----
    mapping = None
    try:
        assert contract is not None
        mapping = map_contract(contract.action.names, contract.excluded_joint_names)
        c.add(
            "A6 关节映射",
            True,
            f"{len(mapping.action_idx)} 动作 + {len(mapping.excluded_idx)} 排除 = {len(k1_joint_names())}；"
            f"排除={[norm_joint(n) for n in contract.excluded_joint_names]}",
        )
    except Exception as e:  # noqa: BLE001
        c.add("A6 关节映射", False, str(e))

    # ---- A7 gains（PD + 力矩限幅）不重不漏 ----
    try:
        gains = gains_from_groups(cfg["robot"]["gains"])
        ok = bool(np.all(gains.stiffness > 0) and np.all(gains.damping > 0) and np.all(gains.effort_limit > 0))
        c.add("A7 增益/限幅", ok, f"kp={gains.stiffness[[10, 13, 14]].tolist()}… kd={gains.damping[[10, 13, 14]].tolist()}…")
    except Exception as e:  # noqa: BLE001
        c.add("A7 增益/限幅", False, str(e))
        gains = None

    # ---- A8 默认站姿落在关节范围内 ----
    try:
        assert contract is not None and model is not None
        import mujoco

        # 用 MJCF 的关节顺序（去掉 free joint）核对默认角
        from .robots.k1 import k1_norm_names

        jnames = [mujoco_joint_name(mujoco, model, i) for i in range(1, model.njnt)]  # 跳过 world free joint
        m_norm = [norm_joint(n) for n in jnames]
        lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
        bad = []
        pos_of_robot = {ri: ci for ci, ri in enumerate(mapping.action_idx)} if mapping else {}
        for k, nm in enumerate(k1_norm_names()):
            if nm not in m_norm:
                bad.append(f"{nm}: 资产里找不到")
                continue
            j = m_norm.index(nm)
            ci = pos_of_robot.get(k)
            q = float(contract.action.default_joint_pos[ci]) if ci is not None else 0.0
            if not (lo[j] - 1e-6 <= q <= hi[j] + 1e-6):
                bad.append(f"{nm}: q_def={q:.3f} 不在 [{lo[j]:.3f}, {hi[j]:.3f}]")
        c.add("A8 默认站姿", not bad, "; ".join(bad) if bad else "契约默认角全部落在资产关节范围内")
    except Exception as e:  # noqa: BLE001
        c.add("A8 默认站姿", False, str(e))

    # ---- A9 指令包络 ----
    try:
        env = cfg["command_envelope"]
        ok = all(isinstance(env.get(k), (list, tuple)) and len(env[k]) == 2 and env[k][0] < env[k][1] for k in ("vx", "vy", "wz"))
        c.add("A9 指令包络", ok, f"vx={env.get('vx')} vy={env.get('vy')} wz={env.get('wz')}")
    except Exception as e:  # noqa: BLE001
        c.add("A9 指令包络", False, str(e))

    # ---- A10 守卫 ----
    try:
        g = cfg["guard"]
        warn, stop = float(g["tilt_warn_deg"]), float(g["tilt_stop_deg"])
        ok = 0 < warn < stop < 90 and g.get("stop_mode", "walking") in STOP_MODES
        c.add("A10 守卫", ok, f"warn={warn}° stop={stop}° stop_mode={g.get('stop_mode', 'walking')}")
    except Exception as e:  # noqa: BLE001
        c.add("A10 守卫", False, str(e))

    # ---- A11 周期一致 + 日志 ----
    try:
        assert contract is not None
        lg = cfg["logging"]
        ok = abs(float(cfg["period_s"]) - contract.period_s) < 1e-9 and float(lg.get("rate_hz", 50)) == 1.0 / contract.period_s
        c.add("A11 周期/日志", ok, f"period={cfg['period_s']} logging={lg}")
    except Exception as e:  # noqa: BLE001
        c.add("A11 周期/日志", False, str(e))

    return c.items


def mujoco_joint_name(mujoco, model, i: int) -> str:
    return str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "")


def print_items(items: list[Item]) -> bool:
    ok_all = True
    for it in items:
        print(f"[{'PASS' if it.ok else 'FAIL'}] {it.id:14s} {it.msg}")
        ok_all &= it.ok
    print(f"\n{'ALL PASS' if ok_all else 'FAILED'}")
    return ok_all
