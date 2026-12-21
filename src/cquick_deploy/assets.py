"""机器人资产解析：具体部署的覆盖目录 > 库内默认资产。

约定（与项目文档一致）：
  - 库内默认资产： <repo>/assets/robots/<ROBOT>/     例：assets/robots/K1/K1_22dof.xml
  - 单部署覆盖：   <repo>/deployments/<name>/robot/   存在即整目录覆盖（含 meshes/）

返回的 "assets_root" 形如 <repo>/assets（与 booster_assets.BOOSTER_ASSETS_DIR 同义），
这样上游拼出的 "{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof.xml" 能直接解析。
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """仓库根（含 pyproject.toml 的那层）。"""
    return Path(__file__).resolve().parents[2]


def default_assets_root() -> Path:
    """库内资产根（等价于 booster_assets.BOOSTER_ASSETS_DIR）。"""
    return repo_root() / "assets"


def robot_default_dir(robot: str) -> Path:
    return default_assets_root() / "robots" / robot.upper()


def default_mjcf(robot: str, name: str = "K1_22dof.xml") -> Path:
    return robot_default_dir(robot) / name


def resolve_assets(
    robot: str,
    deployment_dir: Path | None = None,
    mjcf_name: str | None = None,
) -> tuple[Path, str]:
    """解析本次运行使用的资产根。

    返回 (assets_root, source)：
      - source == "deployment"：部署目录的 robot/ 覆盖，assets_root 取
        部署目录的父级（让 "<root>/robots/<ROBOT>/<mjcf>" 也能拼出来，见下）。
      - source == "library"：库内默认 assets/。

    部署覆盖的两种摆放都接受：
      A) <部署>/robot/robots/K1/K1_22dof.xml   （与 assets/ 同构）
      B) <部署>/robot/K1_22dof.xml + meshes/   （扁平，直接就是一层的资产）
    """
    dep = Path(deployment_dir) if deployment_dir is not None else None
    if dep is not None:
        over = dep / "robot"
        if over.is_dir():
            structured = over / "robots" / robot.upper()
            if structured.is_dir():
                return over, "deployment"
            if any(over.glob("*.xml")):
                return over, "deployment"
    root = default_assets_root()
    if not robot_default_dir(robot).is_dir():
        raise FileNotFoundError(
            f"找不到机器人资产：{robot_default_dir(robot)}（robot={robot!r}）；"
            f"库内已有：{[p.name for p in (root / 'robots').glob('*')] if (root / 'robots').is_dir() else '无'}"
        )
    return root, "library"


def mjcf_for(robot: str, assets_root: Path, source: str, mjcf_name: str = "K1_22dof.xml") -> Path:
    """据 resolve_assets 的结果定位 MJCF 文件路径。"""
    if source == "deployment":
        structured = assets_root / "robots" / robot.upper() / mjcf_name
        if structured.is_file():
            return structured
        flat = assets_root / mjcf_name
        if flat.is_file():
            return flat
        raise FileNotFoundError(f"部署覆盖目录里找不到 {mjcf_name}：{assets_root}")
    p = robot_default_dir(robot) / mjcf_name
    if not p.is_file():
        raise FileNotFoundError(f"库内资产缺 {mjcf_name}：{p}")
    return p
