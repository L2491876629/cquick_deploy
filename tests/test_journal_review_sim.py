from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cquick_deploy.journal import Journal, load_journal
from cquick_deploy.review import write_summary

from cquick_deploy.assets import repo_root

DEP_NAME = "amp-b5500-20261221"


def _synthetic_run(tmp: Path, n: int = 120) -> Path:
    run = tmp / "run1"
    man = {
        "deployment": "synthetic", "mode": "sim", "contract": "synthetic",
        "joint_names": [f"j{i}" for i in range(4)],
        "effort_limit": [10.0, 10.0, 10.0, 10.0],
        "period_s": 0.02,
    }
    j = Journal(run, man, chunk_steps=50, save_obs=False)
    for k in range(n):
        cmd = [1.0, 0.0, 0.0] if k < 60 else [0.0, 0.0, 0.0]
        vx = 0.9 if k < 60 else 0.0
        j.append(
            t=k * 0.02, cmd=cmd, raw_action=np.zeros(2), target=np.zeros(4),
            q=np.zeros(4), dq=np.zeros(4), tau=np.full(4, 1.0), tilt_deg=2.0 if k < 100 else 70.0,
            clamped=0.0, warn=0.0, root_pos=np.array([0.01 * k, 0.0, 0.5]),
            root_quat=np.array([1.0, 0.0, 0.0, 0.0]), lin_vel_b=np.array([vx, 0.0, 0.0]),
            ang_vel_b=np.zeros(3),
        )
    j.close(stop_reason="duration", wall_s=1.0, fell=False)
    return run


def test_journal_roundtrip_and_chunks(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    files = sorted(run.glob("journal_*.npz"))
    assert len(files) == 3  # 120 / 50 = 3 块（50, 50, 20）
    data = load_journal(run)
    assert data["q"].shape == (120, 4)
    assert data["cmd"].shape == (120, 3)


def test_review_summary_segments(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    s = write_summary(run)
    assert s["steps"] == 120
    assert len(s["segments"]) == 2
    assert abs(s["segments"][0]["mean_vx"] - 0.9) < 1e-6
    assert s["segments"][1]["cmd_vx"] == 0.0
    assert s["tilt_max_deg"] == 70.0
    assert s["tau_peak_ratio"] == pytest.approx(0.1)
    assert (run / "summary.json").is_file() and (run / "summary.csv").is_file()


def test_sim_smoke_short_run(tmp_path: Path) -> None:
    dep_dir = repo_root() / "deployments" / DEP_NAME
    if not (dep_dir / "model.onnx").is_file():
        pytest.skip("部署未注册")
    from cquick_deploy.runtime import load_deployment
    from cquick_deploy.sim import run_sim
    from cquick_deploy.source import FixedSource

    dep = load_deployment(dep_dir)
    run = tmp_path / "sim"
    s = run_sim(dep, run, FixedSource([0.0, 0.0, 0.0]), duration=0.4, video=None, log_obs=False)
    assert s["steps"] == 20
    assert s["fell"] is False
    assert s["tilt_max_deg"] < 20
    assert (run / "journal_000.npz").is_file() and (run / "manifest.json").is_file()
    assert (run / "end.json").is_file()


def test_real_errors_on_non_linux(tmp_path: Path) -> None:
    import platform

    from cquick_deploy.assets import repo_root as rr

    dep_dir = rr() / "deployments" / DEP_NAME
    if not (dep_dir / "model.onnx").is_file():
        pytest.skip("部署未注册")
    from cquick_deploy.real import run_real
    from cquick_deploy.runtime import load_deployment

    dep = load_deployment(dep_dir)
    if platform.system() == "Windows":
        with pytest.raises(RuntimeError, match="Linux"):
            run_real(dep, tmp_path / "real")
    else:
        pytest.skip("只在 Windows 验证该错误分支")
