"""复盘：run 目录（journal_*.npz + manifest.json + end.json）→ summary.json/csv/png。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .journal import load_journal


def _segments(cmd: np.ndarray) -> list[tuple[int, int]]:
    t = len(cmd)
    if t == 0:
        return []
    ch = np.where(np.any(np.abs(np.diff(cmd, axis=0)) > 1e-4, axis=1))[0] + 1
    starts = np.r_[0, ch]
    ends = np.r_[starts[1:], t]
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def write_summary(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    data = load_journal(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) if (run_dir / "manifest.json").is_file() else {}
    end = json.loads((run_dir / "end.json").read_text(encoding="utf-8")) if (run_dir / "end.json").is_file() else {}

    t = data["t"].reshape(-1).astype(np.float64)
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else float(manifest.get("period_s") or 0.02)
    cmd = data["cmd"].reshape(n, 3)
    tilt = data["tilt_deg"].reshape(-1).astype(np.float64)
    warn = data["warn"].reshape(-1) if "warn" in data else np.zeros(n)
    clamped = data["clamped"].reshape(-1) if "clamped" in data else np.zeros(n)

    joint_names = manifest.get("joint_names") or [f"j{i}" for i in range(data["q"].shape[1])]
    effort = np.asarray(manifest.get("effort_limit", []), dtype=np.float64)

    has_vel = "lin_vel_b" in data
    has_ang = "ang_vel_b" in data
    has_pos = "root_pos" in data

    def _seg_metrics(i0: int, i1: int) -> dict:
        j0 = i0 + int(0.4 * (i1 - i0))  # 后 60% 当稳态窗
        j1 = max(j0 + 1, i1)
        row = {
            "i0": i0, "i1": i1,
            "t0": float(t[i0]), "t1": float(t[i1 - 1] + dt), "dur_s": float((i1 - i0) * dt),
            "cmd_vx": float(cmd[i0, 0]), "cmd_vy": float(cmd[i0, 1]), "cmd_wz": float(cmd[i0, 2]),
            "cmd_steady_vx": float(cmd[j0:j1, 0].mean()),
            "mean_vx": float(data["lin_vel_b"][j0:j1, 0].mean()) if has_vel else None,
            "mean_vy": float(data["lin_vel_b"][j0:j1, 1].mean()) if has_vel else None,
            "mean_wz": float(data["ang_vel_b"][j0:j1, 2].mean()) if has_ang else None,
            "mean_tilt_deg": float(tilt[i0:i1].mean()),
            "max_tilt_deg": float(tilt[i0:i1].max()),
        }
        return row

    segs = [_seg_metrics(a, b) for a, b in _segments(cmd)]

    tau = data["tau"].astype(np.float64)
    tau_peak = np.abs(tau).max(axis=0)
    peak_by_joint = {nm: float(v) for nm, v in zip(joint_names, tau_peak)}
    summary: dict = {
        "run_dir": str(run_dir),
        "deployment": manifest.get("deployment"),
        "mode": manifest.get("mode"),
        "contract": manifest.get("contract"),
        "steps": int(n),
        "duration_s": float(n * dt),
        "dt_s": dt,
        "wall_s": end.get("wall_s"),
        "speed_x_realtime": end.get("speed_x_realtime"),
        "stop_reason": end.get("stop_reason"),
        "fell": bool(end.get("fell", False)),
        "tilt_max_deg": float(tilt.max()),
        "tilt_mean_deg": float(tilt.mean()),
        "tilt_warn_steps": int((warn > 0.5).sum()),
        "clamped_steps": int((clamped > 0.5).sum()),
        "raw_action_abs_max": float(np.abs(data["raw_action"]).max()),
        "raw_action_abs_mean": float(np.abs(data["raw_action"]).mean()),
        "tau_peak_by_joint": peak_by_joint,
        "tau_peak_max": float(tau_peak.max()),
        "track_err_rms": float(np.sqrt(((data["target"] - data["q"]) ** 2).mean())),
        "segments": segs,
    }
    if len(effort) == tau.shape[1]:
        ratio = tau_peak / np.maximum(effort, 1e-9)
        summary["tau_peak_ratio"] = float(ratio.max())
        summary["tau_peak_ratio_joint"] = str(joint_names[int(np.argmax(ratio))])
        sat = np.abs(tau) >= (0.999 * effort).reshape(1, -1)
        summary["tau_saturation_steps"] = int(sat.any(axis=1).sum())
    if has_pos:
        p = data["root_pos"].astype(np.float64)
        d = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
        summary["path_xy_m"] = float(d.sum()) if d.size else 0.0
        summary["net_xy_m"] = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
        summary["final_pos"] = [float(x) for x in p[-1]]
        summary["min_height_m"] = float(p[:, 2].min())
    if has_vel:
        summary["vx_mean"] = float(data["lin_vel_b"][:, 0].mean())
        summary["vx_max"] = float(data["lin_vel_b"][:, 0].max())

    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_segments_csv(run_dir / "summary.csv", segs)
    _try_plot(run_dir, data, segs)
    return summary


def _write_segments_csv(path: Path, segs: list[dict]) -> None:
    if not segs:
        return
    cols = list(segs[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in segs:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def _try_plot(run_dir: Path, data: dict, segs: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    t = data["t"]
    cmd = data["cmd"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    if "lin_vel_b" in data:
        axes[0].plot(t, cmd[:, 0], "k--", label="cmd vx")
        axes[0].plot(t, data["lin_vel_b"][:, 0], "C0", label="vx (body)")
        axes[0].plot(t, data["lin_vel_b"][:, 1], "C1", label="vy (body)")
    else:
        axes[0].plot(t, cmd[:, 0], "k--", label="cmd vx")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("vel m/s")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, cmd[:, 2], "k--", label="cmd wz")
    if "ang_vel_b" in data:
        axes[1].plot(t, data["ang_vel_b"][:, 2], "C2", label="wz (body)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_ylabel("yaw rad/s")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t, data["tilt_deg"], "C3")
    axes[2].axhline(35, color="orange", ls=":", lw=1)
    axes[2].axhline(60, color="red", ls=":", lw=1)
    axes[2].set_ylabel("tilt deg")
    axes[2].set_xlabel("t (s)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(run_dir / "summary.png", dpi=110)
    plt.close(fig)


def format_summary(s: dict) -> str:
    lines = []
    lines.append(f"── summary（{s.get('mode')} / {s.get('deployment')}）──")
    lines.append(
        f"  {s['steps']} 拍 / {s['duration_s']:.2f}s  stop={s.get('stop_reason')}  fell={s.get('fell')}  "
        f"tilt max={s['tilt_max_deg']:.1f}° mean={s['tilt_mean_deg']:.1f}°"
    )
    if "vx_mean" in s:
        lines.append(
            f"  vx mean={s['vx_mean']:.3f} max={s['vx_max']:.3f} m/s  "
            f"path={s.get('path_xy_m', 0):.2f} m net={s.get('net_xy_m', 0):.2f} m  "
            f"min_h={s.get('min_height_m', float('nan')):.3f} m"
        )
    extra = ""
    if "tau_peak_ratio" in s:
        extra = f"  tau peak/limit={s['tau_peak_ratio']:.2f}（{s.get('tau_peak_ratio_joint')}） sat_steps={s.get('tau_saturation_steps')}"
    lines.append(
        f"  |raw_action| max={s['raw_action_abs_max']:.2f} mean={s['raw_action_abs_mean']:.2f}  "
        f"track_err_rms={s['track_err_rms']:.3f} rad  clamp_steps={s['clamped_steps']} warn_steps={s['tilt_warn_steps']}{extra}"
    )
    for r in s.get("segments", []):
        vx = "" if r["mean_vx"] is None else f" vx={r['mean_vx']:.2f}"
        wz = "" if r["mean_wz"] is None else f" wz={r['mean_wz']:+.2f}"
        lines.append(
            f"    seg [{r['t0']:.1f},{r['t1']:.1f})s cmd=({r['cmd_vx']:.2f},{r['cmd_vy']:.2f},{r['cmd_wz']:+.2f}){vx}{wz} "
            f"tilt_mean={r['mean_tilt_deg']:.1f}°"
        )
    return "\n".join(lines)
