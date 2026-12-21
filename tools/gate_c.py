"""闸 C 套装：一条命令跑完 sim2sim 的 C0–C4，打表并写 runs/gate_c_<时间>.md。

用法（仓库根）：
    uv run python tools/gate_c.py amp-b5500-20261221
    uv run python tools/gate_c.py amp-b5500-20261221 --quick     # 时长减半，冒烟用
    uv run python tools/gate_c.py amp-b5500-20261221 --video     # 每例都录像（慢 ≈14 拍/秒）

判据只用数值（tilt / fell / 稳态速度 / τ 限幅），视频仅作留档。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cquick_deploy.assets import repo_root  # noqa: E402
from cquick_deploy.deploy_cfg import resolve_deployment_ref  # noqa: E402
from cquick_deploy.runtime import load_deployment  # noqa: E402
from cquick_deploy.sim import run_sim  # noqa: E402
from cquick_deploy.source import FixedSource, TimelineSource  # noqa: E402

CASES = [
    ("c0-stand", "0,0,0", 10.0),
    ("c1-vx1.2", "1.2,0,0", 10.0),
    ("c2-vx2.5", "2.5,0,0", 10.0),
    ("c2-vx2.75", "2.75,0,0", 10.0),
    ("c3-vy+0.4", "0,0.4,0", 6.0),
    ("c3-vy-0.4", "0,-0.4,0", 6.0),
    ("c3-back0.5", "-0.5,0,0", 6.0),
    ("c3-wz+1.0", "0,0,1.0", 6.0),
    ("c3-wz-1.0", "0,0,-1.0", 6.0),
    ("c3-wz+0.6", "0,0,0.6", 6.0),
    ("c3-combo", "0.5,0.3,0.4", 6.0),
    ("c4-stopstart", None, 10.0),
]
TIMELINE = ROOT / "tools" / "timelines" / "c4_stopstart.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("deployment")
    ap.add_argument("--quick", action="store_true", help="时长减半（冒烟）")
    ap.add_argument("--video", action="store_true", help="每例录像（慢）")
    args = ap.parse_args()

    dep = load_deployment(resolve_deployment_ref(args.deployment, (Path.cwd() / "deployments")))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = []
    for label, cmd_s, dur in CASES:
        if args.quick:
            dur = max(1.0, dur / 2)
        if cmd_s is None:
            src = TimelineSource.from_csv(TIMELINE)
        else:
            src = FixedSource([float(x) for x in cmd_s.split(",")])
        run_dir = dep.dir / "runs" / f"{stamp}_gateC_{label}"
        s = run_sim(
            dep, run_dir, src,
            duration=dur, viewer=False, pace="fast",
            video=(run_dir / "video.mp4") if args.video else None,
            log_obs=False,
        )
        seg = s["segments"][0] if s["segments"] else {}
        rows.append({
            "case": label,
            "cmd": cmd_s if cmd_s is not None else "timeline(1.2→0→1.2)",
            "dur": dur,
            "fell": s["fell"],
            "tilt": s["tilt_max_deg"],
            "vx": seg.get("mean_vx"),
            "vy": seg.get("mean_vy"),
            "wz": seg.get("mean_wz"),
            "tau": s.get("tau_peak_ratio"),
            "sat": s.get("tau_saturation_steps", 0),
            "net": s.get("net_xy_m", 0.0),
            "run": run_dir.name,
        })

    def f(x, nd=2):
        return "" if x is None else f"{x:.{nd}f}"

    lines = [
        f"# 闸 C 表 · {dep.name} · {stamp}",
        "",
        "| case | 指令 | 时长 s | 摔倒 | 倾角 max ° | 稳态 vx | 稳态 vy | 稳态 wz | τ峰/限幅 | 饱和拍 | 净位移 m | run |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['cmd']} | {r['dur']:.0f} | {'是' if r['fell'] else '否'} | {r['tilt']:.1f} | "
            f"{f(r['vx'])} | {f(r['vy'])} | {f(r['wz'])} | {f(r['tau'])} | {r['sat']} | {r['net']:.2f} | `{r['run']}` |"
        )
    table = "\n".join(lines) + "\n"
    out = dep.dir / "runs" / f"gate_c_{stamp}.md"
    out.write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"[gate_c] 表已写：{out}")
    n_fell = sum(1 for r in rows if r["fell"])
    print(f"[gate_c] {len(rows)} 例，摔倒 {n_fell} 例")
    return 0 if n_fell == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
