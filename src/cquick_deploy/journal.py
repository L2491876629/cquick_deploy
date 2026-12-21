"""50 Hz 状态日志：分块写 npz（每 chunk_steps 拍落一块，崩了最多丢一块）+ manifest.json。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Journal:
    """按月/拍追加字段，按块 flush。

    用法：
        j = Journal(run_dir, manifest, chunk_steps=500)
        j.append(t=..., cmd=..., ...)
        j.close(stop_reason="duration")
    """

    def __init__(self, run_dir: Path, manifest: dict | None = None, chunk_steps: int = 500, save_obs: bool = True) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chunk_steps = int(chunk_steps)
        self.save_obs = bool(save_obs)
        self._rows: dict[str, list[np.ndarray]] = {}
        self._keys: tuple[str, ...] | None = None
        self._n_in_chunk = 0
        self._chunk = 0
        self._total = 0
        self._closed = False
        if manifest is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def append(self, **fields) -> None:
        if self._closed:
            raise RuntimeError("journal 已关闭")
        if "obs" in fields and not self.save_obs:
            fields.pop("obs")
        keys = tuple(sorted(fields.keys()))
        if self._keys is None:
            self._keys = keys
            self._rows = {k: [] for k in keys}
        elif keys != self._keys:
            raise ValueError(f"字段集合变了：{keys} vs {self._keys}")
        for k in self._keys:
            self._rows[k].append(np.asarray(fields[k]).reshape(-1))
        self._n_in_chunk += 1
        self._total += 1
        if self._n_in_chunk >= self.chunk_steps:
            self._flush()

    def _flush(self) -> None:
        if self._n_in_chunk == 0:
            return
        data = {k: np.stack(v).astype(np.float32) for k, v in self._rows.items()}
        np.savez(self.dir / f"journal_{self._chunk:03d}.npz", **data)
        self._chunk += 1
        self._rows = {k: [] for k in self._keys or ()}
        self._n_in_chunk = 0

    @property
    def steps(self) -> int:
        return self._total

    def close(self, **end_info) -> None:
        if self._closed:
            return
        self._flush()
        self._closed = True
        info = {"steps": self._total, "chunks": self._chunk, **end_info}
        (self.dir / "end.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def load_journal(run_dir: Path) -> dict[str, np.ndarray]:
    """把 run 目录下所有 journal_*.npz 拼成 {key: (T, D)}。"""
    files = sorted(Path(run_dir).glob("journal_*.npz"))
    if not files:
        raise FileNotFoundError(f"{run_dir} 里没有 journal_*.npz")
    parts: dict[str, list[np.ndarray]] = {}
    for f in files:
        with np.load(f) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}
