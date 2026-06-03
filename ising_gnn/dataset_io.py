from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import numpy as np


def save_dataset(
    out_dir: str | Path,
    dataset_label: str,
    temps: np.ndarray,
    X: np.ndarray,
    E: np.ndarray,
    M: np.ndarray,
    edge_index: np.ndarray,
    positions: np.ndarray | None,
    meta: dict,
    out_tag: str | None = None,
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_temps = int(temps.shape[0])
    saved_per_temperature = int(X.shape[1])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"__{stamp}" + (f"_{out_tag}" if out_tag else "")
    base = out_dir / f"{dataset_label}_ising_NT{n_temps}_K{saved_per_temperature}{suffix}"
    npz_path = base.with_suffix(".npz")
    json_path = base.with_suffix(".json")

    payload = {
        "temps": np.asarray(temps, dtype=np.float32),
        "X": np.asarray(X, dtype=np.int8),
        "E": np.asarray(E, dtype=np.float32),
        "M": np.asarray(M, dtype=np.float32),
        "edge_index": np.asarray(edge_index, dtype=np.int32),
    }
    if positions is not None:
        payload["positions"] = np.asarray(positions, dtype=np.float32)

    np.savez_compressed(npz_path, **payload)

    meta_payload = dict(meta)
    meta_payload.update(
        {
            "file": npz_path.name,
            "layout": "grouped_by_temperature",
            "spin_encoding": "pm1",
            "n_temperatures": n_temps,
            "saved_per_temperature": saved_per_temperature,
        }
    )
    json_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return npz_path, json_path
