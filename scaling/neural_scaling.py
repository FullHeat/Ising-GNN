#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("curve_rows", "rows", "data"):
                if key in payload:
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(f"Expected a list of rows in {path}")
        return [dict(row) for row in payload]

    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_float(value, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_size_from_label(label: str) -> float:
    matches = re.findall(r"(\d+(?:x\d+)+)", str(label))
    if not matches:
        matches = re.findall(r"(\d+)", str(label))
    if not matches:
        raise ValueError(f"Cannot infer linear size from label '{label}'")
    return float(matches[-1].split("x")[0])


def fit_line(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"), "n": n}
    coeff = np.polyfit(x[ok], y[ok], 1)
    pred = coeff[0] * x[ok] + coeff[1]
    den = float(np.sum((y[ok] - np.mean(y[ok])) ** 2))
    r2 = float("nan") if den <= 0.0 else 1.0 - float(np.sum((y[ok] - pred) ** 2)) / den
    return {"slope": float(coeff[0]), "intercept": float(coeff[1]), "r2": r2, "n": n}


def fit_log_power(L: np.ndarray, values: np.ndarray, sign: float = 1.0) -> dict:
    L = np.asarray(L, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(L) & np.isfinite(values) & (L > 0.0) & (values > 0.0)
    fit = fit_line(np.log(L[ok]), np.log(values[ok]))
    return {
        "exponent": sign * fit["slope"],
        "log_prefactor": fit["intercept"],
        "r2": fit["r2"],
        "n": fit["n"],
    }


def fit_shift_with_nu(L: np.ndarray, temps: np.ndarray, nu: float | None) -> dict:
    if nu is None or not math.isfinite(float(nu)) or float(nu) <= 0.0:
        return {"nu_fixed": None, "tc_infinite": None, "lambda": None, "r2": None, "n": 0}
    L = np.asarray(L, dtype=np.float64)
    temps = np.asarray(temps, dtype=np.float64)
    ok = np.isfinite(L) & np.isfinite(temps) & (L > 0.0)
    fit = fit_line(L[ok] ** (-1.0 / float(nu)), temps[ok])
    return {
        "nu_fixed": float(nu),
        "tc_infinite": fit["intercept"],
        "lambda": fit["slope"],
        "r2": fit["r2"],
        "n": fit["n"],
    }


def crossing_temperature(temps: np.ndarray, values: np.ndarray, level: float) -> tuple[float, str]:
    order = np.argsort(temps)
    x = np.asarray(temps, dtype=np.float64)[order]
    y = np.asarray(values, dtype=np.float64)[order]
    if x.size == 0:
        return float("nan"), "empty"

    diff = y - float(level)
    for idx in range(x.size - 1):
        d0 = diff[idx]
        d1 = diff[idx + 1]
        if d0 == 0.0:
            return float(x[idx]), "exact"
        if d0 * d1 < 0.0:
            if y[idx + 1] == y[idx]:
                return float(0.5 * (x[idx] + x[idx + 1])), "flat"
            alpha = (float(level) - y[idx]) / (y[idx + 1] - y[idx])
            return float(x[idx] + alpha * (x[idx + 1] - x[idx])), "linear"

    closest = int(np.nanargmin(np.abs(diff)))
    return float(x[closest]), "closest"


def max_abs_slope(temps: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    temps = np.asarray(temps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(temps)
    x = temps[order]
    y = values[order]
    if x.size < 2:
        return float("nan"), float("nan")
    slope = np.gradient(y, x)
    idx = int(np.nanargmax(np.abs(slope)))
    return float(abs(slope[idx])), float(x[idx])


def group_curve_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        key = (str(row.get("domain", "")), str(row.get("family", "")), str(row.get("label", "")))
        grouped.setdefault(key, []).append(row)
    return [
        {
            "domain": domain,
            "family": family,
            "label": label,
            "rows": sorted(items, key=lambda row: parse_float(row.get("temp_idx"), parse_float(row.get("temp")))),
        }
        for (domain, family, label), items in sorted(grouped.items())
    ]


def per_size_rows(curve_rows: list[dict], level: float, width_levels: tuple[float, float]) -> list[dict]:
    out: list[dict] = []
    for group in group_curve_rows(curve_rows):
        rows = group["rows"]
        temps = np.asarray([parse_float(row.get("temp")) for row in rows], dtype=np.float64)
        probs = np.asarray([parse_float(row.get("phase_prob_mean")) for row in rows], dtype=np.float64)
        stds = np.asarray([parse_float(row.get("phase_prob_std")) for row in rows], dtype=np.float64)

        T_level, method = crossing_temperature(temps, probs, level)
        T_hi, method_hi = crossing_temperature(temps, probs, width_levels[0])
        T_lo, method_lo = crossing_temperature(temps, probs, width_levels[1])
        width = abs(T_lo - T_hi) if math.isfinite(T_lo) and math.isfinite(T_hi) else float("nan")
        slope, T_slope = max_abs_slope(temps, probs)

        out.append(
            {
                "domain": group["domain"],
                "family": group["family"],
                "label": group["label"],
                "L": parse_size_from_label(group["label"]),
                "T_nn": T_level,
                "T_nn_method": method,
                "level": level,
                "width": width,
                "width_level_high": width_levels[0],
                "width_level_low": width_levels[1],
                "width_method_high": method_hi,
                "width_method_low": method_lo,
                "slope_abs_max": slope,
                "T_slope_abs_max": T_slope,
                "phase_prob_std_mean": float(np.nanmean(stds)) if stds.size else float("nan"),
                "n_temperatures": int(temps.size),
            }
        )
    return out


def family_summary(rows: list[dict], nu: float | None) -> list[dict]:
    out: list[dict] = []
    families = sorted({(row["domain"], row["family"]) for row in rows})
    for domain, family in families:
        group = [row for row in rows if row["domain"] == domain and row["family"] == family]
        group = sorted(group, key=lambda row: float(row["L"]))
        L = np.asarray([row["L"] for row in group], dtype=np.float64)
        T_nn = np.asarray([row["T_nn"] for row in group], dtype=np.float64)
        width = np.asarray([row["width"] for row in group], dtype=np.float64)
        slope = np.asarray([row["slope_abs_max"] for row in group], dtype=np.float64)
        shift = fit_shift_with_nu(L, T_nn, nu)
        width_fit = fit_log_power(L, width, sign=-1.0)
        slope_fit = fit_log_power(L, slope, sign=1.0)
        out.append(
            {
                "domain": domain,
                "family": family,
                "n_sizes": len(group),
                "L_values": ",".join(f"{value:g}" for value in L),
                "nu_fixed": shift["nu_fixed"],
                "Tc_nn_infinite": shift["tc_infinite"],
                "lambda_nn_shift": shift["lambda"],
                "nn_shift_r2": shift["r2"],
                "inv_nu_from_width": width_fit["exponent"],
                "width_r2": width_fit["r2"],
                "width_n": width_fit["n"],
                "inv_nu_from_slope": slope_fit["exponent"],
                "slope_r2": slope_fit["r2"],
                "slope_n": slope_fit["n"],
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute finite-size scaling diagnostics from saved GNN phase-curve rows."
    )
    parser.add_argument(
        "--curve_rows",
        type=Path,
        nargs="+",
        required=True,
        help="curve_rows.csv or curve_rows.json files produced by evaluate_gnn.py.",
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for CSV/JSON results.")
    parser.add_argument("--level", type=float, default=0.5, help="Probability level used as T_nn(L).")
    parser.add_argument(
        "--width_levels",
        type=float,
        nargs=2,
        default=(0.75, 0.25),
        metavar=("HIGH", "LOW"),
        help="Two probability levels used to define the transition width.",
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=None,
        help="Optional fixed nu for the leading shift fit T_nn(L)=Tc+lambda L^(-1/nu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    for path in args.curve_rows:
        rows.extend(read_rows(path))
    if not rows:
        raise SystemExit("No curve rows were loaded")

    per_size = per_size_rows(rows, level=args.level, width_levels=tuple(args.width_levels))
    summary = family_summary(per_size, nu=args.nu)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "neural_per_size.csv", per_size)
    write_csv(args.output_dir / "neural_family_summary.csv", summary)
    write_json(
        args.output_dir / "neural_scaling.json",
        {
            "config": {
                "curve_rows": [str(path) for path in args.curve_rows],
                "level": args.level,
                "width_levels": list(args.width_levels),
                "nu": args.nu,
            },
            "per_size": per_size,
            "family_summary": summary,
        },
    )

    print(f"[neural-scaling] records: {len(per_size)}")
    print(f"[neural-scaling] families: {len(summary)}")
    print(f"[neural-scaling] output: {args.output_dir}")


if __name__ == "__main__":
    main()
