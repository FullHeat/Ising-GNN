#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ising_gnn.dataset import DatasetRecord, discover_datasets, load_dataset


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


def linear_size(record: DatasetRecord) -> float:
    if record.size_key:
        return float(record.size_key[0])
    cells = (record.meta.get("graph") or record.meta.get("lattice") or {}).get("cells")
    if cells:
        return float(cells[0])
    raise ValueError(f"Cannot infer linear size for {record.label}")


def peak_from_curve(temps: np.ndarray, values: np.ndarray, refine: str = "quadratic") -> tuple[float, float]:
    temps = np.asarray(temps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if temps.size != values.size or temps.size == 0:
        raise ValueError("temps and values must be non-empty arrays with the same length")

    idx = int(np.nanargmax(values))
    if refine != "quadratic" or temps.size < 3:
        return float(temps[idx]), float(values[idx])

    lo = max(0, idx - 1)
    hi = min(temps.size, idx + 2)
    if hi - lo < 3:
        return float(temps[idx]), float(values[idx])

    x = temps[lo:hi]
    y = values[lo:hi]
    try:
        a, b, c = np.polyfit(x, y, 2)
    except np.linalg.LinAlgError:
        return float(temps[idx]), float(values[idx])
    if not np.isfinite(a) or a >= 0.0:
        return float(temps[idx]), float(values[idx])

    x_peak = -b / (2.0 * a)
    if x_peak < float(x.min()) or x_peak > float(x.max()):
        return float(temps[idx]), float(values[idx])
    return float(x_peak), float(a * x_peak * x_peak + b * x_peak + c)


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


def fit_log_power(L: np.ndarray, values: np.ndarray) -> dict:
    L = np.asarray(L, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(L) & np.isfinite(values) & (L > 0.0) & (values > 0.0)
    fit = fit_line(np.log(L[ok]), np.log(values[ok]))
    return {
        "exponent": fit["slope"],
        "log_prefactor": fit["intercept"],
        "r2": fit["r2"],
        "n": fit["n"],
    }


def fit_shift_with_nu(L: np.ndarray, temps: np.ndarray, nu: float | None) -> dict:
    if nu is None or not math.isfinite(float(nu)) or float(nu) <= 0.0:
        return {
            "nu_fixed": None,
            "tc_infinite": None,
            "lambda": None,
            "r2": None,
            "n": 0,
        }

    L = np.asarray(L, dtype=np.float64)
    temps = np.asarray(temps, dtype=np.float64)
    ok = np.isfinite(L) & np.isfinite(temps) & (L > 0.0)
    x = L[ok] ** (-1.0 / float(nu))
    fit = fit_line(x, temps[ok])
    return {
        "nu_fixed": float(nu),
        "tc_infinite": fit["intercept"],
        "lambda": fit["slope"],
        "r2": fit["r2"],
        "n": fit["n"],
    }


def collect_records(data_root: Path | None, files: list[Path], target_mode: str) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    if data_root is not None:
        records.extend(discover_datasets(data_root, target_mode=target_mode))
    for path in files:
        records.append(load_dataset(path, target_mode=target_mode))
    unique: dict[Path, DatasetRecord] = {}
    for record in records:
        unique[record.npz_path.resolve()] = record
    return sorted(unique.values(), key=lambda r: (r.domain, r.family, r.size_key, r.label))


def per_record_row(record: DatasetRecord, peak_refine: str) -> dict:
    thermo = record.thermo
    T = np.asarray(thermo["T"], dtype=np.float64)
    chi = np.asarray(thermo["chi"], dtype=np.float64)
    cv = np.asarray(thermo["cv"], dtype=np.float64)
    binder = np.asarray(thermo["binder"], dtype=np.float64)

    t_chi, chi_max = peak_from_curve(T, chi, refine=peak_refine)
    t_cv, cv_max = peak_from_curve(T, cv, refine=peak_refine)
    binder_at_t_chi = float(np.interp(t_chi, T, binder)) if T.size else float("nan")

    return {
        "domain": record.domain,
        "family": record.family,
        "label": record.label,
        "L": linear_size(record),
        "n_nodes": record.lattice.n_nodes,
        "n_temperatures": record.n_temperatures,
        "samples_per_temperature": record.saved_per_temperature,
        "T_chi_peak": t_chi,
        "chi_max": chi_max,
        "T_cv_peak": t_cv,
        "cv_max": cv_max,
        "binder_at_T_chi_peak": binder_at_t_chi,
        "tc_ref": record.tc_ref,
        "tc_source": record.tc_source,
        "npz_path": str(record.npz_path),
    }


def family_summary(rows: list[dict], nu: float | None) -> list[dict]:
    out: list[dict] = []
    families = sorted({(row["domain"], row["family"]) for row in rows})
    for domain, family in families:
        group = [row for row in rows if row["domain"] == domain and row["family"] == family]
        group = sorted(group, key=lambda row: float(row["L"]))
        L = np.asarray([row["L"] for row in group], dtype=np.float64)
        chi_max = np.asarray([row["chi_max"] for row in group], dtype=np.float64)
        cv_max = np.asarray([row["cv_max"] for row in group], dtype=np.float64)
        T_chi = np.asarray([row["T_chi_peak"] for row in group], dtype=np.float64)
        T_cv = np.asarray([row["T_cv_peak"] for row in group], dtype=np.float64)

        chi_fit = fit_log_power(L, chi_max)
        cv_fit = fit_log_power(L, cv_max)
        chi_shift = fit_shift_with_nu(L, T_chi, nu)
        cv_shift = fit_shift_with_nu(L, T_cv, nu)

        out.append(
            {
                "domain": domain,
                "family": family,
                "n_sizes": len(group),
                "L_values": ",".join(f"{value:g}" for value in L),
                "gamma_over_nu_from_chi": chi_fit["exponent"],
                "gamma_over_nu_r2": chi_fit["r2"],
                "gamma_over_nu_n": chi_fit["n"],
                "alpha_over_nu_from_cv": cv_fit["exponent"],
                "alpha_over_nu_r2": cv_fit["r2"],
                "alpha_over_nu_n": cv_fit["n"],
                "nu_fixed": chi_shift["nu_fixed"],
                "Tc_from_chi_shift": chi_shift["tc_infinite"],
                "lambda_chi_shift": chi_shift["lambda"],
                "chi_shift_r2": chi_shift["r2"],
                "Tc_from_cv_shift": cv_shift["tc_infinite"],
                "lambda_cv_shift": cv_shift["lambda"],
                "cv_shift_r2": cv_shift["r2"],
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute finite-size thermodynamic scaling from generated Ising datasets."
    )
    source = parser.add_argument_group("input")
    source.add_argument("--data_root", type=Path, default=None, help="Root with generated 2d/ and 3d/ datasets.")
    source.add_argument("--files", type=Path, nargs="*", default=[], help="Specific .npz dataset files.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for CSV/JSON results.")
    parser.add_argument("--target_mode", choices=["chi", "cv", "guess"], default="chi")
    parser.add_argument("--peak_refine", choices=["none", "quadratic"], default="quadratic")
    parser.add_argument(
        "--nu",
        type=float,
        default=None,
        help="Optional fixed nu for the leading shift fit T*(L)=Tc+lambda L^(-1/nu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_root is None and not args.files:
        raise SystemExit("Provide --data_root and/or --files")

    peak_refine = "none" if args.peak_refine == "none" else "quadratic"
    records = collect_records(args.data_root, args.files, target_mode=args.target_mode)
    if not records:
        raise SystemExit("No dataset records were found")

    rows = [per_record_row(record, peak_refine=peak_refine) for record in records]
    summary = family_summary(rows, nu=args.nu)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "thermal_per_size.csv", rows)
    write_csv(args.output_dir / "thermal_family_summary.csv", summary)
    write_json(
        args.output_dir / "thermal_scaling.json",
        {
            "config": {
                "data_root": str(args.data_root) if args.data_root else None,
                "files": [str(path) for path in args.files],
                "target_mode": args.target_mode,
                "peak_refine": args.peak_refine,
                "nu": args.nu,
            },
            "per_size": rows,
            "family_summary": summary,
        },
    )

    print(f"[thermal-scaling] records: {len(rows)}")
    print(f"[thermal-scaling] families: {len(summary)}")
    print(f"[thermal-scaling] output: {args.output_dir}")


if __name__ == "__main__":
    main()
