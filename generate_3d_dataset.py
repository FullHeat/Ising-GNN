#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from ising_gnn.dataset_io import save_dataset
from ising_gnn.sampling import generate_grouped_sw_samples
from ising_gnn.temperature_grid import available_profiles, build_temperature_grid_from_profile
from ising_gnn.lattices_3d import build_lattice, canonical_lattice_name


def build_T_list(T_min: float, T_max: float, T_step: float | None, n_T: int | None) -> np.ndarray:
    if T_step is not None:
        n_steps = int(math.floor((T_max - T_min) / T_step + 0.5)) + 1
        return np.array([T_min + idx * T_step for idx in range(n_steps)], dtype=np.float32)
    if n_T is not None:
        return np.linspace(T_min, T_max, int(n_T), dtype=np.float32)
    raise ValueError("Either T_step or n_T must be provided")


def parse_sizes(spec: str) -> list[tuple[int, int, int]]:
    sizes = []
    for chunk in spec.split(","):
        chunk = chunk.strip().lower()
        if not chunk:
            continue
        parts = chunk.split("x")
        if len(parts) != 3:
            raise ValueError(f"Invalid 3D size specification: {chunk}")
        sizes.append(tuple(int(part) for part in parts))
    if not sizes:
        raise ValueError("No valid sizes were provided")
    return sizes


def _lattice_seed(lattice_name: str, cells: tuple[int, int, int], base_seed: int) -> int:
    offsets = {
        "simple_cubic": 11_000_000,
        "bcc": 22_000_000,
        "fcc": 33_000_000,
    }
    lx, ly, lz = cells
    return int(base_seed) + offsets[lattice_name] + lx * 10_000 + ly * 100 + lz


def _estimate_payload_mb(n_temps: int, n_samples: int, n_nodes: int, n_edges: int) -> float:
    data_bytes = n_temps * n_samples * n_nodes  # X int8
    data_bytes += n_temps * n_samples * 4 * 2   # E and M
    data_bytes += n_temps * 4                   # temps
    data_bytes += n_edges * 2 * 4               # edge_index
    data_bytes += n_nodes * 3 * 4               # positions
    return data_bytes / (1024.0 ** 2)


def main():
    parser = argparse.ArgumentParser(description="SW dataset generator for 3D Ising lattices.")
    parser.add_argument("--lattice", type=str, required=True, help="simple_cubic | bcc | fcc")
    parser.add_argument("--sizes", type=str, required=True, help="Comma-separated sizes, e.g. 6x6x6,8x8x8")
    parser.add_argument("--grid_profile", type=str, default=None, help=f"One of: {', '.join(available_profiles())}")
    parser.add_argument("--T_min", type=float, default=None)
    parser.add_argument("--T_max", type=float, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--T_step", type=float)
    group.add_argument("--n_T", type=int)
    parser.add_argument("--n_samples", type=int, default=2048)
    parser.add_argument("--n_chains", type=int, default=64)
    parser.add_argument("--samples_per_chain", type=int, default=32)
    parser.add_argument("--warmup_once", type=int, default=2500)
    parser.add_argument("--thin_low", type=int, default=6)
    parser.add_argument("--thin_high", type=int, default=20)
    parser.add_argument("--tc_guess", type=float, default=None)
    parser.add_argument("--tc_window", type=float, default=0.35)
    parser.add_argument("--rel_tol", type=float, default=0.06)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data/ising/3d")
    parser.add_argument("--out_tag", type=str, default="ising")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_numba", action="store_true")
    parser.add_argument("--no_warmup", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()

    lattice_name = canonical_lattice_name(args.lattice)
    sizes = parse_sizes(args.sizes)
    total_per_temperature = int(args.n_chains * args.samples_per_chain)
    if total_per_temperature != int(args.n_samples):
        parser.error(
            f"n_chains*samples_per_chain must equal n_samples, got {total_per_temperature} != {int(args.n_samples)}"
        )

    profile_meta = {}
    if args.grid_profile is not None:
        temps, profile_meta = build_temperature_grid_from_profile(args.grid_profile)
        if profile_meta.get("family") != lattice_name:
            parser.error(f"Grid profile {args.grid_profile} is for {profile_meta.get('family')}, not {lattice_name}")
    else:
        if args.T_min is None or args.T_max is None or (args.T_step is None and args.n_T is None):
            parser.error("Either grid_profile or T_min/T_max with T_step|n_T must be provided")
        temps = build_T_list(args.T_min, args.T_max, args.T_step, args.n_T)

    tc_guess = args.tc_guess
    if tc_guess is None and profile_meta.get("tc_guess") is not None:
        tc_guess = float(profile_meta["tc_guess"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] lattice={lattice_name} sizes={sizes}")
    print(f"[info] temperatures: {len(temps)} points from {float(temps.min()):.3f} to {float(temps.max()):.3f}")
    print(f"[info] saved_per_temperature={args.n_samples} ({args.n_chains} chains x {args.samples_per_chain} samples)")

    for size in sizes:
        lattice = build_lattice(lattice_name, size, rel_tol=args.rel_tol)
        est_mb = _estimate_payload_mb(len(temps), args.n_samples, lattice.n_nodes, lattice.n_edges)
        print(
            f"[info] building {lattice.label}: n_nodes={lattice.n_nodes}, n_edges={lattice.n_edges}, "
            f"estimated_payload≈{est_mb:.1f} MB",
            flush=True,
        )
        if args.dry_run:
            continue
        result = generate_grouped_sw_samples(
            graph=lattice,
            temperatures=temps,
            n_chains=args.n_chains,
            samples_per_chain=args.samples_per_chain,
            warmup_once=args.warmup_once,
            thin_low=args.thin_low,
            thin_high=args.thin_high,
            tc_guess=tc_guess,
            tc_window=args.tc_window,
            n_jobs=args.n_jobs,
            seed=_lattice_seed(lattice_name, size, args.seed),
            use_numba=False if args.no_numba else None,
            warmup_numba=not args.no_warmup,
            show_progress=not args.no_progress,
        )
        meta = {
            "lattice": lattice.summary(),
            "temperature_profile": profile_meta if profile_meta else None,
            **result.meta,
        }
        npz_path, _ = save_dataset(
            out_dir=out_dir,
            dataset_label=lattice.label,
            temps=result.temps,
            X=result.X,
            E=result.E,
            M=result.M,
            edge_index=lattice.edges,
            positions=lattice.positions,
            meta=meta,
            out_tag=args.out_tag,
        )
        print(f"[saved] {npz_path}")

    if args.dry_run:
        print("[dry-run] no datasets were generated", flush=True)


if __name__ == "__main__":
    main()
