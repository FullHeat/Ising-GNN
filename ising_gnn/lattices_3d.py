from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np


LATTICE_ALIASES = {
    "sc": "simple_cubic",
    "simple_cubic": "simple_cubic",
    "simple-cubic": "simple_cubic",
    "simple cubic": "simple_cubic",
    "bcc": "bcc",
    "fcc": "fcc",
}


LATTICE_BASES = {
    "simple_cubic": np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
    "bcc": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64),
    "fcc": np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    ),
}


@dataclass(frozen=True)
class Lattice3D:
    name: str
    cells: tuple[int, int, int]
    positions: np.ndarray
    edges: np.ndarray
    adjacency: np.ndarray
    voxel_coords: np.ndarray
    voxel_shape: tuple[int, int, int]
    voxel_scale: int
    nearest_distance: float

    @property
    def n_nodes(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def degrees(self) -> np.ndarray:
        return self.adjacency.sum(axis=1).astype(np.int32)

    @property
    def label(self) -> str:
        lx, ly, lz = self.cells
        return f"{self.name}_{lx}x{ly}x{lz}"

    def summary(self) -> dict:
        degrees = self.degrees
        return {
            "name": self.name,
            "cells": self.cells,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "degree_min": int(degrees.min()) if degrees.size else 0,
            "degree_max": int(degrees.max()) if degrees.size else 0,
            "degree_mean": float(degrees.mean()) if degrees.size else 0.0,
            "voxel_shape": self.voxel_shape,
            "voxel_scale": int(self.voxel_scale),
            "nearest_distance": float(self.nearest_distance),
        }


def canonical_lattice_name(name: str) -> str:
    key = name.strip().lower().replace("_", " ").replace("-", " ")
    key = " ".join(key.split())
    mapped = LATTICE_ALIASES.get(key.replace(" ", "_")) or LATTICE_ALIASES.get(key)
    if mapped is None:
        raise ValueError(f"Unsupported 3D lattice: {name}")
    return mapped


def basis_points(name: str) -> np.ndarray:
    return LATTICE_BASES[canonical_lattice_name(name)].copy()


def lattice_key(name: str, cells: tuple[int, int, int]) -> str:
    lx, ly, lz = cells
    return f"{canonical_lattice_name(name)}__{lx}x{ly}x{lz}"


def pbc_delta(coord: np.ndarray, ref: np.ndarray, period: float) -> np.ndarray:
    delta = coord - ref
    delta -= np.round(delta / period) * period
    return delta


def _positions_from_cells(name: str, cells: tuple[int, int, int]) -> np.ndarray:
    base = basis_points(name)
    lx, ly, lz = cells
    pos = []
    for iz in range(lz):
        for iy in range(ly):
            for ix in range(lx):
                cell = np.array([ix, iy, iz], dtype=np.float64)
                pos.append(base + cell)
    return np.concatenate(pos, axis=0)


def _nearest_neighbor_graph(
    positions: np.ndarray,
    periods: tuple[float, float, float],
    rel_tol: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_nodes = int(positions.shape[0])
    nearest_sq = np.empty((n_nodes,), dtype=np.float64)
    px, py, pz = periods
    for idx in range(n_nodes):
        dx = pbc_delta(positions[idx, 0], positions[:, 0], px)
        dy = pbc_delta(positions[idx, 1], positions[:, 1], py)
        dz = pbc_delta(positions[idx, 2], positions[:, 2], pz)
        dist_sq = dx * dx + dy * dy + dz * dz
        dist_sq[idx] = np.inf
        nearest_sq[idx] = float(np.min(dist_sq))

    nearest = float(np.sqrt(np.median(nearest_sq)))
    lo = nearest * (1.0 - rel_tol)
    hi = nearest * (1.0 + rel_tol)

    edges: list[tuple[int, int]] = []
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for idx in range(n_nodes):
        dx = pbc_delta(positions[idx, 0], positions[:, 0], px)
        dy = pbc_delta(positions[idx, 1], positions[:, 1], py)
        dz = pbc_delta(positions[idx, 2], positions[:, 2], pz)
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        nn = np.where((dist >= lo) & (dist <= hi))[0]
        nn = nn[nn != idx]
        for jdx in nn:
            if jdx <= idx:
                continue
            edges.append((idx, int(jdx)))
            adjacency[idx, jdx] = 1.0
            adjacency[jdx, idx] = 1.0

    edge_arr = np.array(edges, dtype=np.int32)
    return edge_arr, adjacency, nearest


def _minimal_integer_voxel_scale(positions: np.ndarray) -> int:
    if np.allclose(positions, np.rint(positions)):
        return 1
    if np.allclose(2.0 * positions, np.rint(2.0 * positions)):
        return 2
    raise ValueError("Unsupported lattice positions for integer voxel embedding")


def _voxel_coordinates(positions: np.ndarray, cells: tuple[int, int, int]) -> tuple[np.ndarray, tuple[int, int, int], int]:
    scale = _minimal_integer_voxel_scale(positions)
    coords = np.rint(scale * positions).astype(np.int32)
    lx, ly, lz = cells
    target = (scale * lx, scale * ly, scale * lz)
    mins = coords.min(axis=0)
    if np.any(mins < 0):
        raise ValueError("Negative voxel coordinates are not supported")
    if np.any(coords.max(axis=0) >= np.array(target)):
        target = tuple(int(v) + 1 for v in coords.max(axis=0))
    return coords, target, scale


def _validate_regular_graph(name: str, adjacency: np.ndarray):
    degrees = adjacency.sum(axis=1).astype(np.int32)
    expected = {
        "simple_cubic": 6,
        "bcc": 8,
        "fcc": 12,
    }[name]
    if not np.all(degrees == expected):
        raise ValueError(
            f"{name}: expected degree {expected}, got range [{degrees.min()}, {degrees.max()}]"
        )


@lru_cache(maxsize=64)
def build_lattice(name: str, cells: tuple[int, int, int], rel_tol: float = 0.06) -> Lattice3D:
    canonical = canonical_lattice_name(name)
    lx, ly, lz = (int(cells[0]), int(cells[1]), int(cells[2]))
    if min(lx, ly, lz) <= 0:
        raise ValueError(f"Invalid lattice cells: {cells}")

    positions = _positions_from_cells(canonical, (lx, ly, lz))
    edges, adjacency, nearest = _nearest_neighbor_graph(positions, (float(lx), float(ly), float(lz)), rel_tol=rel_tol)
    _validate_regular_graph(canonical, adjacency)
    voxel_coords, voxel_shape, voxel_scale = _voxel_coordinates(positions, (lx, ly, lz))

    return Lattice3D(
        name=canonical,
        cells=(lx, ly, lz),
        positions=positions,
        edges=edges,
        adjacency=adjacency,
        voxel_coords=voxel_coords,
        voxel_shape=voxel_shape,
        voxel_scale=voxel_scale,
        nearest_distance=nearest,
    )


def build_lattices(specs: Iterable[tuple[str, tuple[int, int, int]]], rel_tol: float = 0.06) -> dict[str, Lattice3D]:
    registry = {}
    for name, cells in specs:
        lattice = build_lattice(name, cells, rel_tol=rel_tol)
        registry[lattice.label] = lattice
    return registry


def save_lattice_metadata(path: str | Path, lattice: Lattice3D):
    import json

    payload = lattice.summary()
    payload["label"] = lattice.label
    payload["voxel_coords_shape"] = list(lattice.voxel_coords.shape)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
