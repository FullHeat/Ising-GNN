from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


def _edges_to_adjacency(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    if edges.size:
        adjacency[edges[:, 0], edges[:, 1]] = 1.0
        adjacency[edges[:, 1], edges[:, 0]] = 1.0
    return adjacency


@dataclass(frozen=True)
class SpinGraph:
    family: str
    cells: tuple[int, ...]
    positions: np.ndarray
    edges: np.ndarray
    adjacency: np.ndarray
    dim: int
    shape_hint: tuple[int, ...] | None = None
    geometry_meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.positions.shape[0])

    @property
    def label(self) -> str:
        return f"{self.family}_{'x'.join(str(v) for v in self.cells)}"

    def summary(self) -> dict:
        degrees = self.adjacency.sum(axis=1).astype(np.int32)
        return {
            "family": self.family,
            "cells": list(self.cells),
            "dim": int(self.dim),
            "n_nodes": self.n_nodes,
            "n_edges": int(self.edges.shape[0]),
            "degree_min": int(degrees.min()) if degrees.size else 0,
            "degree_max": int(degrees.max()) if degrees.size else 0,
            "degree_mean": float(degrees.mean()) if degrees.size else 0.0,
            "shape_hint": None if self.shape_hint is None else list(self.shape_hint),
            "geometry_meta": self.geometry_meta,
        }


def build_square_graph(cells: tuple[int, int]) -> SpinGraph:
    lx, ly = (int(cells[0]), int(cells[1]))

    def idx(x: int, y: int) -> int:
        return x + lx * y

    positions = np.array([(x, y) for y in range(ly) for x in range(lx)], dtype=np.float32)
    edges = set()
    for y in range(ly):
        for x in range(lx):
            u = idx(x, y)
            edges.add(tuple(sorted((u, idx((x + 1) % lx, y)))))
            edges.add(tuple(sorted((u, idx(x, (y + 1) % ly)))))
    edge_arr = np.array(sorted(edges), dtype=np.int32)
    return SpinGraph(
        family="square",
        cells=(lx, ly),
        positions=positions,
        edges=edge_arr,
        adjacency=_edges_to_adjacency(lx * ly, edge_arr),
        dim=2,
        shape_hint=(lx, ly),
    )


def build_triangular_graph(cells: tuple[int, int]) -> SpinGraph:
    lx, ly = (int(cells[0]), int(cells[1]))
    n_nodes = lx * ly

    def idx(x: int, y: int) -> int:
        return (x % lx) + lx * (y % ly)

    positions = []
    edges = set()
    for y in range(ly):
        even = (y % 2) == 0
        for x in range(lx):
            positions.append((x + 0.5 * (y % 2), (math.sqrt(3.0) / 2.0) * y))
            u = idx(x, y)
            nbrs = [
                idx(x + 1, y),
                idx(x - 1, y),
                idx(x, y + 1),
                idx(x, y - 1),
                idx(x - 1, y + 1) if even else idx(x + 1, y + 1),
                idx(x - 1, y - 1) if even else idx(x + 1, y - 1),
            ]
            for v in nbrs:
                edges.add(tuple(sorted((u, v))))
    edge_arr = np.array(sorted(edges), dtype=np.int32)
    return SpinGraph(
        family="triangular",
        cells=(lx, ly),
        positions=np.array(positions, dtype=np.float32),
        edges=edge_arr,
        adjacency=_edges_to_adjacency(n_nodes, edge_arr),
        dim=2,
        shape_hint=(lx, ly),
    )


def build_honeycomb_graph(cells: tuple[int, int]) -> SpinGraph:
    lx, ly = (int(cells[0]), int(cells[1]))

    def vid(r: int, c: int, sub: int) -> int:
        r %= ly
        c %= lx
        return sub + 2 * (c + lx * r)

    positions = np.empty((2 * lx * ly, 2), dtype=np.float32)
    edges = set()
    sqrt3 = math.sqrt(3.0)
    for r in range(ly):
        for c in range(lx):
            a = vid(r, c, 0)
            b0 = vid(r, c, 1)
            b1 = vid(r, c - 1, 1)
            b2 = vid(r - 1, c, 1)
            positions[a] = (1.5 * c, sqrt3 * r)
            positions[b0] = (1.5 * c + 0.5, sqrt3 * r + 0.5 * sqrt3)
            for b in (b0, b1, b2):
                edges.add(tuple(sorted((a, b))))
    edge_arr = np.array(sorted(edges), dtype=np.int32)
    return SpinGraph(
        family="honeycomb",
        cells=(lx, ly),
        positions=positions,
        edges=edge_arr,
        adjacency=_edges_to_adjacency(2 * lx * ly, edge_arr),
        dim=2,
        shape_hint=(lx, ly, 2),
    )


APAMEA_BASE_PARTS = [
    {"x": 0.5, "y": 0.0}, {"x": 0.0, "y": 0.5}, {"x": 2.0, "y": 0.5},
    {"x": 3.5, "y": 0.0}, {"x": 3.0, "y": 0.5}, {"x": 0.5, "y": 1.0},
    {"x": 1.5, "y": 1.0}, {"x": 1.0, "y": 1.5}, {"x": 2.5, "y": 1.0},
    {"x": 3.0, "y": 1.5}, {"x": 0.5, "y": 2.0}, {"x": 1.0, "y": 2.5},
    {"x": 3.5, "y": 2.0}, {"x": 3.0, "y": 2.5}, {"x": 0.0, "y": 3.5},
    {"x": 1.5, "y": 3.0}, {"x": 1.0, "y": 3.5}, {"x": 2.5, "y": 3.0},
    {"x": 2.0, "y": 3.5}, {"x": 3.5, "y": 3.0},
]


def tile_apamea(nx: int, ny: int) -> tuple[np.ndarray, tuple[float, float]]:
    xs = np.array([part["x"] for part in APAMEA_BASE_PARTS], dtype=np.float64)
    ys = np.array([part["y"] for part in APAMEA_BASE_PARTS], dtype=np.float64)
    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()
    ux = np.unique(xs)
    uy = np.unique(ys)
    gap_x = float(np.min(np.diff(ux))) if ux.size > 1 else 1.0
    gap_y = float(np.min(np.diff(uy))) if uy.size > 1 else 1.0
    off_x = (max_x - min_x) + gap_x
    off_y = (max_y - min_y) + gap_y

    pos = []
    for y in range(ny):
        for x in range(nx):
            dx = x * off_x
            dy = y * off_y
            for part in APAMEA_BASE_PARTS:
                pos.append((part["x"] + dx, part["y"] + dy))
    return np.array(pos, dtype=np.float64), (nx * off_x, ny * off_y)


def build_apamea_graph(cells: tuple[int, int], rel_tol: float = 0.07) -> SpinGraph:
    nx, ny = (int(cells[0]), int(cells[1]))
    positions, box = tile_apamea(nx, ny)
    n_nodes = positions.shape[0]
    lx_box, ly_box = box

    def pbc_delta(a: np.ndarray, b: np.ndarray, period: float) -> np.ndarray:
        delta = a - b
        delta -= np.round(delta / period) * period
        return delta

    nearest_sq = np.empty((n_nodes,), dtype=np.float64)
    for idx in range(n_nodes):
        dx = pbc_delta(positions[idx, 0], positions[:, 0], lx_box)
        dy = pbc_delta(positions[idx, 1], positions[:, 1], ly_box)
        dist_sq = dx * dx + dy * dy
        dist_sq[idx] = np.inf
        nearest_sq[idx] = float(np.min(dist_sq))
    d0 = float(np.sqrt(np.median(nearest_sq)))
    lo = d0 * (1.0 - rel_tol)
    hi = d0 * (1.0 + rel_tol)

    edges = set()
    for idx in range(n_nodes):
        dx = pbc_delta(positions[idx, 0], positions[:, 0], lx_box)
        dy = pbc_delta(positions[idx, 1], positions[:, 1], ly_box)
        dist = np.sqrt(dx * dx + dy * dy)
        nbrs = np.where((dist >= lo) & (dist <= hi))[0]
        for jdx in nbrs:
            if jdx == idx:
                continue
            edges.add(tuple(sorted((idx, int(jdx)))))
    edge_arr = np.array(sorted(edges), dtype=np.int32)
    return SpinGraph(
        family="apamea",
        cells=(nx, ny),
        positions=positions.astype(np.float32),
        edges=edge_arr,
        adjacency=_edges_to_adjacency(n_nodes, edge_arr),
        dim=2,
        shape_hint=(nx, ny, len(APAMEA_BASE_PARTS)),
        geometry_meta={"rel_tol": float(rel_tol), "unit_cell_sites": len(APAMEA_BASE_PARTS)},
    )


def build_spin_graph(family: str, cells: tuple[int, ...], rel_tol: float = 0.07) -> SpinGraph:
    family_key = family.strip().lower().replace("-", "_").replace(" ", "_")
    if family_key == "square":
        return build_square_graph((int(cells[0]), int(cells[1])))
    if family_key == "triangular":
        return build_triangular_graph((int(cells[0]), int(cells[1])))
    if family_key == "honeycomb":
        return build_honeycomb_graph((int(cells[0]), int(cells[1])))
    if family_key == "apamea":
        return build_apamea_graph((int(cells[0]), int(cells[1])), rel_tol=rel_tol)
    raise ValueError(f"Unsupported 2D family: {family}")
