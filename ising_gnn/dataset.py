from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LatticeGraph:
    label: str
    family: str
    domain: str
    edges: np.ndarray
    positions: np.ndarray
    box_lengths: np.ndarray | None = None
    edge_vector_dims: int = 3

    @property
    def n_nodes(self) -> int:
        return int(self.positions.shape[0])

    @property
    def adjacency(self) -> np.ndarray:
        out = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float32)
        if self.edges.size:
            out[self.edges[:, 0], self.edges[:, 1]] = 1.0
            out[self.edges[:, 1], self.edges[:, 0]] = 1.0
        return out


@dataclass(frozen=True)
class DatasetRecord:
    label: str
    family: str
    domain: str
    size_key: tuple[int, ...]
    npz_path: Path
    json_path: Path
    lattice: LatticeGraph
    temps: np.ndarray
    x_shape: tuple[int, int, int]
    E: np.ndarray
    M: np.ndarray
    thermo: dict[str, np.ndarray]
    tc_ref: float
    tc_source: str
    meta: dict

    @property
    def n_temperatures(self) -> int:
        return int(self.temps.shape[0])

    @property
    def saved_per_temperature(self) -> int:
        return int(self.x_shape[1])


def dataset_label_from_path(path: Path) -> str:
    name = path.name
    if "_ising_" in name:
        return name.split("_ising_")[0]
    return path.stem


def parse_size_key(label: str) -> tuple[int, ...]:
    tail = label.split("_")[-1]
    return tuple(int(part) for part in tail.split("x"))


def primary_meta(meta: dict) -> dict:
    if "graph" in meta:
        return meta["graph"]
    if "lattice" in meta:
        return meta["lattice"]
    raise KeyError("Expected either 'graph' or 'lattice' in dataset metadata")


def dataset_family(meta: dict) -> str:
    base = primary_meta(meta)
    return str(base.get("family") or base.get("name"))


def dataset_domain(meta: dict) -> str:
    return "2d" if "graph" in meta else "3d"


def _box_lengths_from_meta(meta: dict) -> np.ndarray | None:
    base = primary_meta(meta)
    cells = base.get("cells")
    if cells is None:
        return None
    cells_arr = np.asarray(cells, dtype=np.float32).reshape(-1)
    if cells_arr.size == 2:
        return np.array([cells_arr[0], cells_arr[1], 0.0], dtype=np.float32)
    if cells_arr.size == 3:
        return cells_arr.astype(np.float32, copy=False)
    return None


def thermodynamic_curves_from_grouped_arrays(
    temps: np.ndarray,
    E: np.ndarray,
    M: np.ndarray,
    n_nodes: int,
) -> dict[str, np.ndarray]:
    temps = np.asarray(temps, dtype=np.float64)
    energies = np.asarray(E, dtype=np.float64)
    mags = np.asarray(M, dtype=np.float64)
    n_nodes = int(n_nodes)

    e_mean = energies.mean(axis=1)
    m_abs = np.abs(mags).mean(axis=1)
    m2 = (mags ** 2).mean(axis=1)
    m4 = (mags ** 4).mean(axis=1)
    chi = n_nodes * (m2 - m_abs ** 2) / np.maximum(temps, 1e-12)
    cv = n_nodes * ((energies ** 2).mean(axis=1) - e_mean ** 2) / np.maximum(temps ** 2, 1e-12)
    binder = 1.0 - m4 / (3.0 * np.maximum(m2, 1e-12) ** 2)

    return {
        "T": temps.astype(np.float32, copy=False),
        "e_mean": e_mean.astype(np.float32, copy=False),
        "m_abs": m_abs.astype(np.float32, copy=False),
        "chi": chi.astype(np.float32, copy=False),
        "cv": cv.astype(np.float32, copy=False),
        "binder": binder.astype(np.float32, copy=False),
    }


def estimate_tc_from_curve(curves: dict[str, np.ndarray], key: str = "chi") -> float:
    values = np.asarray(curves[key], dtype=np.float64)
    temps = np.asarray(curves["T"], dtype=np.float64)
    return float(temps[int(np.argmax(values))])


def load_dataset(npz_path: str | Path, target_mode: str = "chi") -> DatasetRecord:
    npz_path = Path(npz_path)
    json_path = npz_path.with_suffix(".json")
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    label = dataset_label_from_path(npz_path)
    family = dataset_family(meta)
    domain = dataset_domain(meta)
    with np.load(npz_path) as data:
        temps = np.asarray(data["temps"], dtype=np.float32)
        E = np.asarray(data["E"], dtype=np.float32)
        M = np.asarray(data["M"], dtype=np.float32)
        edges = np.asarray(data["edge_index"], dtype=np.int32)
        positions = np.asarray(data["positions"], dtype=np.float32)

    lattice = LatticeGraph(
        label=label,
        family=family,
        domain=domain,
        edges=edges,
        positions=positions,
        box_lengths=_box_lengths_from_meta(meta) if domain == "3d" else None,
        edge_vector_dims=2 if domain == "2d" else 3,
    )
    thermo = thermodynamic_curves_from_grouped_arrays(temps, E, M, n_nodes=lattice.n_nodes)
    target_mode = str(target_mode).strip().lower()
    if target_mode == "chi":
        tc_ref = estimate_tc_from_curve(thermo, key="chi")
        tc_source = "chi_peak"
    elif target_mode == "cv":
        tc_ref = estimate_tc_from_curve(thermo, key="cv")
        tc_source = "cv_peak"
    elif target_mode == "guess":
        tc_ref = float(meta.get("tc_guess"))
        tc_source = "tc_guess"
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    return DatasetRecord(
        label=label,
        family=family,
        domain=domain,
        size_key=parse_size_key(label),
        npz_path=npz_path,
        json_path=json_path,
        lattice=lattice,
        temps=temps,
        x_shape=(int(temps.shape[0]), int(E.shape[1]), int(lattice.n_nodes)),
        E=E,
        M=M,
        thermo=thermo,
        tc_ref=float(tc_ref),
        tc_source=tc_source,
        meta=meta,
    )


def discover_datasets(data_root: str | Path, target_mode: str = "chi") -> list[DatasetRecord]:
    data_root = Path(data_root)
    records = [load_dataset(path, target_mode=target_mode) for path in sorted(data_root.rglob("*.npz"))]
    return sorted(records, key=lambda record: (record.domain, record.family, record.size_key))


def _positions_to_xyz(positions: np.ndarray) -> np.ndarray:
    xyz = np.asarray(positions, dtype=np.float32)
    if xyz.ndim != 2:
        raise ValueError(f"Expected positions with shape (N, D), got {xyz.shape}")
    if xyz.shape[1] >= 3:
        return xyz[:, :3].astype(np.float32, copy=False)
    pad = np.zeros((xyz.shape[0], 3 - xyz.shape[1]), dtype=np.float32)
    return np.concatenate([xyz, pad], axis=1)


def _box_lengths_to_xyz(box_lengths: np.ndarray | None) -> np.ndarray | None:
    if box_lengths is None:
        return None
    arr = np.asarray(box_lengths, dtype=np.float32).reshape(-1)
    if arr.size >= 3:
        return arr[:3].astype(np.float32, copy=False)
    pad = np.zeros((3 - arr.size,), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)


def build_directed_edge_data(lattice: LatticeGraph) -> tuple[np.ndarray, np.ndarray]:
    base_edges = np.asarray(lattice.edges, dtype=np.int32).reshape(-1, 2)
    if base_edges.size == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 4), dtype=np.float32)

    positions = _positions_to_xyz(lattice.positions)
    src = base_edges[:, 0]
    dst = base_edges[:, 1]
    delta = positions[dst] - positions[src]
    box_lengths = _box_lengths_to_xyz(lattice.box_lengths)
    if box_lengths is not None:
        valid = box_lengths > 0.0
        if np.any(valid):
            delta[:, valid] -= np.round(delta[:, valid] / box_lengths[valid]) * box_lengths[valid]

    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    safe_dist = np.maximum(dist, 1e-6)
    direction = delta / safe_dist

    forward_attr = np.concatenate([direction, dist], axis=1).astype(np.float32, copy=False)
    reverse_attr = np.concatenate([-direction, dist], axis=1).astype(np.float32, copy=False)
    directed_edges = np.concatenate([base_edges, base_edges[:, ::-1]], axis=0).astype(np.int32, copy=False)
    directed_attr = np.concatenate([forward_attr, reverse_attr], axis=0).astype(np.float32, copy=False)
    return directed_edges, directed_attr


def build_sparse_graph_batch(
    graphs: list[tuple[np.ndarray, LatticeGraph]],
    labels: np.ndarray | None = None,
    edge_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict | tuple[dict, np.ndarray]:
    if not graphs:
        raise ValueError("No graphs provided for sparse batch")

    node_features = []
    edge_blocks = []
    edge_attr_blocks = []
    graph_index = []
    node_offset = 0
    for graph_id, (spins, lattice) in enumerate(graphs):
        x = np.asarray(spins, dtype=np.float32).reshape(-1, 1)
        node_count = int(x.shape[0])
        key = lattice.label
        if edge_cache is not None and key in edge_cache:
            edges, edge_attr = edge_cache[key]
        else:
            edges, edge_attr = build_directed_edge_data(lattice)
            if edge_cache is not None:
                edge_cache[key] = (edges, edge_attr)
        node_features.append(x)
        if edges.size:
            edge_blocks.append(edges + node_offset)
            edge_attr_blocks.append(edge_attr)
        graph_index.append(np.full((node_count,), graph_id, dtype=np.int32))
        node_offset += node_count

    inputs = {
        "node_features": np.concatenate(node_features, axis=0),
        "edge_index": np.concatenate(edge_blocks, axis=0) if edge_blocks else np.zeros((0, 2), dtype=np.int32),
        "edge_attr": np.concatenate(edge_attr_blocks, axis=0) if edge_attr_blocks else np.zeros((0, 4), dtype=np.float32),
        "graph_index": np.concatenate(graph_index, axis=0),
        "graph_count": np.array([len(graphs)], dtype=np.int32),
    }
    if labels is None:
        return inputs
    return inputs, np.asarray(labels, dtype=np.int32)


def load_record_spins(record: DatasetRecord) -> np.ndarray:
    with np.load(record.npz_path) as data:
        return np.asarray(data["X"], dtype=np.int8)


class RecordCache:
    def __init__(self, max_records: int = 1):
        self.max_records = max(1, int(max_records))
        self._cache: dict[str, np.ndarray] = {}
        self._order: list[str] = []

    def get(self, record: DatasetRecord) -> np.ndarray:
        key = record.label
        if key in self._cache:
            self._order.remove(key)
            self._order.append(key)
            return self._cache[key]
        X = load_record_spins(record)
        self._cache[key] = X
        self._order.append(key)
        while len(self._order) > self.max_records:
            old_key = self._order.pop(0)
            self._cache.pop(old_key, None)
        return X


def dataset_records_table(records: list[DatasetRecord]) -> list[dict]:
    rows = []
    for record in records:
        rows.append(
            {
                "domain": record.domain,
                "family": record.family,
                "label": record.label,
                "size_key": "x".join(str(v) for v in record.size_key),
                "n_nodes": record.lattice.n_nodes,
                "n_edges": int(record.lattice.edges.shape[0]),
                "n_temperatures": record.n_temperatures,
                "saved_per_temperature": record.saved_per_temperature,
                "tc_ref": float(record.tc_ref),
                "tc_source": record.tc_source,
                "tc_guess": None if record.meta.get("tc_guess") is None else float(record.meta["tc_guess"]),
            }
        )
    return rows


def effective_bag_size_for_record(
    record: DatasetRecord,
    batch_size: int,
    n_temperatures: int,
    bag_size: int,
    max_nodes_per_batch: int | None,
    max_directed_edges_per_batch: int | None = None,
) -> int:
    bounded = int(bag_size)
    if max_nodes_per_batch is not None:
        denom_nodes = max(1, int(batch_size) * int(n_temperatures) * int(record.lattice.n_nodes))
        bounded = min(bounded, int(max_nodes_per_batch) // denom_nodes)
    if max_directed_edges_per_batch is not None:
        directed_edges = max(1, 2 * int(record.lattice.edges.shape[0]))
        denom_edges = max(1, int(batch_size) * int(n_temperatures) * directed_edges)
        bounded = min(bounded, int(max_directed_edges_per_batch) // denom_edges)
    return max(1, int(bounded))

