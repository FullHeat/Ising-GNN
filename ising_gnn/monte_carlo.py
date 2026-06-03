from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from ising_gnn.lattices_3d import Lattice3D

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


@dataclass
class ThermoCurves:
    T: np.ndarray
    e_mean: np.ndarray
    m_abs: np.ndarray
    m2_mean: np.ndarray
    chi: np.ndarray
    cv: np.ndarray
    binder: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class LatticeRuntime:
    neighbors_list: tuple[np.ndarray, ...]
    neighbor_table: np.ndarray
    neighbor_counts: np.ndarray


_LATTICE_RUNTIME_CACHE: dict[str, LatticeRuntime] = {}
_NUMBA_WARMUP_DONE: set[str] = set()


def random_spins(n_nodes: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_nodes,))


def energy_per_spin(spins: np.ndarray, edges: np.ndarray) -> float:
    if edges.size == 0:
        return 0.0
    pair_sum = spins[edges[:, 0]] * spins[edges[:, 1]]
    return float(-np.sum(pair_sum) / spins.shape[0])


def magnetization_per_spin(spins: np.ndarray) -> float:
    return float(np.mean(spins))


def _uf_find_py(parent: np.ndarray, node: int) -> int:
    root = int(node)
    while int(parent[root]) != root:
        parent[root] = parent[int(parent[root])]
        root = int(parent[root])
    return root


def _uf_union_py(parent: np.ndarray, sizes: np.ndarray, node_a: int, node_b: int):
    root_a = _uf_find_py(parent, int(node_a))
    root_b = _uf_find_py(parent, int(node_b))
    if root_a == root_b:
        return
    if int(sizes[root_a]) < int(sizes[root_b]):
        root_a, root_b = root_b, root_a
    parent[root_b] = root_a
    sizes[root_a] += sizes[root_b]


def swendsen_wang_sweep(spins: np.ndarray, edges: np.ndarray, beta: float, rng: np.random.Generator) -> int:
    n_nodes = spins.shape[0]
    parent = np.arange(n_nodes, dtype=np.int32)
    sizes = np.ones((n_nodes,), dtype=np.int32)
    p_add = 1.0 - np.exp(-2.0 * beta)

    for edge_idx in range(edges.shape[0]):
        node_a = int(edges[edge_idx, 0])
        node_b = int(edges[edge_idx, 1])
        if int(spins[node_a]) != int(spins[node_b]):
            continue
        if float(rng.random()) < p_add:
            _uf_union_py(parent, sizes, node_a, node_b)

    flip_by_root = np.full((n_nodes,), -1, dtype=np.int8)
    n_clusters = 0
    for node in range(n_nodes):
        root = _uf_find_py(parent, node)
        if int(flip_by_root[root]) < 0:
            flip_by_root[root] = 1 if int(rng.integers(2)) == 1 else 0
            n_clusters += 1
        if int(flip_by_root[root]) == 1:
            spins[node] = -spins[node]
    return n_clusters


def wolff_cluster_flip(spins: np.ndarray, neighbors: list[np.ndarray], beta: float, rng: np.random.Generator) -> int:
    n_nodes = spins.shape[0]
    seed = int(rng.integers(n_nodes))
    seed_spin = int(spins[seed])
    p_add = 1.0 - np.exp(-2.0 * beta)
    in_cluster = np.zeros((n_nodes,), dtype=bool)
    stack = [seed]
    in_cluster[seed] = True
    while stack:
        node = stack.pop()
        for nbr in neighbors[node]:
            nbr = int(nbr)
            if in_cluster[nbr] or int(spins[nbr]) != seed_spin:
                continue
            if float(rng.random()) < p_add:
                in_cluster[nbr] = True
                stack.append(nbr)
    spins[in_cluster] *= -1
    return int(np.sum(in_cluster))


def metropolis_sweep(spins: np.ndarray, adjacency: np.ndarray, beta: float, rng: np.random.Generator):
    local = adjacency @ spins
    for node in rng.permutation(spins.shape[0]):
        delta_e = 2.0 * spins[node] * local[node]
        if delta_e <= 0.0 or float(rng.random()) < np.exp(-beta * delta_e):
            old = spins[node]
            spins[node] = -old
            local += -2 * old * adjacency[:, node]


def _build_lattice_runtime(lattice: Lattice3D) -> LatticeRuntime:
    cache_key = lattice.label
    cached = _LATTICE_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    adjacency = lattice.adjacency > 0.0
    neighbors_list = tuple(np.flatnonzero(adjacency[row]).astype(np.int32) for row in range(lattice.n_nodes))
    neighbor_counts = np.array([nbrs.shape[0] for nbrs in neighbors_list], dtype=np.int32)
    max_degree = int(neighbor_counts.max()) if neighbor_counts.size else 0
    neighbor_table = -np.ones((lattice.n_nodes, max_degree), dtype=np.int32)
    for idx, nbrs in enumerate(neighbors_list):
        neighbor_table[idx, : nbrs.shape[0]] = nbrs

    runtime = LatticeRuntime(
        neighbors_list=neighbors_list,
        neighbor_table=neighbor_table,
        neighbor_counts=neighbor_counts,
    )
    _LATTICE_RUNTIME_CACHE[cache_key] = runtime
    return runtime


def warmup_numba_sampling(
    lattice: Lattice3D,
    algorithm: str = "wolff",
    show_progress: bool = True,
) -> bool:
    if not HAS_NUMBA:
        return False
    if algorithm not in {"wolff", "metropolis", "sw"}:
        raise ValueError(f"Unsupported MC algorithm: {algorithm}")
    if algorithm in _NUMBA_WARMUP_DONE:
        return False

    message = f"Warming up numba kernels ({algorithm}) on {lattice.label}..."
    if show_progress:
        if tqdm is not None:
            tqdm.write(message)
        else:
            print(message)

    run_temperature_sampling(
        lattice=lattice,
        temperature=4.0,
        n_chains=1,
        samples_per_chain=1,
        therm_steps=2,
        thin_steps=1,
        seed=0,
        algorithm=algorithm,
        use_numba=True,
    )
    _NUMBA_WARMUP_DONE.add(algorithm)
    return True


@njit(cache=True, nogil=True)
def _random_spins_numba(n_nodes: int) -> np.ndarray:
    spins = np.empty((n_nodes,), dtype=np.int8)
    for idx in range(n_nodes):
        spins[idx] = 1 if np.random.random() < 0.5 else -1
    return spins


@njit(cache=True, nogil=True)
def _energy_per_spin_numba(spins: np.ndarray, edges: np.ndarray) -> float:
    if edges.size == 0:
        return 0.0
    pair_sum = 0
    for idx in range(edges.shape[0]):
        pair_sum += spins[edges[idx, 0]] * spins[edges[idx, 1]]
    return -pair_sum / spins.shape[0]


@njit(cache=True, nogil=True)
def _magnetization_per_spin_numba(spins: np.ndarray) -> float:
    total = 0
    for idx in range(spins.shape[0]):
        total += spins[idx]
    return total / spins.shape[0]


@njit(cache=True, nogil=True)
def _uf_find_numba(parent: np.ndarray, node: int) -> int:
    root = node
    while parent[root] != root:
        parent[root] = parent[parent[root]]
        root = parent[root]
    return root


@njit(cache=True, nogil=True)
def _uf_union_numba(parent: np.ndarray, sizes: np.ndarray, node_a: int, node_b: int):
    root_a = _uf_find_numba(parent, node_a)
    root_b = _uf_find_numba(parent, node_b)
    if root_a == root_b:
        return
    if sizes[root_a] < sizes[root_b]:
        root_a, root_b = root_b, root_a
    parent[root_b] = root_a
    sizes[root_a] += sizes[root_b]


@njit(cache=True, nogil=True)
def _swendsen_wang_sweep_numba(
    spins: np.ndarray,
    edges: np.ndarray,
    beta: float,
) -> int:
    n_nodes = spins.shape[0]
    parent = np.arange(n_nodes, dtype=np.int32)
    sizes = np.ones((n_nodes,), dtype=np.int32)
    p_add = 1.0 - np.exp(-2.0 * beta)

    for edge_idx in range(edges.shape[0]):
        node_a = edges[edge_idx, 0]
        node_b = edges[edge_idx, 1]
        if spins[node_a] != spins[node_b]:
            continue
        if np.random.random() < p_add:
            _uf_union_numba(parent, sizes, node_a, node_b)

    flip_by_root = np.full((n_nodes,), -1, dtype=np.int8)
    n_clusters = 0
    for node in range(n_nodes):
        root = _uf_find_numba(parent, node)
        if flip_by_root[root] < 0:
            flip_by_root[root] = 1 if np.random.randint(0, 2) == 1 else 0
            n_clusters += 1
        if flip_by_root[root] == 1:
            spins[node] = -spins[node]
    return n_clusters


@njit(cache=True, nogil=True)
def _wolff_cluster_flip_numba(
    spins: np.ndarray,
    neighbor_table: np.ndarray,
    neighbor_counts: np.ndarray,
    beta: float,
) -> int:
    n_nodes = spins.shape[0]
    seed = np.random.randint(0, n_nodes)
    seed_spin = spins[seed]
    p_add = 1.0 - np.exp(-2.0 * beta)
    in_cluster = np.zeros((n_nodes,), dtype=np.uint8)
    stack = np.empty((n_nodes,), dtype=np.int32)
    stack_size = 1
    stack[0] = seed
    in_cluster[seed] = 1

    while stack_size > 0:
        stack_size -= 1
        node = stack[stack_size]
        degree = neighbor_counts[node]
        for nbr_idx in range(degree):
            nbr = neighbor_table[node, nbr_idx]
            if in_cluster[nbr] or spins[nbr] != seed_spin:
                continue
            if np.random.random() < p_add:
                in_cluster[nbr] = 1
                stack[stack_size] = nbr
                stack_size += 1

    cluster_size = 0
    for idx in range(n_nodes):
        if in_cluster[idx]:
            spins[idx] = -spins[idx]
            cluster_size += 1
    return cluster_size


@njit(cache=True, nogil=True)
def _compute_local_field_numba(
    spins: np.ndarray,
    neighbor_table: np.ndarray,
    neighbor_counts: np.ndarray,
) -> np.ndarray:
    local = np.zeros((spins.shape[0],), dtype=np.int32)
    for node in range(spins.shape[0]):
        total = 0
        degree = neighbor_counts[node]
        for nbr_idx in range(degree):
            total += spins[neighbor_table[node, nbr_idx]]
        local[node] = total
    return local


@njit(cache=True, nogil=True)
def _metropolis_sweep_numba(
    spins: np.ndarray,
    neighbor_table: np.ndarray,
    neighbor_counts: np.ndarray,
    beta: float,
):
    n_nodes = spins.shape[0]
    local = _compute_local_field_numba(spins, neighbor_table, neighbor_counts)
    order = np.arange(n_nodes, dtype=np.int32)

    for idx in range(n_nodes - 1, 0, -1):
        swap_idx = np.random.randint(0, idx + 1)
        tmp = order[idx]
        order[idx] = order[swap_idx]
        order[swap_idx] = tmp

    for step in range(n_nodes):
        node = order[step]
        delta_e = 2.0 * spins[node] * local[node]
        if delta_e <= 0.0 or np.random.random() < np.exp(-beta * delta_e):
            old = spins[node]
            spins[node] = -old
            for nbr_idx in range(neighbor_counts[node]):
                nbr = neighbor_table[node, nbr_idx]
                local[nbr] += -2 * old


@njit(cache=True, nogil=True)
def _run_temperature_sampling_numba(
    edges: np.ndarray,
    neighbor_table: np.ndarray,
    neighbor_counts: np.ndarray,
    temperature: float,
    n_chains: int,
    samples_per_chain: int,
    therm_steps: int,
    thin_steps: int,
    seed: int,
    algorithm_code: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    beta = 1.0 / float(temperature)
    n_nodes = neighbor_table.shape[0]
    total = int(n_chains * samples_per_chain)
    X = np.empty((total, n_nodes), dtype=np.int8)
    E = np.empty((total,), dtype=np.float32)
    M = np.empty((total,), dtype=np.float32)
    cursor = 0

    for _ in range(int(n_chains)):
        spins = _random_spins_numba(n_nodes)
        for _ in range(int(therm_steps)):
            if algorithm_code == 0:
                _wolff_cluster_flip_numba(spins, neighbor_table, neighbor_counts, beta)
            elif algorithm_code == 1:
                _metropolis_sweep_numba(spins, neighbor_table, neighbor_counts, beta)
            else:
                _swendsen_wang_sweep_numba(spins, edges, beta)

        for _ in range(int(samples_per_chain)):
            for _ in range(int(thin_steps)):
                if algorithm_code == 0:
                    _wolff_cluster_flip_numba(spins, neighbor_table, neighbor_counts, beta)
                elif algorithm_code == 1:
                    _metropolis_sweep_numba(spins, neighbor_table, neighbor_counts, beta)
                else:
                    _swendsen_wang_sweep_numba(spins, edges, beta)
            X[cursor] = spins
            E[cursor] = _energy_per_spin_numba(spins, edges)
            M[cursor] = _magnetization_per_spin_numba(spins)
            cursor += 1

    return X, E, M


def run_temperature_sampling(
    lattice: Lattice3D,
    temperature: float,
    n_chains: int,
    samples_per_chain: int,
    therm_steps: int,
    thin_steps: int,
    seed: int,
    algorithm: str = "wolff",
    use_numba: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if algorithm not in {"wolff", "metropolis", "sw"}:
        raise ValueError(f"Unsupported MC algorithm: {algorithm}")

    runtime = _build_lattice_runtime(lattice)
    if use_numba is None:
        use_numba = HAS_NUMBA
    if use_numba and HAS_NUMBA:
        algorithm_code = 0 if algorithm == "wolff" else 1 if algorithm == "metropolis" else 2
        return _run_temperature_sampling_numba(
            edges=lattice.edges.astype(np.int32, copy=False),
            neighbor_table=runtime.neighbor_table,
            neighbor_counts=runtime.neighbor_counts,
            temperature=float(temperature),
            n_chains=int(n_chains),
            samples_per_chain=int(samples_per_chain),
            therm_steps=int(therm_steps),
            thin_steps=int(thin_steps),
            seed=int(seed),
            algorithm_code=algorithm_code,
        )

    rng = np.random.default_rng(seed)
    beta = 1.0 / float(temperature)
    n_nodes = lattice.n_nodes
    neighbors = runtime.neighbors_list
    total = int(n_chains * samples_per_chain)
    X = np.empty((total, n_nodes), dtype=np.int8)
    E = np.empty((total,), dtype=np.float32)
    M = np.empty((total,), dtype=np.float32)
    cursor = 0

    for _ in range(int(n_chains)):
        spins = random_spins(n_nodes, rng)
        for _ in range(int(therm_steps)):
            if algorithm == "wolff":
                wolff_cluster_flip(spins, neighbors, beta, rng)
            elif algorithm == "metropolis":
                metropolis_sweep(spins, lattice.adjacency, beta, rng)
            else:
                swendsen_wang_sweep(spins, lattice.edges, beta, rng)

        for _ in range(int(samples_per_chain)):
            for _ in range(int(thin_steps)):
                if algorithm == "wolff":
                    wolff_cluster_flip(spins, neighbors, beta, rng)
                elif algorithm == "metropolis":
                    metropolis_sweep(spins, lattice.adjacency, beta, rng)
                else:
                    swendsen_wang_sweep(spins, lattice.edges, beta, rng)
            X[cursor] = spins
            E[cursor] = energy_per_spin(spins, lattice.edges)
            M[cursor] = magnetization_per_spin(spins)
            cursor += 1

    return X, E, M


def generate_mc_dataset(
    out_dir: str | Path,
    lattice: Lattice3D,
    temperatures: np.ndarray,
    n_chains: int = 24,
    samples_per_chain: int = 24,
    therm_steps: int = 1200,
    thin_steps: int = 6,
    critical_window: tuple[float, float] | None = None,
    critical_thin_steps: int | None = None,
    algorithm: str = "wolff",
    seed: int = 0,
    overwrite: bool = False,
    show_progress: bool = True,
    use_numba: bool | None = None,
    warmup_numba: bool = True,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temps = np.asarray(temperatures, dtype=np.float32)
    n_per_t = int(n_chains * samples_per_chain)
    prefix = f"{lattice.label}_{algorithm}_NT{len(temps)}_{n_per_t * len(temps)}__"
    if not overwrite:
        existing = sorted(out_dir.glob(f"{prefix}*.npz"))
        if existing:
            return existing[-1]

    out_name = f"{prefix}{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    npz_path = out_dir / out_name
    meta_path = npz_path.with_suffix(".json")
    started_at = perf_counter()

    X_all = []
    T_all = []
    E_all = []
    M_all = []
    seed_seq = np.random.SeedSequence(seed)
    child_seeds = seed_seq.spawn(len(temps))
    effective_numba = bool(HAS_NUMBA and (True if use_numba is None else use_numba))
    warmed_up = False
    if effective_numba and warmup_numba:
        warmed_up = warmup_numba_sampling(lattice, algorithm=algorithm, show_progress=show_progress)
    temp_iter = range(len(temps))
    if show_progress and tqdm is not None:
        temp_iter = tqdm(
            temp_iter,
            total=len(temps),
            desc=f"MC {lattice.label}",
            unit="temp",
            leave=True,
        )
    for t_idx in temp_iter:
        temp = temps[t_idx]
        thin = thin_steps
        if critical_window is not None and critical_thin_steps is not None:
            lo, hi = critical_window
            if float(lo) <= float(temp) <= float(hi):
                thin = critical_thin_steps
        if show_progress and tqdm is not None and hasattr(temp_iter, "set_postfix"):
            temp_iter.set_postfix(T=f"{float(temp):.3f}", thin=int(thin), refresh=False)
        X, E, M = run_temperature_sampling(
            lattice,
            temperature=float(temp),
            n_chains=n_chains,
            samples_per_chain=samples_per_chain,
            therm_steps=therm_steps,
            thin_steps=thin,
            seed=int(child_seeds[t_idx].generate_state(1)[0]),
            algorithm=algorithm,
            use_numba=use_numba,
        )
        X_all.append(X)
        T_all.append(np.full((X.shape[0],), float(temp), dtype=np.float32))
        E_all.append(E)
        M_all.append(M)

    payload = {
        "X": np.concatenate(X_all, axis=0).astype(np.int8, copy=False),
        "T": np.concatenate(T_all, axis=0).astype(np.float32, copy=False),
        "E": np.concatenate(E_all, axis=0).astype(np.float32, copy=False),
        "M": np.concatenate(M_all, axis=0).astype(np.float32, copy=False),
    }
    np.savez_compressed(npz_path, **payload)

    meta = {
        "lattice": lattice.summary(),
        "n_chains": int(n_chains),
        "samples_per_chain": int(samples_per_chain),
        "therm_steps": int(therm_steps),
        "thin_steps": int(thin_steps),
        "critical_window": list(critical_window) if critical_window is not None else None,
        "critical_thin_steps": int(critical_thin_steps) if critical_thin_steps is not None else None,
        "algorithm": algorithm,
        "seed": int(seed),
        "temperatures": temps.tolist(),
        "n_per_temperature": int(n_per_t),
        "file": npz_path.name,
        "generation_seconds": round(perf_counter() - started_at, 3),
        "numba_available": bool(HAS_NUMBA),
        "numba_enabled": effective_numba,
        "numba_warmup_requested": bool(warmup_numba),
        "numba_warmup_performed": bool(warmed_up),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return npz_path


def load_dataset(npz_path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(Path(npz_path))
    return {key: data[key] for key in data.files}


def thermodynamic_curves_from_arrays(T: np.ndarray, E: np.ndarray, M: np.ndarray) -> ThermoCurves:
    temps = np.asarray(T, dtype=np.float32)
    energies = np.asarray(E, dtype=np.float64)
    mags = np.asarray(M, dtype=np.float64)
    unique_T = np.unique(temps)

    e_mean = np.empty((unique_T.shape[0],), dtype=np.float64)
    m_abs = np.empty((unique_T.shape[0],), dtype=np.float64)
    m2_mean = np.empty((unique_T.shape[0],), dtype=np.float64)
    chi = np.empty((unique_T.shape[0],), dtype=np.float64)
    cv = np.empty((unique_T.shape[0],), dtype=np.float64)
    binder = np.empty((unique_T.shape[0],), dtype=np.float64)
    counts = np.empty((unique_T.shape[0],), dtype=np.int32)

    for idx, temp in enumerate(unique_T):
        mask = np.isclose(temps, temp)
        e_block = energies[mask]
        m_block = mags[mask]
        counts[idx] = int(mask.sum())
        e_mean[idx] = float(np.mean(e_block))
        m_abs[idx] = float(np.mean(np.abs(m_block)))
        m2_mean[idx] = float(np.mean(m_block**2))
        cv[idx] = float((np.mean(e_block**2) - np.mean(e_block) ** 2) / (float(temp) ** 2))
        chi[idx] = float((np.mean(m_block**2) - np.mean(np.abs(m_block)) ** 2) / max(float(temp), 1e-8))
        m4 = float(np.mean(m_block**4))
        denom = 3.0 * (float(np.mean(m_block**2)) ** 2 + 1e-12)
        binder[idx] = 1.0 - m4 / denom

    return ThermoCurves(
        T=unique_T.astype(np.float32, copy=False),
        e_mean=e_mean.astype(np.float32, copy=False),
        m_abs=m_abs.astype(np.float32, copy=False),
        m2_mean=m2_mean.astype(np.float32, copy=False),
        chi=chi.astype(np.float32, copy=False),
        cv=cv.astype(np.float32, copy=False),
        binder=binder.astype(np.float32, copy=False),
        counts=counts.astype(np.int32, copy=False),
    )


def thermodynamic_curves_from_npz(npz_path: str | Path) -> ThermoCurves:
    data = load_dataset(npz_path)
    return thermodynamic_curves_from_arrays(data["T"], data["E"], data["M"])


def estimate_tc_from_peak(curves: ThermoCurves, key: str = "cv") -> float:
    values = getattr(curves, key)
    return float(curves.T[int(np.argmax(values))])
