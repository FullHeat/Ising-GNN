from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from time import perf_counter

import numpy as np

from ising_gnn.monte_carlo import HAS_NUMBA, run_temperature_sampling, warmup_numba_sampling

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


@dataclass(frozen=True)
class SwGenerationResult:
    temps: np.ndarray
    X: np.ndarray
    E: np.ndarray
    M: np.ndarray
    meta: dict


def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m{int(sec):02d}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes:02d}m"


def _resolve_workers(n_jobs: int) -> int:
    if int(n_jobs) == -1:
        return max(1, int(os.cpu_count() or 1))
    return max(1, int(n_jobs))


def _temperature_task(
    graph,
    temperature: float,
    n_chains: int,
    samples_per_chain: int,
    therm_steps: int,
    thin_steps: int,
    seed: int,
    use_numba: bool | None,
):
    return run_temperature_sampling(
        lattice=graph,
        temperature=float(temperature),
        n_chains=int(n_chains),
        samples_per_chain=int(samples_per_chain),
        therm_steps=int(therm_steps),
        thin_steps=int(thin_steps),
        seed=int(seed),
        algorithm="sw",
        use_numba=use_numba,
    )


def generate_grouped_sw_samples(
    graph,
    temperatures: np.ndarray,
    n_chains: int,
    samples_per_chain: int,
    warmup_once: int,
    thin_low: int,
    thin_high: int,
    tc_guess: float | None,
    tc_window: float | None,
    n_jobs: int,
    seed: int,
    use_numba: bool | None = None,
    warmup_numba: bool = True,
    show_progress: bool = True,
) -> SwGenerationResult:
    temps = np.asarray(temperatures, dtype=np.float32)
    if temps.ndim != 1:
        raise ValueError("temperatures must be a 1D array")

    workers = _resolve_workers(n_jobs)
    seed_seq = np.random.SeedSequence(int(seed))
    child_seeds = seed_seq.spawn(len(temps))
    thin_per_temp = []
    tasks = []
    for idx, temp in enumerate(temps):
        thin = int(thin_low)
        if tc_guess is not None and tc_window is not None and abs(float(temp) - float(tc_guess)) <= float(tc_window):
            thin = int(thin_high)
        thin_per_temp.append(thin)
        tasks.append((idx, float(temp), thin, int(child_seeds[idx].generate_state(1)[0])))

    effective_numba = bool(HAS_NUMBA and (True if use_numba is None else use_numba))
    warmed_up = False
    started_at = perf_counter()
    if effective_numba and warmup_numba:
        warmed_up = warmup_numba_sampling(graph, algorithm="sw", show_progress=show_progress)

    X_blocks: list[np.ndarray | None] = [None] * len(tasks)
    E_blocks: list[np.ndarray | None] = [None] * len(tasks)
    M_blocks: list[np.ndarray | None] = [None] * len(tasks)

    progress = None
    use_tqdm = bool(show_progress and tqdm is not None and os.isatty(1))
    if use_tqdm:
        progress = tqdm(total=len(tasks), desc=f"SW {graph.label}", unit="temp", leave=True)
    done_count = [0]

    def record(idx: int, temp: float, thin: int, payload):
        X, E, M = payload
        X_blocks[idx] = X
        E_blocks[idx] = E
        M_blocks[idx] = M
        done_count[0] += 1
        elapsed = perf_counter() - started_at
        mean_per_temp = elapsed / max(done_count[0], 1)
        eta = mean_per_temp * max(len(tasks) - done_count[0], 0)
        if progress is not None:
            progress.update(1)
            progress.set_postfix(T=f"{temp:.3f}", thin=int(thin), refresh=False)
        elif show_progress:
            print(
                f"[progress:{graph.label}] {done_count[0]}/{len(tasks)} "
                f"T={temp:.3f} thin={int(thin)} "
                f"elapsed={_format_seconds(elapsed)} eta={_format_seconds(eta)}",
                flush=True,
            )

    if workers == 1:
        for idx, temp, thin, child_seed in tasks:
            payload = _temperature_task(
                graph=graph,
                temperature=temp,
                n_chains=n_chains,
                samples_per_chain=samples_per_chain,
                therm_steps=warmup_once,
                thin_steps=thin,
                seed=child_seed,
                use_numba=use_numba,
            )
            record(idx, temp, thin, payload)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(
                    _temperature_task,
                    graph,
                    temp,
                    n_chains,
                    samples_per_chain,
                    warmup_once,
                    thin,
                    child_seed,
                    use_numba,
                ): (idx, temp, thin)
                for idx, temp, thin, child_seed in tasks
            }
            for future in as_completed(future_map):
                idx, temp, thin = future_map[future]
                record(idx, temp, thin, future.result())

    if progress is not None:
        progress.close()

    X = np.stack([block for block in X_blocks if block is not None], axis=0).astype(np.int8, copy=False)
    E = np.stack([block for block in E_blocks if block is not None], axis=0).astype(np.float32, copy=False)
    M = np.stack([block for block in M_blocks if block is not None], axis=0).astype(np.float32, copy=False)

    meta = {
        "algorithm": "sw",
        "n_chains": int(n_chains),
        "samples_per_chain": int(samples_per_chain),
        "warmup_once": int(warmup_once),
        "thin_low": int(thin_low),
        "thin_high": int(thin_high),
        "tc_guess": None if tc_guess is None else float(tc_guess),
        "tc_window": None if tc_window is None else float(tc_window),
        "thin_per_temperature": thin_per_temp,
        "seed": int(seed),
        "parallel_workers": int(workers),
        "numba_available": bool(HAS_NUMBA),
        "numba_enabled": bool(effective_numba),
        "numba_warmup_requested": bool(warmup_numba),
        "numba_warmup_performed": bool(warmed_up),
        "generation_seconds": round(perf_counter() - started_at, 3),
        "temperatures_per_second": round(len(tasks) / max(perf_counter() - started_at, 1e-9), 6),
    }
    return SwGenerationResult(temps=temps, X=X, E=E, M=M, meta=meta)
