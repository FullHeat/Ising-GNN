from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from ising_gnn.dataset import (
    DatasetRecord,
    RecordCache,
    build_sparse_graph_batch,
    dataset_records_table,
    discover_datasets,
    effective_bag_size_for_record,
)
from ising_gnn.model import (
    SparseEdgeSumMessagePassing,
    SparseGlobalAveragePooling,
    SparseGlobalMaxPooling,
    model_parameter_count,
    require_tensorflow,
    set_global_seed,
    try_enable_gpu_memory_growth,
)


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _slugify(value: str) -> str:
    out = []
    for ch in value.strip().lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    slug = "".join(out).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug


def _sorted_records(records):
    return sorted(records, key=lambda record: (record.domain, record.family, record.size_key))


def split_train_val_test_holdout_family(records: list[DatasetRecord], holdout_family: str):
    holdout_family_norm = str(holdout_family).strip().lower()
    test_records = [record for record in records if record.family.lower() == holdout_family_norm]
    if not test_records:
        families = sorted({record.family for record in records})
        raise ValueError(f"Unknown holdout_family='{holdout_family}'. Available families: {families}")

    seen_records = [record for record in records if record.family.lower() != holdout_family_norm]
    grouped = {}
    for record in seen_records:
        grouped.setdefault((record.domain, record.family), []).append(record)

    train_records = []
    val_records = []
    for _, family_records in grouped.items():
        ordered = sorted(family_records, key=lambda record: (len(record.size_key), record.size_key))
        if len(ordered) == 1:
            train_records.extend(ordered)
        else:
            train_records.extend(ordered[:-1])
            val_records.append(ordered[-1])

    return _sorted_records(train_records), _sorted_records(val_records), _sorted_records(test_records)


def tc_index_for_record(record: DatasetRecord) -> int:
    temps = np.asarray(record.temps, dtype=np.float64)
    return int(np.argmin(np.abs(temps - float(record.tc_ref))))


def phase_temperature_splits(record: DatasetRecord, margin_steps: int = 1) -> dict[str, np.ndarray]:
    tc_idx = tc_index_for_record(record)
    n_temps = int(record.n_temperatures)
    margin_steps = max(0, int(margin_steps))
    ordered_hi = max(0, tc_idx - margin_steps)
    disordered_lo = min(n_temps, tc_idx + margin_steps + 1)
    ordered = np.arange(0, ordered_hi, dtype=np.int32)
    disordered = np.arange(disordered_lo, n_temps, dtype=np.int32)
    ambiguous = np.arange(ordered_hi, disordered_lo, dtype=np.int32)
    return {
        "ordered": ordered,
        "disordered": disordered,
        "ambiguous": ambiguous,
        "tc_index": np.array([tc_idx], dtype=np.int32),
    }


def load_record_spins(record: DatasetRecord) -> np.ndarray:
    with np.load(record.npz_path) as data:
        return np.asarray(data["X"], dtype=np.int8)


def sample_phase_bag(
    record: DatasetRecord,
    temp_idx: int,
    bag_size: int,
    rng: np.random.Generator,
    X: np.ndarray | None = None,
) -> dict:
    if X is None:
        X = load_record_spins(record)
    n_saved = int(record.saved_per_temperature)
    use_replace = int(bag_size) > n_saved
    sample_idx = rng.choice(n_saved, size=int(bag_size), replace=use_replace)
    graphs = [(X[int(temp_idx), int(config_idx)], record.lattice) for config_idx in sample_idx]
    return {
        "record": record,
        "graphs": graphs,
        "temp_idx": int(temp_idx),
        "temp": float(record.temps[int(temp_idx)]),
    }


def snapshot_bond_alignment(spins: np.ndarray, record: DatasetRecord) -> np.ndarray:
    edges = np.asarray(record.lattice.edges, dtype=np.int32).reshape(-1, 2)
    if edges.size == 0:
        return np.zeros((0,), dtype=np.float32)
    s = np.asarray(spins, dtype=np.float32).reshape(-1)
    src = edges[:, 0]
    dst = edges[:, 1]
    return (s[src] * s[dst]).astype(np.float32, copy=False)


def bag_energy_stats(sample: dict) -> np.ndarray:
    values = []
    record = sample["record"]
    for spins, _ in sample["graphs"]:
        align = snapshot_bond_alignment(spins, record)
        if align.size:
            values.append(align)
    if not values:
        return np.zeros((2,), dtype=np.float32)
    flat = np.concatenate(values, axis=0).astype(np.float32, copy=False)
    return np.asarray([np.mean(flat), np.std(flat)], dtype=np.float32)


def build_phase_bag_batch(samples: list[dict], labels: np.ndarray | None = None):
    if not samples:
        raise ValueError("No phase-bag samples were provided")

    graphs = []
    bag_indices = []
    bag_offset = 0
    for sample in samples:
        graphs.extend(sample["graphs"])
        bag_indices.append(np.full((len(sample["graphs"]),), bag_offset, dtype=np.int32))
        bag_offset += 1

    inputs = build_sparse_graph_batch(graphs, labels=None)
    inputs["bag_index"] = np.concatenate(bag_indices, axis=0).astype(np.int32, copy=False)
    inputs["bag_count"] = np.array([len(samples)], dtype=np.int32)
    inputs["bag_temp"] = np.asarray([sample["temp"] for sample in samples], dtype=np.float32).reshape(-1, 1)
    if labels is None:
        return inputs
    energy_targets = np.stack([bag_energy_stats(sample) for sample in samples], axis=0).astype(np.float32, copy=False)
    targets = {
        "phase_head": np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        "energy_head": energy_targets,
    }
    return inputs, targets


class PhaseBagSequence(require_tensorflow().keras.utils.Sequence):
    def __init__(
        self,
        records: list[DatasetRecord],
        batch_size: int = 4,
        bag_size: int = 8,
        steps_per_epoch: int = 256,
        batches_per_record: int = 4,
        cache_size: int = 1,
        margin_steps: int = 1,
        max_nodes_per_batch: int | None = None,
        max_directed_edges_per_batch: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
    ):
        self.records = list(records)
        if not self.records:
            raise ValueError("PhaseBagSequence requires at least one record")
        self.batch_size = int(batch_size)
        self.bag_size = int(bag_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.batches_per_record = max(1, int(batches_per_record))
        self.cache = RecordCache(max_records=int(cache_size))
        self.margin_steps = max(0, int(margin_steps))
        self.max_nodes_per_batch = None if max_nodes_per_batch is None else max(1, int(max_nodes_per_batch))
        self.max_directed_edges_per_batch = (
            None if max_directed_edges_per_batch is None else max(1, int(max_directed_edges_per_batch))
        )
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self._batches: list[int] = []
        self.phase_index = {}
        filtered_records = []
        for record in self.records:
            split = phase_temperature_splits(record, margin_steps=self.margin_steps)
            if split["ordered"].size == 0 or split["disordered"].size == 0:
                continue
            self.phase_index[record.label] = split
            filtered_records.append(record)
        self.records = filtered_records
        if not self.records:
            raise ValueError("No records have both ordered and disordered temperature bags with the requested margin")
        self.on_epoch_end()

    def __len__(self) -> int:
        return self.steps_per_epoch

    def on_epoch_end(self):
        n_record_blocks = int(np.ceil(self.steps_per_epoch / self.batches_per_record))
        if self.shuffle:
            refs = self.rng.integers(0, len(self.records), size=n_record_blocks, endpoint=False, dtype=np.int32)
        else:
            refs = (np.arange(n_record_blocks, dtype=np.int32) % len(self.records)).astype(np.int32, copy=False)
        expanded = np.repeat(refs, self.batches_per_record)[: self.steps_per_epoch]
        self._batches = [int(ref) for ref in expanded]

    def effective_bag_size(self, record: DatasetRecord) -> int:
        return effective_bag_size_for_record(
            record,
            batch_size=self.batch_size,
            n_temperatures=1,
            bag_size=self.bag_size,
            max_nodes_per_batch=self.max_nodes_per_batch,
            max_directed_edges_per_batch=self.max_directed_edges_per_batch,
        )

    def __getitem__(self, index: int):
        record = self.records[self._batches[int(index)]]
        split = self.phase_index[record.label]
        X = self.cache.get(record)
        eff_bag_size = self.effective_bag_size(record)
        batch_rng = np.random.default_rng(self.seed * 100_003 + int(index))
        labels = []
        samples = []
        for sample_idx in range(self.batch_size):
            label = int(batch_rng.integers(0, 2))
            temp_pool = split["ordered"] if label == 1 else split["disordered"]
            temp_idx = int(batch_rng.choice(temp_pool))
            samples.append(sample_phase_bag(record, temp_idx=temp_idx, bag_size=eff_bag_size, rng=batch_rng, X=X))
            labels.append(label)
        return build_phase_bag_batch(samples, np.asarray(labels, dtype=np.float32))


class PairwisePhaseRanking(require_tensorflow().keras.layers.Layer):
    def __init__(self, weight: float = 0.0, margin: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.weight = float(weight)
        self.margin = float(margin)

    def call(self, inputs):
        phase_prob, bag_temp = inputs
        if self.weight <= 0.0:
            return phase_prob

        tf = require_tensorflow()
        phase = tf.reshape(tf.cast(phase_prob, tf.float32), (-1,))
        temp = tf.reshape(tf.cast(bag_temp, tf.float32), (-1,))

        # Within one batch all bags come from the same record; lower temperatures
        # should stay at least slightly more ordered than higher temperatures.
        lower_temp_mask = tf.cast(temp[:, None] < temp[None, :], tf.float32)
        phase_gap = phase[:, None] - phase[None, :]
        violations = tf.nn.relu(self.margin - phase_gap) * lower_temp_mask
        denom = tf.maximum(tf.reduce_sum(lower_temp_mask), 1.0)
        rank_loss = tf.reduce_sum(violations) / denom
        self.add_loss(self.weight * rank_loss)
        return phase_prob


def build_phase_bag_model(
    n_node_features: int = 1,
    n_edge_features: int = 4,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.1,
    edge_hidden_dim: int | None = None,
    rank_weight: float = 0.0,
    rank_margin: float = 0.0,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    ea_in = tf.keras.Input(shape=(n_edge_features,), name="edge_attr")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")
    b_in = tf.keras.Input(shape=(), dtype="int32", name="bag_index")
    bc_in = tf.keras.Input(shape=(), dtype="int32", name="bag_count")
    bt_in = tf.keras.Input(shape=(1,), dtype="float32", name="bag_temp")

    x = tf.keras.layers.Dense(int(hidden_dim), activation="relu", name="snapshot_input_proj")(x_in)
    for idx in range(int(n_blocks)):
        shortcut = x
        x = SparseEdgeSumMessagePassing(
            int(hidden_dim),
            activation="relu",
            dropout=dropout,
            edge_hidden_dim=edge_hidden_dim,
            name=f"phase_edge_sum_{idx + 1}_a",
        )([x, e_in, ea_in])
        x = tf.keras.layers.LayerNormalization(name=f"phase_ln_{idx + 1}_a")(x)
        x = SparseEdgeSumMessagePassing(
            int(hidden_dim),
            activation=None,
            dropout=dropout,
            edge_hidden_dim=edge_hidden_dim,
            name=f"phase_edge_sum_{idx + 1}_b",
        )([x, e_in, ea_in])
        x = tf.keras.layers.LayerNormalization(name=f"phase_ln_{idx + 1}_b")(x)
        if shortcut.shape[-1] is not None and int(shortcut.shape[-1]) == int(hidden_dim):
            x = tf.keras.layers.Add(name=f"phase_add_{idx + 1}")([shortcut, x])
        x = tf.keras.layers.Activation("relu", name=f"phase_relu_{idx + 1}")(x)
        if dropout > 0.0:
            x = tf.keras.layers.Dropout(float(dropout), name=f"phase_drop_{idx + 1}")(x)

    graph_mean = SparseGlobalAveragePooling(name="snapshot_gap")([x, g_in, c_in])
    graph_max = SparseGlobalMaxPooling(name="snapshot_gmp")([x, g_in, c_in])
    graph_embed = tf.keras.layers.Concatenate(name="snapshot_readout")([graph_mean, graph_max])
    graph_embed = tf.keras.layers.Dense(int(hidden_dim), activation="relu", name="snapshot_proj")(graph_embed)

    bag_mean = SparseGlobalAveragePooling(name="bag_gap")([graph_embed, b_in, bc_in])
    bag_max = SparseGlobalMaxPooling(name="bag_gmp")([graph_embed, b_in, bc_in])
    bag_embed = tf.keras.layers.Concatenate(name="bag_readout")([bag_mean, bag_max])
    bag_embed = tf.keras.layers.LayerNormalization(name="bag_ln")(bag_embed)
    bag_embed = tf.keras.layers.Dense(int(hidden_dim), activation="relu", name="bag_proj")(bag_embed)
    if dropout > 0.0:
        bag_embed = tf.keras.layers.Dropout(float(dropout), name="bag_drop")(bag_embed)
    phase_raw = tf.keras.layers.Dense(1, activation="sigmoid", name="phase_prob")(bag_embed)
    phase_ranked = PairwisePhaseRanking(
        weight=rank_weight,
        margin=rank_margin,
        name="phase_rank_regularizer",
    )([phase_raw, bt_in])
    phase_out = tf.keras.layers.Lambda(lambda tensor: tensor, name="phase_head")(phase_ranked)
    energy_out = tf.keras.layers.Dense(2, activation=None, name="energy_head")(bag_embed)

    return tf.keras.Model(
        inputs={
            "node_features": x_in,
            "edge_index": e_in,
            "edge_attr": ea_in,
            "graph_index": g_in,
            "graph_count": c_in,
            "bag_index": b_in,
            "bag_count": bc_in,
            "bag_temp": bt_in,
        },
        outputs={
            "phase_head": phase_out,
            "energy_head": energy_out,
        },
        name="phase_curve_edge_bag_model",
    )


def compile_phase_bag_model(model, learning_rate: float = 3e-4, energy_aux_weight: float = 0.0):
    tf = require_tensorflow()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss={
            "phase_head": "binary_crossentropy",
            "energy_head": tf.keras.losses.Huber(name="huber"),
        },
        loss_weights={
            "phase_head": 1.0,
            "energy_head": float(energy_aux_weight),
        },
        metrics={
            "phase_head": [
                tf.keras.metrics.BinaryAccuracy(name="acc"),
                tf.keras.metrics.AUC(name="auc"),
            ],
            "energy_head": [
                tf.keras.metrics.MeanAbsoluteError(name="mae"),
            ],
        },
    )
    return model


def extract_phase_prob(model_output) -> np.ndarray:
    if isinstance(model_output, dict):
        return np.asarray(model_output["phase_head"])
    if isinstance(model_output, (list, tuple)):
        return np.asarray(model_output[0])
    return np.asarray(model_output)


def estimate_tc_from_phase_curve(temps: np.ndarray, probs: np.ndarray) -> tuple[float, str]:
    temps = np.asarray(temps, dtype=np.float64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    if temps.size != probs.size:
        raise ValueError("temps and probs must have the same length")
    if temps.size == 0:
        raise ValueError("Cannot estimate Tc from an empty curve")

    order = np.argsort(temps)
    temps = temps[order]
    probs = probs[order]
    diff = probs - 0.5

    for idx in range(temps.size - 1):
        d0 = diff[idx]
        d1 = diff[idx + 1]
        if d0 == 0.0:
            return float(temps[idx]), "exact_0.5"
        if d0 * d1 < 0.0:
            p0 = probs[idx]
            p1 = probs[idx + 1]
            t0 = temps[idx]
            t1 = temps[idx + 1]
            if p1 == p0:
                return float(0.5 * (t0 + t1)), "flat_crossing"
            alpha = (0.5 - p0) / (p1 - p0)
            return float(t0 + alpha * (t1 - t0)), "linear_crossing"
    closest_idx = int(np.argmin(np.abs(diff)))
    return float(temps[closest_idx]), "closest_0.5"


def predict_record_curve(
    model,
    record: DatasetRecord,
    bag_size: int = 8,
    n_draws: int = 16,
    max_nodes_per_batch: int | None = None,
    max_directed_edges_per_batch: int | None = None,
    seed: int = 0,
):
    X = load_record_spins(record)
    eff_bag_size = effective_bag_size_for_record(
        record,
        batch_size=1,
        n_temperatures=1,
        bag_size=bag_size,
        max_nodes_per_batch=max_nodes_per_batch,
        max_directed_edges_per_batch=max_directed_edges_per_batch,
    )
    rng = np.random.default_rng(int(seed))
    curve_rows = []
    probs = []
    for temp_idx, temp in enumerate(np.asarray(record.temps, dtype=np.float32)):
        temp_probs = []
        for draw_idx in range(int(n_draws)):
            sample = sample_phase_bag(
                record,
                temp_idx=int(temp_idx),
                bag_size=eff_bag_size,
                rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1)) + draw_idx),
                X=X,
            )
            inputs = build_phase_bag_batch([sample], labels=None)
            phase_prob = float(extract_phase_prob(model(inputs, training=False)).reshape(-1)[0])
            temp_probs.append(phase_prob)
        prob_mean = float(np.mean(temp_probs))
        prob_std = float(np.std(temp_probs))
        probs.append(prob_mean)
        curve_rows.append(
            {
                "label": record.label,
                "domain": record.domain,
                "family": record.family,
                "temp_idx": int(temp_idx),
                "temp": float(temp),
                "phase_prob_mean": prob_mean,
                "phase_prob_std": prob_std,
                "tc_ref": float(record.tc_ref),
            }
        )
    tc_pred, tc_method = estimate_tc_from_phase_curve(record.temps, np.asarray(probs, dtype=np.float32))
    return {
        "record": record,
        "curve_rows": curve_rows,
        "tc_pred": float(tc_pred),
        "tc_method": tc_method,
        "tc_abs_error": float(abs(tc_pred - float(record.tc_ref))),
        "effective_bag_size": int(eff_bag_size),
    }


def evaluate_phase_curve_model(
    model,
    records: list[DatasetRecord],
    bag_size: int = 8,
    n_draws: int = 16,
    max_nodes_per_batch: int | None = None,
    max_directed_edges_per_batch: int | None = None,
    seed: int = 0,
):
    eval_rows = []
    curve_rows = []
    for record_idx, record in enumerate(records):
        pred = predict_record_curve(
            model,
            record,
            bag_size=bag_size,
            n_draws=n_draws,
            max_nodes_per_batch=max_nodes_per_batch,
            max_directed_edges_per_batch=max_directed_edges_per_batch,
            seed=int(seed) + record_idx * 997,
        )
        curve_rows.extend(pred["curve_rows"])
        eval_rows.append(
            {
                "label": record.label,
                "domain": record.domain,
                "family": record.family,
                "tc_ref": float(record.tc_ref),
                "tc_pred": float(pred["tc_pred"]),
                "tc_abs_error": float(pred["tc_abs_error"]),
                "tc_method": pred["tc_method"],
                "effective_bag_size": int(pred["effective_bag_size"]),
            }
        )
    eval_rows = sorted(eval_rows, key=lambda row: (row["domain"], row["family"], row["label"]))
    curve_rows = sorted(curve_rows, key=lambda row: (row["domain"], row["family"], row["label"], row["temp_idx"]))
    return eval_rows, curve_rows


def summarize_eval_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0, "tc_abs_error_mean": None, "tc_abs_error_max": None, "by_domain": {}}
    summary = {
        "count": len(rows),
        "tc_abs_error_mean": float(sum(float(row["tc_abs_error"]) for row in rows) / len(rows)),
        "tc_abs_error_max": float(max(float(row["tc_abs_error"]) for row in rows)),
        "by_domain": {},
    }
    domains = sorted({str(row["domain"]) for row in rows})
    for domain in domains:
        domain_rows = [row for row in rows if str(row["domain"]) == domain]
        summary["by_domain"][domain] = {
            "count": len(domain_rows),
            "tc_abs_error_mean": float(sum(float(row["tc_abs_error"]) for row in domain_rows) / len(domain_rows)),
        }
    return summary


def history_summary(history) -> dict[str, float]:
    hist = history.history
    out = {}
    for key, values in hist.items():
        if values:
            out[key] = float(values[-1])
    return out


def history_values(hist: dict, *keys: str):
    for key in keys:
        if key in hist:
            return hist.get(key, [])
    return []


def maybe_plot_history(path: Path, history) -> None:
    if plt is None:
        return
    hist = history.history
    train_loss = history_values(hist, "loss", "phase_head_loss", "phase_rank_regularizer_loss")
    val_loss = history_values(hist, "val_loss", "val_phase_head_loss", "val_phase_rank_regularizer_loss")
    train_auc = history_values(hist, "phase_head_auc", "phase_rank_regularizer_auc", "auc")
    val_auc = history_values(hist, "val_phase_head_auc", "val_phase_rank_regularizer_auc", "val_auc")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(train_loss, label="train")
    axes[0].plot(val_loss, label="val")
    axes[0].set_title("Training loss")
    axes[0].legend()
    axes[1].plot(train_auc, label="train")
    axes[1].plot(val_auc, label="val")
    axes[1].set_title("AUC")
    axes[1].legend()
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def maybe_plot_record_curves(path: Path, curve_rows: list[dict]) -> None:
    if plt is None or not curve_rows:
        return
    grouped = {}
    for row in curve_rows:
        grouped.setdefault(row["label"], []).append(row)
    labels = sorted(grouped.keys())
    n_cols = 2
    n_rows = int(np.ceil(len(labels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, max(4, 3.5 * n_rows)))
    axes = np.atleast_1d(axes).reshape(n_rows, n_cols)
    for ax in axes.flat:
        ax.axis("off")
    for ax, label in zip(axes.flat, labels):
        rows = sorted(grouped[label], key=lambda row: row["temp_idx"])
        temps = np.array([row["temp"] for row in rows], dtype=np.float32)
        probs = np.array([row["phase_prob_mean"] for row in rows], dtype=np.float32)
        errs = np.array([row["phase_prob_std"] for row in rows], dtype=np.float32)
        tc_ref = float(rows[0]["tc_ref"])
        tc_pred, _ = estimate_tc_from_phase_curve(temps, probs)
        ax.axis("on")
        ax.errorbar(temps, probs, yerr=errs, fmt="o-", capsize=3, label="p_ordered")
        ax.axhline(0.5, color="tab:gray", ls="--", lw=1)
        ax.axvline(tc_ref, color="k", ls="--", label=f"ref {tc_ref:.3f}")
        ax.axvline(tc_pred, color="tab:red", ls="-", label=f"pred {tc_pred:.3f}")
        ax.set_title(label)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train phase-bag GNN and recover Tc from phase posterior curves.")
    parser.add_argument("--data_root", type=Path, required=True, help="Path to dataset root with 2d/ and 3d/ folders.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory where run outputs will be saved.")
    parser.add_argument("--target_mode", choices=["chi", "cv", "guess"], default="chi")
    parser.add_argument("--holdout_family", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_tag", type=str, default="")

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--bag_size", type=int, default=16)
    parser.add_argument("--steps_per_epoch", type=int, default=256)
    parser.add_argument("--validation_steps", type=int, default=64)
    parser.add_argument("--batches_per_record", type=int, default=4)
    parser.add_argument("--val_batches_per_record", type=int, default=2)
    parser.add_argument("--cache_size", type=int, default=1)
    parser.add_argument("--temperature_margin_steps", type=int, default=1)
    parser.add_argument("--max_nodes_per_batch", type=int, default=320000)
    parser.add_argument("--max_directed_edges_per_batch", type=int, default=800000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)

    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--edge_hidden_dim", type=int, default=64)
    parser.add_argument("--energy_aux_weight", type=float, default=0.0)
    parser.add_argument("--rank_weight", type=float, default=0.0)
    parser.add_argument("--rank_margin", type=float, default=0.0)

    parser.add_argument("--eval_draws", type=int, default=16)
    parser.add_argument("--no_save_model", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_parts = ["phase_curve"]
    if args.run_tag:
        tag_parts.append(_slugify(args.run_tag))
    tag_parts.extend([_slugify(args.holdout_family), f"seed{args.seed}"])
    output_dir = args.output_dir / f"phase_curve_run_{timestamp}_{'_'.join(tag_parts)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = {
        "hidden_dim": int(args.hidden_dim),
        "n_blocks": int(args.n_blocks),
        "dropout": float(args.dropout),
        "edge_hidden_dim": int(args.edge_hidden_dim),
        "n_edge_features": 4,
        "rank_weight": float(args.rank_weight),
        "rank_margin": float(args.rank_margin),
    }
    fit_cfg = {
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "bag_size": int(args.bag_size),
        "steps_per_epoch": int(args.steps_per_epoch),
        "validation_steps": int(args.validation_steps),
        "batches_per_record": int(args.batches_per_record),
        "val_batches_per_record": int(args.val_batches_per_record),
        "cache_size": int(args.cache_size),
        "temperature_margin_steps": int(args.temperature_margin_steps),
        "max_nodes_per_batch": int(args.max_nodes_per_batch),
        "max_directed_edges_per_batch": int(args.max_directed_edges_per_batch),
        "learning_rate": float(args.learning_rate),
        "energy_aux_weight": float(args.energy_aux_weight),
        "rank_weight": float(args.rank_weight),
        "rank_margin": float(args.rank_margin),
    }

    print("[run] data_root=", args.data_root)
    print("[run] output_dir=", output_dir)
    print("[run] holdout_family=", args.holdout_family)
    print("[run] target_mode=", args.target_mode)
    print("[run] model_cfg=", model_cfg)
    print("[run] fit_cfg=", fit_cfg)

    records = discover_datasets(args.data_root, target_mode=args.target_mode)
    train_records, val_records, test_records = split_train_val_test_holdout_family(records, args.holdout_family)
    seen_largest_records = list(val_records)

    print("[data] discovered", len(records), "records")
    print("[data] train", len(train_records), "val", len(val_records), "test", len(test_records))

    write_json(output_dir / "dataset_table.json", dataset_records_table(records))
    write_json(
        output_dir / "split_summary.json",
        {
            "holdout_family": args.holdout_family,
            "target_mode": args.target_mode,
            "train": [record.label for record in train_records],
            "val": [record.label for record in val_records],
            "test": [record.label for record in test_records],
        },
    )
    write_json(output_dir / "config.json", {"model_cfg": model_cfg, "fit_cfg": fit_cfg})

    tf = require_tensorflow()
    try_enable_gpu_memory_growth()
    set_global_seed(args.seed)

    train_seq = PhaseBagSequence(
        train_records,
        batch_size=args.batch_size,
        bag_size=args.bag_size,
        steps_per_epoch=args.steps_per_epoch,
        batches_per_record=args.batches_per_record,
        cache_size=args.cache_size,
        margin_steps=args.temperature_margin_steps,
        max_nodes_per_batch=args.max_nodes_per_batch,
        max_directed_edges_per_batch=args.max_directed_edges_per_batch,
        shuffle=True,
        seed=args.seed,
    )
    val_seq = PhaseBagSequence(
        val_records if val_records else train_records,
        batch_size=args.batch_size,
        bag_size=args.bag_size,
        steps_per_epoch=args.validation_steps,
        batches_per_record=args.val_batches_per_record,
        cache_size=args.cache_size,
        margin_steps=args.temperature_margin_steps,
        max_nodes_per_batch=args.max_nodes_per_batch,
        max_directed_edges_per_batch=args.max_directed_edges_per_batch,
        shuffle=False,
        seed=args.seed + 1,
    )

    model = build_phase_bag_model(
        n_node_features=1,
        n_edge_features=4,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
        edge_hidden_dim=args.edge_hidden_dim,
        rank_weight=args.rank_weight,
        rank_margin=args.rank_margin,
    )
    compile_phase_bag_model(model, learning_rate=args.learning_rate, energy_aux_weight=args.energy_aux_weight)

    monitor = "val_phase_head_loss"
    if float(args.rank_weight) > 0.0:
        monitor = "val_loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode="min",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=5e-5,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best.weights.h5"),
            monitor=monitor,
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=args.epochs,
        verbose=1,
        callbacks=callbacks,
    )
    hist_summary = history_summary(history)
    print("[train] param_count=", model_parameter_count(model))
    print("[train] final_history_summary=", hist_summary)

    write_json(output_dir / "history.json", history.history)
    write_json(output_dir / "history_summary.json", hist_summary)
    maybe_plot_history(output_dir / "history.png", history)

    eval_rows, curve_rows = evaluate_phase_curve_model(
        model,
        test_records,
        bag_size=args.bag_size,
        n_draws=args.eval_draws,
        max_nodes_per_batch=args.max_nodes_per_batch,
        max_directed_edges_per_batch=args.max_directed_edges_per_batch,
        seed=args.seed + 2026,
    )
    write_json(output_dir / "eval_rows.json", eval_rows)
    write_csv(output_dir / "eval_rows.csv", eval_rows)
    write_json(output_dir / "curve_rows.json", curve_rows)
    write_csv(output_dir / "curve_rows.csv", curve_rows)
    maybe_plot_record_curves(output_dir / "phase_curves.png", curve_rows)

    eval_seen_largest_rows = []
    seen_curve_rows = []
    if seen_largest_records:
        eval_seen_largest_rows, seen_curve_rows = evaluate_phase_curve_model(
            model,
            seen_largest_records,
            bag_size=args.bag_size,
            n_draws=args.eval_draws,
            max_nodes_per_batch=args.max_nodes_per_batch,
            max_directed_edges_per_batch=args.max_directed_edges_per_batch,
            seed=args.seed + 3030,
        )
        write_json(output_dir / "eval_seen_largest.json", eval_seen_largest_rows)
        write_csv(output_dir / "eval_seen_largest.csv", eval_seen_largest_rows)
        write_json(output_dir / "curve_seen_largest.json", seen_curve_rows)
        write_csv(output_dir / "curve_seen_largest.csv", seen_curve_rows)

    write_json(
        output_dir / "benchmark_summary.json",
        {
            "primary_eval": summarize_eval_rows(eval_rows),
            "seen_largest_eval": summarize_eval_rows(eval_seen_largest_rows),
        },
    )

    if not args.no_save_model:
        weights_path = output_dir / "phase_curve_best.weights.h5"
        model.save_weights(weights_path)
        print("[saved] best_weights", weights_path)

    print("[saved] outputs", output_dir)


if __name__ == "__main__":
    main()
