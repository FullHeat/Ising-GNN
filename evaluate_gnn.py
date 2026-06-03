#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from ising_gnn.dataset import discover_datasets
from ising_gnn.model import (
    model_parameter_count,
    require_tensorflow,
    set_global_seed,
    try_enable_gpu_memory_growth,
)
from train_gnn import (
    build_phase_bag_model,
    evaluate_phase_curve_model,
    maybe_plot_record_curves,
    summarize_eval_rows,
    write_csv,
    write_json,
)


def _slug(value: str) -> str:
    text = str(value).strip().lower()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        elif ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    result = "".join(out).strip("-")
    while "--" in result:
        result = result.replace("--", "-")
    return result or "eval"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained phase-curve GNN on Ising datasets.")
    parser.add_argument("--data_root", type=Path, required=True, help="Root with 2d/ and 3d/ dataset folders.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to .weights.h5 file.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where evaluation files will be written.")
    parser.add_argument("--target_mode", choices=["chi", "cv", "guess"], default="chi")
    parser.add_argument("--holdout_family", type=str, default="", help="If set, evaluate only this family.")
    parser.add_argument("--run_tag", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--bag_size", type=int, default=16)
    parser.add_argument("--eval_draws", type=int, default=16)
    parser.add_argument("--max_nodes_per_batch", type=int, default=1_200_000)
    parser.add_argument("--max_directed_edges_per_batch", type=int, default=5_000_000)

    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--edge_hidden_dim", type=int, default=64)
    parser.add_argument("--rank_weight", type=float, default=0.0)
    parser.add_argument("--rank_margin", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_parts = ["eval"]
    if args.run_tag:
        tag_parts.append(_slug(args.run_tag))
    if args.holdout_family:
        tag_parts.append(_slug(args.holdout_family))
    tag_parts.append(f"seed{args.seed}")
    output_dir = args.output_dir / f"{timestamp}_{'_'.join(tag_parts)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    require_tensorflow()
    try_enable_gpu_memory_growth()
    set_global_seed(args.seed)

    records = discover_datasets(args.data_root, target_mode=args.target_mode)
    if args.holdout_family:
        family = args.holdout_family.strip().lower()
        records = [record for record in records if record.family.lower() == family]
    records = sorted(records, key=lambda record: (record.domain, record.family, record.size_key))
    if not records:
        raise ValueError("No records were selected for evaluation")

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
    model.load_weights(args.weights)

    eval_rows, curve_rows = evaluate_phase_curve_model(
        model,
        records,
        bag_size=args.bag_size,
        n_draws=args.eval_draws,
        max_nodes_per_batch=args.max_nodes_per_batch,
        max_directed_edges_per_batch=args.max_directed_edges_per_batch,
        seed=args.seed + 2026,
    )

    summary = summarize_eval_rows(eval_rows)
    write_json(
        output_dir / "config.json",
        {
            "data_root": str(args.data_root),
            "weights": str(args.weights),
            "target_mode": args.target_mode,
            "holdout_family": args.holdout_family or None,
            "bag_size": int(args.bag_size),
            "eval_draws": int(args.eval_draws),
            "seed": int(args.seed),
            "hidden_dim": int(args.hidden_dim),
            "n_blocks": int(args.n_blocks),
            "dropout": float(args.dropout),
            "edge_hidden_dim": int(args.edge_hidden_dim),
            "rank_weight": float(args.rank_weight),
            "rank_margin": float(args.rank_margin),
            "param_count": int(model_parameter_count(model)),
        },
    )
    write_json(output_dir / "eval_rows.json", eval_rows)
    write_csv(output_dir / "eval_rows.csv", eval_rows)
    write_json(output_dir / "curve_rows.json", curve_rows)
    write_csv(output_dir / "curve_rows.csv", curve_rows)
    write_json(output_dir / "summary.json", summary)
    maybe_plot_record_curves(output_dir / "phase_curves.png", curve_rows)

    print("[eval] weights=", args.weights)
    print("[eval] records=", len(records))
    print("[eval] summary=", summary)
    print("[eval] outputs=", output_dir)


if __name__ == "__main__":
    main()
