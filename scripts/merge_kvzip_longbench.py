#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.longbench import (
    build_summary_rows,
    format_markdown_summary,
    write_summary_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge paired LongBench GPU shards")
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _sort_details(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = sorted(
        (dict(row) for row in rows),
        key=lambda row: int(row.get("source_index", 10**12)),
    )
    source_indices = [row.get("source_index") for row in output]
    if len(source_indices) != len(set(source_indices)):
        raise ValueError(f"duplicate source indices across shards: {source_indices}")
    for sample_index, row in enumerate(output):
        row["sample_index"] = sample_index
    return output


def merge_payloads(payloads: list[dict[str, Any]], input_paths: list[Path]) -> dict[str, Any]:
    if not payloads:
        raise ValueError("at least one payload is required")
    first_meta = payloads[0].get("metadata", {})
    tasks = list(first_meta.get("tasks", []))
    methods = list(first_meta.get("methods", []))
    if not tasks or not methods:
        raise ValueError("shard metadata must contain tasks and methods")

    compatibility_fields = (
        "model",
        "data_dir",
        "longbench_e",
        "tasks",
        "methods",
        "scoring_backend",
        "coefficient_path",
        "budget_strategy",
        "eviction_execution",
        "distance_bucket_upper_bounds",
        "distance_feature_reduce",
        "coefficient_methods_loaded",
        "nnls_feature_reduce",
        "weighted_max_methods_loaded",
        "task_chat_template",
        "task_max_generation_tokens",
        "code_query_policy",
        "code_query_tokens",
    )
    compatibility_argument_fields = (
        "model",
        "data_dir",
        "coefficients",
        "tasks",
        "methods",
        "max_context_tokens",
        "code_query_tokens",
        "budget",
        "sink_size",
        "recent_size",
        "prefill_chunk_size",
        "kvzip_chunk_size",
        "scoring_backend",
        "dtype",
        "no_chat_template",
        "longbench_e",
    )
    first_arguments = first_meta.get("arguments", {})
    for shard_index, payload in enumerate(payloads[1:], start=1):
        metadata = payload.get("metadata", {})
        for field in compatibility_fields:
            if metadata.get(field) != first_meta.get(field):
                raise ValueError(
                    f"shard {shard_index} metadata mismatch for {field}: "
                    f"{metadata.get(field)!r} vs {first_meta.get(field)!r}"
                )
        arguments = metadata.get("arguments", {})
        for field in compatibility_argument_fields:
            if arguments.get(field) != first_arguments.get(field):
                raise ValueError(
                    f"shard {shard_index} argument mismatch for {field}: "
                    f"{arguments.get(field)!r} vs {first_arguments.get(field)!r}"
                )

    results: dict[str, dict[str, dict[str, Any]]] = {
        method: {} for method in methods
    }
    for method in methods:
        for task in tasks:
            details: list[dict[str, Any]] = []
            skipped_details: list[dict[str, Any]] = []
            requested_n = 0
            metric = ""
            for payload in payloads:
                result = payload.get("results", {}).get(method, {}).get(task)
                if result is None:
                    raise ValueError(f"shard is missing results for {method}/{task}")
                details.extend(result.get("details", []))
                skipped_details.extend(result.get("skipped_details", []))
                requested_n += int(result.get("requested_n", result.get("n", 0)))
                metric = str(result.get("metric", metric))
            details = _sort_details(details)
            skipped_details = _sort_details(skipped_details)
            scores = [float(row["score"]) for row in details]
            results[method][task] = {
                "score": float(np.mean(scores)) if scores else 0.0,
                "n": len(details),
                "metric": metric,
                "details": details,
                "requested_n": requested_n,
                "skipped": len(skipped_details),
                "skipped_details": skipped_details,
            }

    # The evaluator commits/skips whole samples, so identities must be paired.
    for task in tasks:
        expected = [
            row.get("fingerprint") for row in results[methods[0]][task]["details"]
        ]
        for method in methods[1:]:
            actual = [
                row.get("fingerprint") for row in results[method][task]["details"]
            ]
            if actual != expected:
                raise ValueError(f"merged methods are not paired for task {task}")

    metadata = dict(first_meta)
    metadata.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "merged_shards": [str(path.resolve()) for path in input_paths],
            "num_shards": len(payloads),
            "samples": sum(
                int(payloads[index].get("metadata", {}).get("arguments", {}).get("samples", 0))
                for index in range(len(payloads))
            ),
            "start_index": min(
                int(payload.get("metadata", {}).get("arguments", {}).get("start_index", 0))
                for payload in payloads
            ),
        }
    )
    return {"metadata": metadata, "results": results}


def write_outputs(output_path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    methods = list(payload["metadata"]["methods"])
    tasks = list(payload["metadata"]["tasks"])
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = build_summary_rows(payload["results"], tasks)
    write_summary_csv(output.with_suffix(".csv"), rows, methods)
    table = format_markdown_summary(rows, methods)
    output.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(table)


def main() -> None:
    args = parse_args()
    input_paths = [Path(value) for value in args.input]
    payloads = [
        json.loads(path.read_text(encoding="utf-8")) for path in input_paths
    ]
    merged = merge_payloads(payloads, input_paths)
    write_outputs(args.output, merged)
    print(f"saved merged metrics: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
