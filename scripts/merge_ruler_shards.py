#!/usr/bin/env python3
"""Merge sample-parallel RULER shards from one evaluation backend."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.ruler import write_outputs  # noqa: E402


SHARD_VARIANT_FIELDS = {"created_at", "samples", "start_index"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _stable_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metadata.items()
        if key not in SHARD_VARIANT_FIELDS
    }


def _source_index(row: dict[str, Any]) -> int:
    value = row.get("source_index")
    if value is None:
        raise ValueError("RULER shard detail has no source_index")
    return int(value)


def _merge_result(
    payloads: list[dict[str, Any]],
    method: str,
    task: str,
    expected_indices: list[int],
) -> dict[str, Any]:
    records: list[tuple[int, str, list[Any], float, dict[str, Any]]] = []
    skipped_details: list[dict[str, Any]] = []
    requested_n = 0
    metrics: set[str] = set()

    for payload in payloads:
        result = payload.get("results", {}).get(method, {}).get(task)
        if result is None:
            raise ValueError(f"shard is missing results for {method}/{task}")
        predictions = list(result.get("predictions", []))
        references = list(result.get("references", []))
        sample_scores = list(result.get("sample_scores", []))
        details = list(result.get("details", []))
        lengths = {len(predictions), len(references), len(sample_scores), len(details)}
        if len(lengths) != 1 or len(details) != int(result.get("n", len(details))):
            raise ValueError(f"inconsistent result arrays for {method}/{task}")
        for prediction, reference, score, detail in zip(
            predictions, references, sample_scores, details
        ):
            detail = dict(detail)
            records.append(
                (
                    _source_index(detail),
                    str(prediction),
                    list(reference),
                    float(score),
                    detail,
                )
            )
        skipped_details.extend(dict(row) for row in result.get("skipped_details", []))
        requested_n += int(result.get("requested_n", len(details)))
        metrics.add(str(result.get("metric", "")))

    records.sort(key=lambda record: record[0])
    skipped_details.sort(key=_source_index)
    evaluated_indices = [record[0] for record in records]
    skipped_indices = [_source_index(row) for row in skipped_details]
    observed_indices = sorted([*evaluated_indices, *skipped_indices])
    if len(observed_indices) != len(set(observed_indices)):
        raise ValueError(f"duplicate source indices for {method}/{task}")
    if observed_indices != expected_indices or requested_n != len(expected_indices):
        raise ValueError(
            f"incomplete shard coverage for {method}/{task}: "
            f"observed={observed_indices}, expected={expected_indices}, "
            f"requested_n={requested_n}"
        )
    if len(metrics) != 1:
        raise ValueError(f"metric mismatch across shards for {method}/{task}: {metrics}")

    predictions = [record[1] for record in records]
    references = [record[2] for record in records]
    sample_scores = [record[3] for record in records]
    details = [record[4] for record in records]
    score = 100.0 * sum(sample_scores) / len(sample_scores) if sample_scores else 0.0
    return {
        "score": round(score, 2),
        "metric": metrics.pop(),
        "n": len(records),
        "null_predictions": sum(not prediction.strip() for prediction in predictions),
        "predictions": predictions,
        "references": references,
        "sample_scores": sample_scores,
        "details": details,
        "requested_n": requested_n,
        "skipped": len(skipped_details),
        "skipped_details": skipped_details,
    }


def merge_payloads(
    payloads: list[dict[str, Any]], paths: list[Path]
) -> dict[str, Any]:
    if not payloads:
        raise ValueError("at least one shard is required")
    if len(payloads) != len(paths):
        raise ValueError("payload and path counts differ")
    first = payloads[0].get("metadata", {})
    tasks = list(first.get("tasks", []))
    methods = list(first.get("methods", []))
    if not tasks or not methods:
        raise ValueError("shard metadata must contain tasks and methods")

    stable = _stable_metadata(first)
    ranges: list[tuple[int, int]] = []
    for index, payload in enumerate(payloads):
        metadata = payload.get("metadata", {})
        if _stable_metadata(metadata) != stable:
            raise ValueError(f"incompatible RULER shard metadata in {paths[index]}")
        start = int(metadata.get("start_index", 0))
        samples = int(metadata.get("samples", 0))
        if start < 0 or samples <= 0:
            raise ValueError(f"invalid shard range in {paths[index]}")
        ranges.append((start, start + samples))

    ranges.sort()
    merged_start = ranges[0][0]
    expected_start = merged_start
    for start, end in ranges:
        if start != expected_start:
            raise ValueError(f"RULER shard ranges are not contiguous: {ranges}")
        expected_start = end
    merged_samples = expected_start - merged_start
    expected_indices = list(range(merged_start, expected_start))

    results = {
        method: {
            task: _merge_result(payloads, method, task, expected_indices)
            for task in tasks
        }
        for method in methods
    }
    metadata = {
        **first,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "samples": merged_samples,
        "start_index": merged_start,
        "sample_parallel": True,
        "num_shards": len(payloads),
        "merged_shards": [str(path.resolve()) for path in paths],
    }
    return {"metadata": metadata, "results": results}


def main() -> None:
    args = parse_args()
    paths = [Path(value) for value in args.input]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    merged = merge_payloads(payloads, paths)
    write_outputs(args.output, merged)
    print(f"saved merged RULER shards: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
