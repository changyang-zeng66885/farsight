#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvzip_corr.ruler import format_markdown, summary_rows, write_outputs  # noqa: E402


COMPATIBILITY_FIELDS = (
    "benchmark",
    "protocol",
    "model",
    "data_dir",
    "tasks",
    "samples",
    "start_index",
    "subset",
    "context_length",
    "budget",
    "budget_strategy",
    "sink_size",
    "recent_size",
    "query_agnostic_boundary",
    "chat_template",
    "generation",
    "task_max_generation_tokens",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge compatible RULER method outputs")
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def merge_payloads(payloads: list[dict[str, Any]], paths: list[Path]) -> dict[str, Any]:
    if not payloads:
        raise ValueError("at least one input is required")
    first = payloads[0]["metadata"]
    methods: list[str] = []
    results: dict[str, Any] = {}
    backends: list[dict[str, Any]] = []
    for index, (payload, path) in enumerate(zip(payloads, paths)):
        metadata = payload.get("metadata", {})
        for field in COMPATIBILITY_FIELDS:
            if metadata.get(field) != first.get(field):
                raise ValueError(
                    f"incompatible input {path}: metadata field {field!r} differs "
                    f"from {paths[0]}"
                )
        input_methods = list(metadata.get("methods", []))
        if not input_methods:
            raise ValueError(f"input {path} has no methods")
        for method in input_methods:
            if method in results:
                raise ValueError(f"duplicate method {method!r} in {path}")
            method_results = payload.get("results", {}).get(method)
            if method_results is None:
                raise ValueError(f"input {path} has no results for {method!r}")
            missing = sorted(set(first["tasks"]).difference(method_results))
            if missing:
                raise ValueError(f"input {path}, method {method!r} misses tasks {missing}")
            methods.append(method)
            results[method] = method_results
        backends.append(
            {
                "input": str(path.resolve()),
                "backend": metadata.get("backend"),
                "methods": input_methods,
                "index": index,
            }
        )
    metadata = {
        **first,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backend": "merged",
        "methods": methods,
        "source_backends": backends,
    }
    return {"metadata": metadata, "results": results}


def main() -> None:
    args = parse_args()
    paths = [Path(value) for value in args.input]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    merged = merge_payloads(payloads, paths)
    write_outputs(args.output, merged)
    methods = merged["metadata"]["methods"]
    tasks = merged["metadata"]["tasks"]
    rows = summary_rows(merged["results"], tasks, methods)
    print(format_markdown(rows, methods))
    print(f"saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
