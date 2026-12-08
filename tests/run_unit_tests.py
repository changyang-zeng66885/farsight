#!/usr/bin/env python3
"""Tiny zero-dependency runner for the plain-assert unit tests in this project."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    failures: list[str] = []
    passed = 0
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            failures.append(f"{path.name}: could not create import spec")
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            failures.append(f"{path.name}: import failed: {type(exc).__name__}: {exc}")
            continue
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_") or inspect.signature(function).parameters:
                continue
            try:
                function()
                passed += 1
                print(f"PASS {path.name}::{name}")
            except Exception as exc:
                failures.append(f"{path.name}::{name}: {type(exc).__name__}: {exc}")

    if failures:
        for failure in failures:
            print(f"FAIL {failure}", file=sys.stderr)
        raise SystemExit(1)
    print(f"\n{passed} tests passed")


if __name__ == "__main__":
    main()
