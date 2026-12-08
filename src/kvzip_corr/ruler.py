from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


# NVIDIA/RULER's original 13-task synthetic suite.
DEFAULT_RULER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)

TASK_FAMILIES = {
    **{task: "niah" for task in DEFAULT_RULER_TASKS if task.startswith("niah_")},
    "vt": "variable_tracking",
    "cwe": "common_words_extraction",
    "fwe": "freq_words_extraction",
    "qa_1": "qa",
    "qa_2": "qa",
}

# Values from NVIDIA/RULER scripts/data/synthetic/constants.py.
TASK_MAX_GEN = {
    **{task: 128 for task in DEFAULT_RULER_TASKS if task.startswith("niah_")},
    "vt": 30,
    "cwe": 120,
    "fwe": 50,
    "qa_1": 32,
    "qa_2": 32,
}

_NIAH_QUERY = re.compile(
    r"\nWhat (?:are all|is) the special magic (?:numbers?|uuids?|words?) for ",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class RulerQueryAgnosticEncoding:
    context_ids: list[int]
    question_prompt_ids: list[int]
    metadata: dict[str, Any]


def task_family(task: str) -> str:
    try:
        return TASK_FAMILIES[task]
    except KeyError as exc:
        raise ValueError(
            f"unknown RULER task {task!r}; choose from {list(DEFAULT_RULER_TASKS)}"
        ) from exc


def sample_fingerprint(task: str, item: dict[str, Any]) -> str:
    stable = {key: value for key, value in item.items() if not key.startswith("_eval_")}
    encoded = json.dumps(
        {"task": task, "sample": stable},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_task_file(data_dir: str | Path, task: str, subset: str = "validation") -> Path:
    root = Path(data_dir)
    candidates = (
        root / task / f"{subset}.jsonl",
        root / f"{task}.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"RULER data for {task!r} was not found. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def load_ruler_data(
    data_dir: str | Path,
    task: str,
    samples: int,
    start_index: int = 0,
    subset: str = "validation",
) -> list[dict[str, Any]]:
    task_family(task)
    if samples <= 0:
        raise ValueError("samples must be positive")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    path = resolve_task_file(data_dir, task, subset)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index < start_index:
                continue
            if len(records) >= samples:
                break
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            if not isinstance(item.get("input"), str):
                raise ValueError(f"{path}:{source_index + 1} has no string 'input'")
            outputs = item.get("outputs")
            if not isinstance(outputs, list) or not outputs:
                raise ValueError(f"{path}:{source_index + 1} has no non-empty 'outputs'")
            record = dict(item)
            record["_eval_source_index"] = source_index
            record["_eval_fingerprint"] = sample_fingerprint(task, item)
            records.append(record)
    if len(records) != samples:
        raise ValueError(
            f"requested {samples} {task} samples from index {start_index}, "
            f"but {path} supplied {len(records)}"
        )
    return records


def _question_start(task: str, prompt: str) -> int:
    family = task_family(task)
    if family == "niah":
        matches = list(_NIAH_QUERY.finditer(prompt))
        if not matches:
            raise ValueError(f"could not locate NIAH question boundary for {task}")
        return matches[-1].start()
    if family in {"variable_tracking", "common_words_extraction", "freq_words_extraction"}:
        boundary = prompt.rfind("\nQuestion:")
        if boundary < 0:
            raise ValueError(f"could not locate Question boundary for {task}")
        return boundary
    if family == "qa":
        marker = "\n\nAnswer the question based on the given documents."
        boundary = prompt.rfind(marker)
        if boundary < 0:
            raise ValueError(f"could not locate QA question boundary for {task}")
        return boundary
    raise AssertionError(f"unhandled RULER family: {family}")


def _apply_chat_template(tokenizer, marked_prompt: str) -> str:
    messages = [{"role": "user", "content": marked_prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _tokenize_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("query-agnostic RULER splitting requires a fast tokenizer")
    return list(encoded["input_ids"]), [(int(a), int(b)) for a, b in offsets]


def encode_ruler_query_agnostic_sample(
    tokenizer,
    task: str,
    item: dict[str, Any],
    *,
    use_chat_template: bool = True,
    max_context_tokens: int | None = None,
) -> RulerQueryAgnosticEncoding:
    """Render an official RULER record and split immediately before its query.

    Stage I contains instructions plus the synthetic haystack. Stage II contains
    the question, chat-template assistant prefix, and RULER answer prefix. This
    preserves the project's query-agnostic eviction boundary.
    """

    prompt = item["input"]
    query_start = _question_start(task, prompt)
    marker = "<<<RULER_QUERY_START>>>"
    if marker in prompt:
        raise ValueError("RULER input unexpectedly contains the internal split marker")
    marked = prompt[:query_start] + marker + prompt[query_start:]
    rendered = _apply_chat_template(tokenizer, marked) if use_chat_template else marked
    marker_start = rendered.find(marker)
    if marker_start < 0:
        raise ValueError(f"chat template removed the RULER split marker for {task}")
    answer_prefix = item.get("answer_prefix", "")
    if not isinstance(answer_prefix, str):
        raise ValueError("RULER answer_prefix must be a string")
    rendered = rendered[:marker_start] + rendered[marker_start + len(marker) :] + answer_prefix
    prompt_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
    context_token_count = 0
    for _start, end in offsets:
        if end <= marker_start:
            context_token_count += 1
        else:
            break
    if context_token_count <= 0 or context_token_count >= len(prompt_ids):
        raise ValueError(
            f"RULER {task} source_index={item.get('_eval_source_index')}: "
            "invalid context/question token split"
        )
    context_ids = prompt_ids[:context_token_count]
    question_prompt_ids = prompt_ids[context_token_count:]
    original_context_tokens = len(context_ids)
    context_truncated = False
    if max_context_tokens is not None and len(context_ids) > max_context_tokens:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        left = max_context_tokens // 2
        right = max_context_tokens - left
        context_ids = context_ids[:left] + context_ids[-right:]
        context_truncated = True
    metadata = {
        "task": task,
        "task_family": task_family(task),
        "source_index": item.get("_eval_source_index"),
        "sample_id": item.get("index"),
        "fingerprint": item.get("_eval_fingerprint"),
        "context_tokens": len(context_ids),
        "question_prompt_tokens": len(question_prompt_ids),
        "prompt_tokens": len(context_ids) + len(question_prompt_ids),
        "original_context_tokens": original_context_tokens,
        "context_truncated": context_truncated,
        "declared_length": item.get("length"),
        "answer_token_position": item.get("token_position_answer"),
        "question_split": "official_task_query_boundary",
        "chat_template": bool(use_chat_template),
    }
    return RulerQueryAgnosticEncoding(context_ids, question_prompt_ids, metadata)


def score_prediction(task: str, prediction: str, references: list[Any]) -> float:
    pred = prediction.strip().lower()
    refs = [str(reference).lower() for reference in references]
    if not refs:
        raise ValueError("RULER sample has no references")
    matches = [1.0 if reference in pred else 0.0 for reference in refs]
    if task_family(task) == "qa":
        return max(matches)
    return sum(matches) / len(matches)


def evaluate_predictions(
    task: str,
    predictions: list[str],
    items: list[dict[str, Any]],
    details: list[dict[str, Any]],
) -> dict[str, Any]:
    if not (len(predictions) == len(items) == len(details)):
        raise ValueError("predictions, items, and details must have equal lengths")
    sample_scores = [
        score_prediction(task, prediction, item["outputs"])
        for prediction, item in zip(predictions, items)
    ]
    score = 100.0 * sum(sample_scores) / len(sample_scores) if sample_scores else 0.0
    return {
        "score": round(score, 2),
        "metric": "string_match_part" if task_family(task) == "qa" else "string_match_all",
        "n": len(predictions),
        "null_predictions": sum(not prediction.strip() for prediction in predictions),
        "predictions": predictions,
        "references": [item["outputs"] for item in items],
        "sample_scores": sample_scores,
        "details": details,
    }


def summary_rows(
    results: dict[str, dict[str, dict[str, Any]]],
    tasks: Iterable[str],
    methods: Iterable[str],
) -> list[dict[str, Any]]:
    tasks = list(tasks)
    methods = list(methods)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        row: dict[str, Any] = {"task": task, "family": task_family(task)}
        for method in methods:
            row[method] = results.get(method, {}).get(task, {}).get("score")
        rows.append(row)
    average: dict[str, Any] = {"task": "AVG", "family": "macro_13_tasks"}
    for method in methods:
        values = [row[method] for row in rows if row.get(method) is not None]
        average[method] = round(sum(values) / len(values), 2) if values else None
    rows.append(average)
    return rows


def format_markdown(rows: list[dict[str, Any]], methods: Iterable[str]) -> str:
    methods = list(methods)
    columns = ["task", "family", *methods]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column)
            values.append("" if value is None else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_outputs(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    methods = list(payload["metadata"]["methods"])
    tasks = list(payload["metadata"]["tasks"])
    rows = summary_rows(payload["results"], tasks, methods)
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "family", *methods])
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".md").write_text(
        format_markdown(rows, methods) + "\n", encoding="utf-8"
    )
