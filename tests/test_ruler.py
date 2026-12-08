from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

from kvzip_corr.ruler import (
    DEFAULT_RULER_TASKS,
    encode_ruler_query_agnostic_sample,
    load_ruler_data,
    score_prediction,
    summary_rows,
)


class CharacterTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "<user>" + messages[0]["content"] + "</user><assistant>"


def _decode(ids):
    return "".join(chr(token_id) for token_id in ids)


def test_ruler_query_agnostic_boundaries_for_all_task_families():
    tokenizer = CharacterTokenizer()
    samples = {
        "niah_single_1": (
            "A special magic number is hidden.\nHAYSTACK\nWhat is the special magic number for key mentioned in the provided text?",
            " The special magic number is",
        ),
        "vt": (
            "Memorize assignments.\nHAYSTACK\nQuestion: Find all variables assigned 123.",
            " Answer:",
        ),
        "cwe": (
            "Below is a numbered list.\nHAYSTACK\nQuestion: What are the common words?",
            " Answer:",
        ),
        "fwe": (
            "Read the coded text.\nHAYSTACK\nQuestion: What are the frequent words?",
            " Answer:",
        ),
        "qa_1": (
            "Answer from documents.\n\nHAYSTACK\n\nAnswer the question based on the given documents. Only answer.\n\nQuestion: Who?",
            " Answer:",
        ),
    }
    for task, (prompt, answer_prefix) in samples.items():
        item = {
            "index": 7,
            "input": prompt,
            "outputs": ["answer"],
            "answer_prefix": answer_prefix,
            "_eval_source_index": 3,
            "_eval_fingerprint": "abc",
        }
        encoded = encode_ruler_query_agnostic_sample(tokenizer, task, item)
        context = _decode(encoded.context_ids)
        question = _decode(encoded.question_prompt_ids)
        assert "HAYSTACK" in context
        assert "Question" not in context and "What is the special" not in context
        assert answer_prefix in question
        assert "<assistant>" in question
        assert encoded.metadata["source_index"] == 3
        assert not encoded.metadata["context_truncated"]


def test_ruler_context_cap_is_explicit_and_preserves_both_ends():
    tokenizer = CharacterTokenizer()
    item = {
        "input": "Instruction\n" + "x" * 100 + "\nQuestion: Find variables.",
        "outputs": ["A"],
        "answer_prefix": " Answer:",
    }
    encoded = encode_ruler_query_agnostic_sample(
        tokenizer, "vt", item, use_chat_template=False, max_context_tokens=20
    )
    assert len(encoded.context_ids) == 20
    assert encoded.metadata["context_truncated"]
    context = _decode(encoded.context_ids)
    assert context.startswith("Instructio")
    assert context.endswith("x" * 10)


def test_ruler_official_metrics():
    assert score_prediction("niah_multivalue", "values: RED and blue", ["red", "blue"]) == 1.0
    assert score_prediction("niah_multivalue", "only RED", ["red", "blue"]) == 0.5
    assert score_prediction("qa_1", "the answer is Paris", ["London", "Paris"]) == 1.0
    assert score_prediction("qa_2", "unknown", ["London", "Paris"]) == 0.0


def test_ruler_loader_supports_official_layout_and_fingerprints():
    with tempfile.TemporaryDirectory() as directory:
        task_dir = Path(directory) / "vt"
        task_dir.mkdir()
        records = [
            {"index": index, "input": f"input {index}", "outputs": [str(index)]}
            for index in range(3)
        ]
        (task_dir / "validation.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        loaded = load_ruler_data(directory, "vt", samples=2, start_index=1)
        assert [record["index"] for record in loaded] == [1, 2]
        assert loaded[0]["_eval_source_index"] == 1
        assert len(loaded[0]["_eval_fingerprint"]) == 64


def test_ruler_summary_is_macro_average_over_tasks():
    tasks = list(DEFAULT_RULER_TASKS[:2])
    results = {
        "a": {tasks[0]: {"score": 100.0}, tasks[1]: {"score": 50.0}},
        "b": {tasks[0]: {"score": 20.0}, tasks[1]: {"score": 40.0}},
    }
    rows = summary_rows(results, tasks, ["a", "b"])
    assert rows[-1]["task"] == "AVG"
    assert rows[-1]["a"] == 75.0
    assert rows[-1]["b"] == 30.0


def test_ruler_merger_accepts_a_single_selected_backend():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "merge_ruler_outputs.py"
    spec = importlib.util.spec_from_file_location("merge_ruler_outputs", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    metadata = {
        "benchmark": "NVIDIA/RULER",
        "protocol": "test",
        "model": {"config_sha256": "model"},
        "data_dir": "/data",
        "tasks": ["vt"],
        "methods": ["fullcache"],
        "samples": 1,
        "start_index": 0,
        "subset": "validation",
        "context_length": 4096,
        "budget": 1024,
        "budget_strategy": "global_non_uniform",
        "sink_size": 32,
        "recent_size": 256,
        "query_agnostic_boundary": "after_haystack_before_question",
        "chat_template": True,
        "generation": "greedy_argmax_do_sample_false",
        "task_max_generation_tokens": {"vt": 30},
        "backend": "kvzip",
    }
    payload = {
        "metadata": metadata,
        "results": {
            "fullcache": {
                "vt": {"score": 100.0, "n": 1, "metric": "string_match"}
            }
        },
    }
    merged = module.merge_payloads([payload], [Path("fullcache.json")])
    assert merged["metadata"]["methods"] == ["fullcache"]
    assert merged["metadata"]["backend"] == "merged"


def test_ruler_sample_shards_are_sorted_and_reduced_exactly():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "merge_ruler_shards.py"
    spec = importlib.util.spec_from_file_location("merge_ruler_shards", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def payload(start, scores):
        details = [
            {"source_index": start + offset, "fingerprint": f"fp-{start + offset}"}
            for offset in range(len(scores))
        ]
        result = {
            "score": round(100.0 * sum(scores) / len(scores), 2),
            "metric": "string_match_all",
            "n": len(scores),
            "null_predictions": 0,
            "predictions": [f"p-{row['source_index']}" for row in details],
            "references": [[f"r-{row['source_index']}"] for row in details],
            "sample_scores": scores,
            "details": details,
            "requested_n": len(scores),
            "skipped": 0,
            "skipped_details": [],
        }
        return {
            "metadata": {
                "benchmark": "NVIDIA/RULER",
                "backend": "kvzip",
                "model": {"config_sha256": "model"},
                "tasks": ["vt"],
                "methods": ["fullcache"],
                "samples": len(scores),
                "start_index": start,
                "created_at": f"time-{start}",
            },
            "results": {"fullcache": {"vt": result}},
        }

    merged = module.merge_payloads(
        [payload(2, [1.0]), payload(0, [0.0, 1.0])],
        [Path("shard-1.json"), Path("shard-0.json")],
    )
    result = merged["results"]["fullcache"]["vt"]
    assert merged["metadata"]["sample_parallel"]
    assert merged["metadata"]["samples"] == 3
    assert merged["metadata"]["start_index"] == 0
    assert result["score"] == 66.67
    assert result["predictions"] == ["p-0", "p-1", "p-2"]
    assert [row["source_index"] for row in result["details"]] == [0, 1, 2]
