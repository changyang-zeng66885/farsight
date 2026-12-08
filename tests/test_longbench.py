import importlib.util
import json
import tempfile
from pathlib import Path

from kvzip_corr.longbench import (
    CODE_COMPLETION_CUE,
    DEFAULT_CODE_QUERY_TOKENS,
    DEFAULT_DATASETS,
    TASK_PROMPTS,
    TASK_MAX_GEN,
    build_summary_rows,
    classification_score,
    encode_longbench_query_agnostic_sample,
    evaluate_predictions,
    load_longbench_data,
    qa_f1_score,
    retrieval_score,
    should_apply_chat_template,
)


ROOT = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    eos_token_id = 0

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        **kwargs,
    ):
        result = {"input_ids": [ord(character) for character in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (index, index + 1) for index in range(len(text))
            ]
        return result

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        assert not tokenize
        assert add_generation_prompt
        assert enable_thinking is False
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token_id) for token_id in token_ids)


def test_default_tasks_are_requested_non_e_subset():
    assert DEFAULT_DATASETS == [
        "qasper",
        "multifieldqa_en",
        "hotpotqa",
        "2wikimqa",
    ]
    assert TASK_MAX_GEN["qasper"] == 128
    assert TASK_MAX_GEN["multifieldqa_en"] == 64
    assert TASK_MAX_GEN["hotpotqa"] == 32
    assert TASK_MAX_GEN["2wikimqa"] == 32


def test_official_chat_template_policy():
    assert should_apply_chat_template("qasper")
    assert not should_apply_chat_template("trec")
    assert not should_apply_chat_template("qasper", use_chat_template=False)


def test_query_agnostic_encoding_splits_at_context_placeholder_end():
    tokenizer = CharacterTokenizer()
    item = {
        "context": "CONTEXT-BODY",
        "input": "QUESTION-TEXT",
        "answers": ["answer"],
        "_eval_source_index": 7,
        "_eval_fingerprint": "fingerprint",
    }
    encoded = encode_longbench_query_agnostic_sample(
        tokenizer,
        "multifieldqa_en",
        item,
        max_context_tokens=10000,
        use_chat_template=True,
    )
    context = tokenizer.decode(encoded.context_ids)
    question = tokenizer.decode(encoded.question_prompt_ids)
    assert context.startswith("<user>Read the following text")
    assert context.endswith("CONTEXT-BODY")
    assert "QUESTION-TEXT" not in context
    assert "QUESTION-TEXT" in question
    assert question.endswith("</user><assistant>")
    assert encoded.metadata["question_split"] == "task_context_placeholder_end"
    assert encoded.metadata["chat_template"] is True


def test_code_tasks_use_same_fixed_token_suffix_query():
    tokenizer = CharacterTokenizer()
    for task in ("lcc", "repobench-p"):
        item = {
            "context": "ABCDEFGHIJ" if task == "lcc" else "ABCDE",
            "input": "" if task == "lcc" else "FGHIJ",
            "answers": ["answer"],
        }
        encoded = encode_longbench_query_agnostic_sample(
            tokenizer,
            task,
            item,
            max_context_tokens=10000,
            use_chat_template=True,
            code_query_tokens=7,
        )
        reusable_context = tokenizer.decode(encoded.context_ids)
        query = tokenizer.decode(encoded.question_prompt_ids)
        prompt = TASK_PROMPTS[task].format(**item)
        assert reusable_context.endswith("ABC")
        assert query.startswith("DEFGHIJ" + CODE_COMPLETION_CUE)
        assert reusable_context + query == prompt
        assert (
            encoded.metadata["question_split"]
            == "last_code_tokens_before_completion_cue"
        )
        assert encoded.metadata["code_query_tokens_requested"] == 7
        assert encoded.metadata["code_query_tokens"] == 7
        assert encoded.metadata["code_tokens_before_completion_cue"] == 10


def test_code_query_defaults_to_512_and_caps_at_available_code():
    tokenizer = CharacterTokenizer()
    assert DEFAULT_CODE_QUERY_TOKENS == 512
    for code in ("A" * 600, "XYZ"):
        item = {
            "context": code,
            "input": "",
            "answers": ["answer"],
        }
        encoded = encode_longbench_query_agnostic_sample(
            tokenizer,
            "lcc",
            item,
            max_context_tokens=10000,
            use_chat_template=False,
        )
        expected = min(DEFAULT_CODE_QUERY_TOKENS, len(code))
        assert encoded.metadata["code_query_tokens"] == expected
        query = tokenizer.decode(encoded.question_prompt_ids)
        assert query.startswith(
            code[-expected:] + CODE_COMPLETION_CUE
        )
        prompt = TASK_PROMPTS["lcc"].format(**item)
        assert tokenizer.decode(encoded.context_ids) + query == prompt


def test_code_query_is_extracted_before_reusable_context_truncation():
    tokenizer = CharacterTokenizer()
    item = {
        "context": "A" * 60,
        "input": "B" * 10,
        "answers": ["answer"],
    }
    encoded = encode_longbench_query_agnostic_sample(
        tokenizer,
        "repobench-p",
        item,
        max_context_tokens=20,
        use_chat_template=False,
        code_query_tokens=8,
    )
    query = tokenizer.decode(encoded.question_prompt_ids)
    assert len(encoded.context_ids) == 20
    assert encoded.metadata["context_truncated"] is True
    assert encoded.metadata["code_query_tokens"] == 8
    assert query.startswith("B" * 8 + CODE_COMPLETION_CUE)


def test_context_middle_truncation_keeps_exact_budget():
    tokenizer = CharacterTokenizer()
    item = {
        "context": "X" * 1000,
        "input": "question",
        "answers": ["answer"],
    }
    encoded = encode_longbench_query_agnostic_sample(
        tokenizer,
        "hotpotqa",
        item,
        max_context_tokens=80,
        use_chat_template=False,
    )
    assert len(encoded.context_ids) == 80
    assert encoded.metadata["context_truncated"] is True
    assert len(encoded.question_prompt_ids) > 0


def test_official_metrics_and_multi_ground_truth_max():
    assert qa_f1_score("The Paris", "Paris") == 1.0
    assert classification_score(
        "The answer is sports", "sports", all_classes=["world", "sports"]
    ) == 1.0
    assert retrieval_score("Paragraph 3", "Paragraph 3") == 1.0
    item = {
        "answers": ["wrong answer", "Paris"],
        "all_classes": [],
        "_eval_source_index": 0,
        "_eval_fingerprint": "fp",
    }
    result = evaluate_predictions("qasper", ["Paris"], [item])
    assert result["score"] == 1.0
    assert result["metric"] == "F1"


def test_loader_uses_non_e_file_and_stable_source_indices():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "qasper.jsonl"
        records = [
            {"context": f"c{index}", "input": "q", "answers": ["a"]}
            for index in range(3)
        ]
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        loaded = load_longbench_data(directory, "qasper", samples=2, start_index=1)
    assert [item["_eval_source_index"] for item in loaded] == [1, 2]
    assert all(len(item["_eval_fingerprint"]) == 20 for item in loaded)


def test_summary_requires_paired_method_counts():
    results = {
        "fullcache": {"qasper": {"n": 1, "score": 0.5}},
        "kvzip_max": {"qasper": {"n": 2, "score": 0.4}},
    }
    try:
        build_summary_rows(results, ["qasper"])
    except ValueError as exception:
        assert "unpaired" in str(exception)
    else:
        raise AssertionError("unpaired method counts must be rejected")


def test_shard_merger_preserves_pairing_and_recomputes_macro_score():
    script = ROOT / "scripts" / "merge_kvzip_longbench.py"
    spec = importlib.util.spec_from_file_location("merge_kvzip_longbench", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def payload(source_index, score):
        result = {
            "score": score,
            "n": 1,
            "metric": "F1",
            "requested_n": 1,
            "skipped": 0,
            "skipped_details": [],
            "details": [
                {
                    "source_index": source_index,
                    "fingerprint": f"fp-{source_index}",
                    "score": score,
                }
            ],
        }
        metadata = {
            "tasks": ["qasper"],
            "methods": ["fullcache", "kvzip_max"],
            "model": {"config_sha256": "model"},
            "data_dir": "/data",
            "longbench_e": False,
            "coefficient_path": "/coef",
            "budget_strategy": "global_non_uniform",
            "eviction_execution": "packed",
            "distance_bucket_upper_bounds": [1],
            "task_chat_template": {"qasper": True},
            "task_max_generation_tokens": {"qasper": 128},
            "arguments": {"samples": 1, "start_index": source_index},
        }
        return {
            "metadata": metadata,
            "results": {
                "fullcache": {"qasper": dict(result)},
                "kvzip_max": {"qasper": dict(result)},
            },
        }

    merged = module.merge_payloads(
        [payload(1, 0.25), payload(0, 0.75)],
        [Path("shard1.json"), Path("shard0.json")],
    )
    result = merged["results"]["fullcache"]["qasper"]
    assert result["n"] == 2
    assert result["score"] == 0.5
    assert [row["source_index"] for row in result["details"]] == [0, 1]
