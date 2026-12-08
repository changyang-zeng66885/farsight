from __future__ import annotations

import csv
import hashlib
import json
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


# LongBench (not LongBench-E) is the default everywhere in this module.
ALL_DATASETS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "dureader",
    "gov_report",
    "qmsum",
    "multi_news",
    "vcsum",
    "trec",
    "triviaqa",
    "samsum",
    "lsht",
    "passage_count",
    "passage_retrieval_en",
    "passage_retrieval_zh",
    "lcc",
    "repobench-p",
]
DEFAULT_DATASETS = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa"]
CODE_TASKS = frozenset({"lcc", "repobench-p"})
CODE_COMPLETION_CUE = "Next line of code:\n"
DEFAULT_CODE_QUERY_TOKENS = 512


# Values from the official LongBench config/dataset2maxlen.json.
TASK_MAX_GEN = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "dureader": 128,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "vcsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "lsht": 64,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32,
    "lcc": 64,
    "repobench-p": 64,
}


# Values from the official LongBench config/dataset2prompt.json. Keep spelling
# and whitespace intact because they are part of the benchmark prompt.
TASK_PROMPTS = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": 'You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:',
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结一下在这次会议中做出了什么决定。\n会议记录：\n{context}\n\n会议记录总结：",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "lsht": "请判断下面新闻的类别，需要输出的回答为world, sports, business, sci/tech 中的一个。\n\n{context}\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": 'Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like "Paragraph 1", "Paragraph 2", etc.\n\nThe answer is: ',
    "passage_retrieval_zh": '以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是"段落1"，"段落2"等格式\n\n答案是：',
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
}


# This follows the official LongBench chat-model evaluation policy used by the
# reference project. Few-shot/classification and code tasks remain raw prompts.
NO_CHAT_TASKS = frozenset(
    {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
)


def should_apply_chat_template(task: str, use_chat_template: bool = True) -> bool:
    if task not in ALL_DATASETS:
        raise ValueError(f"unknown LongBench task: {task}")
    return bool(use_chat_template and task not in NO_CHAT_TASKS)


@dataclass(frozen=True)
class LongBenchQueryAgnosticEncoding:
    context_ids: list[int]
    question_prompt_ids: list[int]
    metadata: dict[str, Any]


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def remove_punctuation(value: str) -> str:
        return "".join(ch for ch in value if ch not in set(string.punctuation))

    return " ".join(remove_articles(remove_punctuation(text.lower())).split())


def _f1_score(prediction_tokens: list[str], ground_truth_tokens: list[str]) -> float:
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return float((2 * precision * recall) / (precision + recall))


def qa_f1_score(prediction: str, ground_truth: str, **_: Any) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)
    return _f1_score(prediction_tokens, ground_truth_tokens)


def _tokenize_zh(text: str) -> list[str]:
    text = re.sub(r"\s+", "", text)
    return [ch for ch in text if ch not in set(string.punctuation)]


def qa_f1_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    prediction_tokens = _tokenize_zh(prediction)
    ground_truth_tokens = _tokenize_zh(ground_truth)
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)
    return _f1_score(prediction_tokens, ground_truth_tokens)


def _lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for column, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[-1]))
        previous = current
    return previous[-1]


def _rouge_l_from_tokens(prediction: list[str], ground_truth: list[str]) -> float:
    if not prediction or not ground_truth:
        return 0.0
    lcs = _lcs_length(prediction, ground_truth)
    precision = lcs / len(prediction)
    recall = lcs / len(ground_truth)
    if precision + recall == 0:
        return 0.0
    return float((2 * precision * recall) / (precision + recall))


def rouge_score(prediction: str, ground_truth: str, **_: Any) -> float:
    try:
        from rouge import Rouge

        scores = Rouge().get_scores([prediction], [ground_truth], avg=True)
        return float(scores["rouge-l"]["f"])
    except Exception:
        return _rouge_l_from_tokens(prediction.split(), ground_truth.split())


def rouge_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    return _rouge_l_from_tokens(_tokenize_zh(prediction), _tokenize_zh(ground_truth))


def classification_score(prediction: str, ground_truth: str, **kwargs: Any) -> float:
    matched = [name for name in kwargs.get("all_classes", []) if name in prediction]
    for term in list(matched):
        if term in ground_truth and term != ground_truth:
            matched.remove(term)
    return float(1.0 / len(matched)) if ground_truth in matched else 0.0


def retrieval_score(prediction: str, ground_truth: str, **_: Any) -> float:
    match = re.search(r"Paragraph (\d+)", ground_truth)
    if match is None:
        return 0.0
    numbers = re.findall(r"\d+", prediction)
    return (
        float(sum(number == match.group(1) for number in numbers) / len(numbers))
        if numbers
        else 0.0
    )


def retrieval_zh_score(prediction: str, ground_truth: str, **_: Any) -> float:
    match = re.search(r"段落(\d+)", ground_truth)
    if match is None:
        return 0.0
    numbers = re.findall(r"\d+", prediction)
    return (
        float(sum(number == match.group(1) for number in numbers) / len(numbers))
        if numbers
        else 0.0
    )


def count_score(prediction: str, ground_truth: str, **_: Any) -> float:
    numbers = re.findall(r"\d+", prediction)
    return (
        float(sum(number == str(ground_truth) for number in numbers) / len(numbers))
        if numbers
        else 0.0
    )


def code_sim_score(prediction: str, ground_truth: str, **_: Any) -> float:
    try:
        from fuzzywuzzy import fuzz
    except Exception:
        return float(prediction.strip() == ground_truth.strip())
    pred_line = ""
    for line in prediction.lstrip("\n").split("\n"):
        if "`" not in line and "#" not in line and "//" not in line:
            pred_line = line
            break
    return float(fuzz.ratio(pred_line, ground_truth) / 100.0)


TASK_METRICS: dict[str, Callable[..., float]] = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_count": count_score,
    "passage_retrieval_en": retrieval_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


TASK_METRIC_LABELS = {
    "narrativeqa": "F1",
    "qasper": "F1",
    "multifieldqa_en": "F1",
    "hotpotqa": "F1",
    "2wikimqa": "F1",
    "musique": "F1",
    "dureader": "Rouge-L",
    "gov_report": "Rouge-L",
    "qmsum": "Rouge-L",
    "multi_news": "Rouge-L",
    "vcsum": "Rouge-L",
    "trec": "Accuracy",
    "triviaqa": "F1",
    "samsum": "Rouge-L",
    "lsht": "Accuracy",
    "passage_count": "Accuracy",
    "passage_retrieval_en": "Accuracy",
    "passage_retrieval_zh": "Accuracy",
    "lcc": "Edit Sim",
    "repobench-p": "Edit Sim",
}


def task_file_name(task: str, longbench_e: bool = False) -> str:
    if task not in ALL_DATASETS:
        raise ValueError(f"unknown LongBench task: {task}")
    return f"{task}{'_e' if longbench_e else ''}.jsonl"


def sample_fingerprint(task: str, item: dict[str, Any]) -> str:
    payload = json.dumps(
        {"task": task, "item": item},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def load_longbench_data(
    data_dir: str | Path,
    task: str,
    samples: int | None = None,
    start_index: int = 0,
    longbench_e: bool = False,
) -> list[dict[str, Any]]:
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    path = Path(data_dir) / task_file_name(task, longbench_e)
    if not path.is_file():
        raise FileNotFoundError(f"LongBench file not found: {path}")
    limit = None if samples is None or samples <= 0 else int(samples)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index < start_index:
                continue
            if limit is not None and len(records) >= limit:
                break
            raw_line = line.strip()
            if not raw_line:
                continue
            raw_item = json.loads(raw_line)
            item = dict(raw_item)
            item["_eval_source_index"] = source_index
            item["_eval_fingerprint"] = sample_fingerprint(task, raw_item)
            records.append(item)
    if limit is not None and len(records) != limit:
        raise ValueError(
            f"requested {limit} {task} samples from {start_index}, got {len(records)}"
        )
    return records


def _render_marked_prompt(
    tokenizer,
    task: str,
    item: dict[str, Any],
    use_chat_template: bool,
) -> tuple[str, int, int]:
    start_marker = "<<<KVZIP_CONTEXT_START>>>"
    end_marker = "<<<KVZIP_CONTEXT_END>>>"
    if "context" not in item:
        raise ValueError(f"LongBench task {task} item has no context field")
    marked_item = dict(item)
    marked_item["context"] = f"{start_marker}{item['context']}{end_marker}"
    prompt = TASK_PROMPTS[task].format(**marked_item)
    if should_apply_chat_template(task, use_chat_template):
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            rendered = tokenizer.apply_chat_template(
                messages, enable_thinking=False, **kwargs
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        rendered = prompt
    start = rendered.find(start_marker)
    end = rendered.find(end_marker)
    if start < 0 or end < start:
        raise ValueError(f"could not locate context markers for LongBench task {task}")
    unmarked = (
        rendered[:start]
        + rendered[start + len(start_marker) : end]
        + rendered[end + len(end_marker) :]
    )
    context_start_char = start
    context_end_char = end - len(start_marker)
    return unmarked, context_start_char, context_end_char


def _tokenize_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("query-agnostic splitting requires a fast tokenizer with offsets")
    return list(encoded["input_ids"]), [
        (int(start), int(end)) for start, end in offsets
    ]


def _middle_truncate(ids: list[int], max_tokens: int) -> tuple[list[int], bool]:
    if max_tokens <= 0:
        raise ValueError("max_context_tokens must be positive")
    if len(ids) <= max_tokens:
        return ids, False
    left = max_tokens // 2
    right = max_tokens - left
    return ids[:left] + ids[-right:], True


def _tokens_ending_by(offsets: list[tuple[int, int]], char_offset: int) -> int:
    count = 0
    for _start, end in offsets:
        if end <= char_offset:
            count += 1
        else:
            break
    return count


def encode_longbench_query_agnostic_sample(
    tokenizer,
    task: str,
    item: dict[str, Any],
    max_context_tokens: int,
    use_chat_template: bool = True,
    code_query_tokens: int = DEFAULT_CODE_QUERY_TOKENS,
) -> LongBenchQueryAgnosticEncoding:
    """Split one tokenized official prompt into reusable context and query.

    Ordinary tasks split at the end of their context placeholder. Code tasks
    instead use the final ``code_query_tokens`` before ``Next line of code:``
    as a fixed local-code query. Only the earlier stage-I tokens enter KVzip
    scoring and eviction.
    """
    if code_query_tokens < 0:
        raise ValueError("code_query_tokens must be non-negative")
    rendered, context_start_char, context_end_char = _render_marked_prompt(
        tokenizer, task, item, use_chat_template
    )
    prompt_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
    applied_code_query_tokens = 0
    code_tokens_before_cue = 0
    if task in CODE_TASKS:
        if not rendered.endswith(CODE_COMPLETION_CUE):
            raise ValueError(
                f"LongBench {task} prompt does not end with the completion cue"
            )
        code_start_token = _tokens_ending_by(offsets, context_start_char)
        code_end_char = len(rendered) - len(CODE_COMPLETION_CUE)
        code_end_token = _tokens_ending_by(offsets, code_end_char)
        code_tokens_before_cue = code_end_token - code_start_token
        if code_tokens_before_cue <= 0:
            raise ValueError(
                f"LongBench {task} source_index={item.get('_eval_source_index')}: "
                "prompt contains no code tokens before the completion cue"
            )
        applied_code_query_tokens = min(code_query_tokens, code_tokens_before_cue)
        context_token_count = code_end_token - applied_code_query_tokens
        question_split = "last_code_tokens_before_completion_cue"
    else:
        context_token_count = _tokens_ending_by(offsets, context_end_char)
        question_split = "task_context_placeholder_end"
    if context_token_count <= 0 or context_token_count >= len(prompt_ids):
        raise ValueError(
            f"LongBench {task} source_index={item.get('_eval_source_index')}: "
            "invalid context/question split"
        )

    context_ids = prompt_ids[:context_token_count]
    question_prompt_ids = prompt_ids[context_token_count:]
    original_context_tokens = len(context_ids)
    original_question_prompt_tokens = len(question_prompt_ids)
    context_ids, context_truncated = _middle_truncate(
        context_ids, max_context_tokens
    )
    if not context_ids or not question_prompt_ids:
        raise ValueError(
            f"LongBench {task} source_index={item.get('_eval_source_index')} "
            "tokenized to an empty context or question prompt"
        )
    metadata = {
        "task": task,
        "source_index": item.get("_eval_source_index"),
        "fingerprint": item.get("_eval_fingerprint"),
        "context_tokens": len(context_ids),
        "question_prompt_tokens": len(question_prompt_ids),
        "prompt_tokens": len(context_ids) + len(question_prompt_ids),
        "original_context_tokens": original_context_tokens,
        "original_question_prompt_tokens": original_question_prompt_tokens,
        "context_truncated": context_truncated,
        "question_split": question_split,
        "code_query_tokens_requested": (
            code_query_tokens if task in CODE_TASKS else 0
        ),
        "code_query_tokens": applied_code_query_tokens,
        "code_tokens_before_completion_cue": code_tokens_before_cue,
        "chat_template": should_apply_chat_template(task, use_chat_template),
    }
    return LongBenchQueryAgnosticEncoding(
        context_ids=context_ids,
        question_prompt_ids=question_prompt_ids,
        metadata=metadata,
    )


def postprocess_prediction(task: str, prediction: str) -> str:
    prediction = prediction.strip()
    if task in {"trec", "triviaqa", "samsum", "lsht"}:
        prediction = prediction.lstrip("\n").split("\n")[0].strip()
    return prediction


def evaluate_predictions(
    task: str,
    predictions: list[str],
    data: list[dict[str, Any]],
    details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if len(predictions) != len(data):
        raise ValueError(
            f"prediction count mismatch for {task}: {len(predictions)} vs {len(data)}"
        )
    if details is not None and len(details) != len(data):
        raise ValueError(
            f"detail count mismatch for {task}: {len(details)} vs {len(data)}"
        )
    metric_fn = TASK_METRICS[task]
    rows: list[dict[str, Any]] = []
    scores: list[float] = []
    for sample_index, (prediction, item) in enumerate(zip(predictions, data)):
        ground_truths = item.get("answers") or []
        if not ground_truths:
            raise ValueError(f"LongBench {task} item has no ground-truth answers")
        score = max(
            metric_fn(
                prediction,
                str(ground_truth),
                all_classes=item.get("all_classes", []),
            )
            for ground_truth in ground_truths
        )
        score = float(score)
        scores.append(score)
        row = {
            "sample_index": sample_index,
            "source_index": item.get("_eval_source_index"),
            "fingerprint": item.get("_eval_fingerprint"),
            "prediction": prediction,
            "score": score,
        }
        if details is not None:
            row.update(details[sample_index])
        rows.append(row)
    return {
        "score": float(np.mean(scores)) if scores else 0.0,
        "n": len(scores),
        "metric": TASK_METRIC_LABELS[task],
        "details": rows,
    }


def build_summary_rows(
    results: dict[str, dict[str, dict[str, Any]]],
    tasks: list[str],
) -> list[dict[str, Any]]:
    methods = list(results)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        counts = [
            int(results[method][task]["n"])
            for method in methods
            if task in results[method]
        ]
        if counts and len(set(counts)) != 1:
            raise ValueError(f"methods have unpaired example counts for {task}: {counts}")
        row: dict[str, Any] = {
            "dataset": task,
            "examples": counts[0] if counts else 0,
            "metric": TASK_METRIC_LABELS[task],
        }
        for method in methods:
            if task in results[method]:
                row[method] = float(results[method][task]["score"])
        rows.append(row)
    average: dict[str, Any] = {
        "dataset": "AVG",
        "examples": sum(int(row["examples"]) for row in rows),
        "metric": "official",
    }
    for method in methods:
        scores = [
            float(results[method][task]["score"])
            for task in tasks
            if task in results[method]
        ]
        average[method] = float(np.mean(scores)) if scores else 0.0
    rows.append(average)
    return rows


def format_markdown_summary(rows: list[dict[str, Any]], methods: list[str]) -> str:
    header = "|dataset|examples|metric|" + "|".join(methods) + "|"
    separator = "|---|---:|---|" + "|".join("---:" for _ in methods) + "|"
    lines = [header, separator]
    for row in rows:
        values = [str(row["dataset"]), str(row["examples"]), str(row["metric"])]
        values.extend(f"{float(row.get(method, 0.0)):.4f}" for method in methods)
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def write_summary_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    methods: list[str],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["dataset", "examples", "metric", *methods]
        )
        writer.writeheader()
        writer.writerows(rows)
