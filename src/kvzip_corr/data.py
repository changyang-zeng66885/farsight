from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class LongAlignSample:
    source_index: int
    sample_id: str
    fingerprint: str
    prompt_messages: list[dict[str, str]]
    answer: str

    def identity(self) -> dict[str, Any]:
        return {
            "source_index": self.source_index,
            "sample_id": self.sample_id,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class QueryAgnosticEncoding:
    context_ids: list[int]
    question_prompt_ids: list[int]
    answer_ids: list[int]
    metadata: dict[str, Any]


def _parse_sample(raw: dict[str, Any], source_index: int, raw_line: str) -> LongAlignSample:
    messages = raw.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"sample {source_index} does not contain a prompt/answer pair")

    last = messages[-1]
    if last.get("role") != "assistant" or not isinstance(last.get("content"), str):
        raise ValueError(f"sample {source_index} must end with an assistant answer")

    prompt_messages = messages[:-1]
    for message in prompt_messages:
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"sample {source_index} has an unsupported role")
        if not isinstance(message.get("content"), str):
            raise ValueError(f"sample {source_index} has non-text content")

    fingerprint = hashlib.sha256(raw_line.encode("utf-8")).hexdigest()[:20]
    return LongAlignSample(
        source_index=source_index,
        sample_id=str(raw.get("id", fingerprint)),
        fingerprint=fingerprint,
        prompt_messages=prompt_messages,
        answer=last["content"],
    )


def iter_longalign(path: str | Path, start_index: int, num_samples: int) -> Iterator[LongAlignSample]:
    """Read a fixed contiguous JSONL split without loading the full dataset."""
    if start_index < 0:
        raise ValueError("start_index must be >= 0")
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")

    end_index = start_index + num_samples
    yielded = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for source_index, raw_line in enumerate(handle):
            if source_index < start_index:
                continue
            if source_index >= end_index:
                break
            line = raw_line.strip()
            if not line:
                raise ValueError(f"blank JSONL record at source index {source_index}")
            yield _parse_sample(json.loads(line), source_index, line)
            yielded += 1

    if yielded != num_samples:
        raise ValueError(
            f"requested {num_samples} samples from index {start_index}, found only {yielded}"
        )


def _apply_chat_template_text(tokenizer, messages: list[dict[str, str]]) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        rendered = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str):
        raise TypeError("tokenizer.apply_chat_template(tokenize=False) did not return text")
    return rendered


def _tokenize_rendered_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("query-agnostic splitting requires a fast tokenizer with offsets")
    return list(encoded["input_ids"]), [(int(start), int(end)) for start, end in offsets]


def split_last_user_context_question(sample: LongAlignSample) -> tuple[str, int]:
    """Return the final user content and the char split before its last blank line."""
    if not sample.prompt_messages:
        raise ValueError(f"sample {sample.source_index} has no prompt messages")
    last = sample.prompt_messages[-1]
    if last.get("role") != "user":
        raise ValueError(f"sample {sample.source_index} prompt does not end with a user message")
    content = last["content"]
    split_char = content.rfind("\n\n")
    if split_char < 0:
        raise ValueError(f"sample {sample.source_index} user message has no final blank-line split")
    if not content[:split_char].strip() or not content[split_char:].strip():
        raise ValueError(f"sample {sample.source_index} has an empty context or question split")
    return content, split_char


def _middle_truncate(ids: list[int], max_tokens: int) -> tuple[list[int], bool]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if len(ids) <= max_tokens:
        return ids, False
    left = max_tokens // 2
    right = max_tokens - left
    return ids[:left] + ids[-right:], True


def encode_query_agnostic_sample(
    tokenizer,
    sample: LongAlignSample,
    max_context_tokens: int,
    max_answer_tokens: int,
) -> QueryAgnosticEncoding:
    """Split LongAlign into context / question-prompt / answer token spans.

    The context is the token prefix before the final blank line of the last user
    turn. The question-prompt span keeps that blank line, the question text, chat
    template closing tokens, and the assistant generation prompt.
    """
    full_content, split_char_in_content = split_last_user_context_question(sample)
    rendered_prompt = _apply_chat_template_text(tokenizer, sample.prompt_messages)
    content_start = rendered_prompt.rfind(full_content)
    if content_start < 0:
        raise ValueError(
            f"sample {sample.source_index}: could not locate final user content in chat template"
        )

    split_char = content_start + split_char_in_content
    full_prompt_ids, offsets = _tokenize_rendered_with_offsets(tokenizer, rendered_prompt)
    context_token_count = 0
    for _start, end in offsets:
        if end <= split_char:
            context_token_count += 1
        else:
            break
    if context_token_count <= 0 or context_token_count >= len(full_prompt_ids):
        raise ValueError(f"sample {sample.source_index}: invalid context/question token split")

    context_ids = full_prompt_ids[:context_token_count]
    question_prompt_ids = full_prompt_ids[context_token_count:]
    original_context_tokens = len(context_ids)
    original_question_prompt_tokens = len(question_prompt_ids)
    context_ids, context_truncated = _middle_truncate(context_ids, max_context_tokens)

    answer_ids = list(tokenizer(sample.answer, add_special_tokens=False)["input_ids"])
    original_answer_tokens = len(answer_ids)
    answer_ids = answer_ids[:max_answer_tokens]
    if not context_ids or not question_prompt_ids or not answer_ids:
        raise ValueError(
            f"sample {sample.source_index} tokenized to an empty context/question/answer"
        )

    metadata = {
        **sample.identity(),
        "context_tokens": len(context_ids),
        "question_prompt_tokens": len(question_prompt_ids),
        "answer_tokens": len(answer_ids),
        "future_tokens": len(question_prompt_ids) + len(answer_ids),
        "original_context_tokens": original_context_tokens,
        "original_question_prompt_tokens": original_question_prompt_tokens,
        "original_answer_tokens": original_answer_tokens,
        "context_truncated": context_truncated,
        "answer_truncated": original_answer_tokens > len(answer_ids),
        "question_split": "last_blank_line",
    }
    return QueryAgnosticEncoding(context_ids, question_prompt_ids, answer_ids, metadata)
