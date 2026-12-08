from kvzip_corr.collector import (
    QWEN3_REPEAT_POSTFIX,
    _official_qwen3_repeat_input,
)


class RecordingTokenizer:
    def __init__(self):
        self.texts = []

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        self.texts.append(text)
        return [ord(character) for character in text]


def test_qwen3_postfix_matches_current_kvzip_template():
    assert "<think>" not in QWEN3_REPEAT_POSTFIX
    assert QWEN3_REPEAT_POSTFIX == "<|im_end|>\n<|im_start|>assistant\n\n\n\n\n"


def test_later_chunk_uses_previous_eight_token_ids_and_tracks_content_start():
    tokenizer = RecordingTokenizer()
    current = [101, 102, 103]
    previous = list(range(20))
    scoring, content_start = _official_qwen3_repeat_input(
        tokenizer, current, previous
    )
    assert scoring[content_start:] == current
    assert previous[-8:] == scoring[content_start - len(QWEN3_REPEAT_POSTFIX) - 8:
                                      content_start - len(QWEN3_REPEAT_POSTFIX)]
