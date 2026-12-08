from types import SimpleNamespace

import torch

from kvzip_corr.ppl import (
    PackedCacheAttentionMask,
    global_keep_masks,
    longppl_selection_from_losses,
    pack_cache_by_keep_masks,
)


class FakeLayerCache:
    def __init__(self, keys):
        self.keys = keys.clone()
        self.values = (keys + 100).clone()
        self.is_initialized = True


class FakeCache:
    def __init__(self, layers):
        self.layers = layers

    def get_seq_length(self):
        return self.layers[0].keys.shape[-2]


def test_global_budget_is_exact_mandatory_and_non_uniform():
    scores = torch.zeros((1, 2, 6), dtype=torch.float32)
    scores[0, 0, 1] = 10
    scores[0, 0, 2] = 9
    scores[0, 1, 1] = 1
    masks = global_keep_masks(scores, budget=3, sink_size=1, recent_size=1)
    assert int(masks.sum()) == 1 * 2 * 3
    assert bool(masks[:, :, 0].all())
    assert bool(masks[:, :, -1].all())
    assert masks.sum(dim=-1).tolist() == [[4, 2]]


def test_ragged_cache_is_physically_packed_and_padding_is_marked():
    keys = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6, 1)
    cache = FakeCache([FakeLayerCache(keys)])
    masks = torch.tensor(
        [[[True, True, True, False, False, True],
          [True, False, False, False, False, True]]]
    )
    cache, valid, metadata = pack_cache_by_keep_masks(cache, masks)
    assert cache.get_seq_length() == 4
    assert valid[0].tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]
    assert cache.layers[0].keys[0, 0, :, 0].tolist() == [0, 1, 2, 5]
    assert cache.layers[0].keys[0, 1, :, 0].tolist() == [6, 11, 0, 0]
    assert metadata["selected_kv_pairs_total"] == 6
    assert metadata["ragged_padding_kv_pairs_total"] == 2


def test_packed_attention_masks_padding_but_exposes_appended_tokens():
    captured = {}

    class FakeAttention:
        def forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=None,
            cache_position=None,
            **kwargs,
        ):
            captured["mask"] = attention_mask
            return hidden_states, None

    attention = FakeAttention()
    model = SimpleNamespace(
        config=SimpleNamespace(num_attention_heads=4),
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attention)]
        ),
    )
    base_valid = [
        torch.tensor(
            [[True, True, True], [True, False, False]], dtype=torch.bool
        )
    ]
    causal = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
    hidden = torch.zeros((1, 1, 8), dtype=torch.float32)
    original_forward = attention.forward
    with PackedCacheAttentionMask(model, base_valid):
        attention.forward(hidden, None, causal)
    assert attention.forward == original_forward
    visible = captured["mask"][0, :, 0, :] == 0
    assert visible.tolist() == [
        [True, True, True, True],
        [True, True, True, True],
        [True, False, False, True],
        [True, False, False, True],
    ]


def test_longppl_selection_matches_reference_rule():
    selected = longppl_selection_from_losses(
        [1.0, 3.0, 1.0],
        [4.0, 6.0, 2.0],
        alpha=2.0,
        beta=-2.0,
        short_context=512,
        sliding_window=1024,
    )
    assert selected["longppl_key_token_indices"] == [0]
    assert selected["longppl_key_tokens"] == 1
