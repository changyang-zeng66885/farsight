from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from kvzip_corr.ragged_cache import (
    RaggedHeadCache,
    pack_cache_to_ragged,
    ragged_flash_attention,
)


def _source_cache() -> SimpleNamespace:
    keys = torch.arange(2 * 5 * 3, dtype=torch.float32).view(1, 2, 5, 3)
    values = keys + 1000
    layer = SimpleNamespace(is_initialized=True, keys=keys, values=values)
    return SimpleNamespace(layers=[layer])


def test_pack_cache_to_ragged_has_no_head_padding_and_preserves_order():
    keep = torch.tensor(
        [[[True, False, True, False, True], [False, True, False, False, True]]]
    )
    source = _source_cache()
    ragged, metadata = pack_cache_to_ragged(
        source, keep, future_capacity=2, num_query_heads=4
    )

    assert isinstance(ragged, RaggedHeadCache)
    layer = ragged.ragged_layers[0]
    assert layer.context_lengths.tolist() == [3, 2]
    assert layer.capacities.tolist() == [5, 4]
    assert tuple(layer.keys.shape) == (9, 1, 3)
    assert ragged.physical_kv_pairs_used == 5
    assert ragged.physical_kv_pairs_capacity == 9
    assert metadata["selected_kv_pairs_total"] == 5
    assert metadata["packed_kv_pair_slots_total"] == 5
    assert metadata["ragged_padding_kv_pairs_total"] == 0

    torch.testing.assert_close(layer.keys[:3, 0], source.layers[0].keys[0, 0, [0, 2, 4]])
    torch.testing.assert_close(layer.keys[5:7, 0], source.layers[0].keys[0, 1, [1, 4]])


def test_ragged_append_writes_each_head_tail_in_place():
    keep = torch.tensor(
        [[[True, False, True, False, True], [False, True, False, False, True]]]
    )
    ragged, _ = pack_cache_to_ragged(
        _source_cache(), keep, future_capacity=2, num_query_heads=4
    )
    keys = torch.tensor([[[[11.0, 12.0, 13.0]], [[21.0, 22.0, 23.0]]]])
    values = keys + 100
    ragged.append(0, keys, values)

    layer = ragged.ragged_layers[0]
    assert layer.used_lengths.tolist() == [4, 3]
    assert ragged.get_seq_length() == 6
    torch.testing.assert_close(layer.keys[3, 0], keys[0, 0, 0])
    torch.testing.assert_close(layer.keys[7, 0], keys[0, 1, 0])

    cloned = copy.deepcopy(ragged)
    cloned.ragged_layers[0].keys[3, 0, 0] = -1
    assert float(ragged.ragged_layers[0].keys[3, 0, 0]) == 11.0



def test_varlen_flash_matches_bottom_right_causal_reference_on_cuda():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(9)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    heads, groups, query_len, dim = 2, 2, 3, 64
    capacities = [8, 7]
    used = torch.tensor([6, 5], dtype=torch.int32, device=device)
    cumulative = torch.tensor([0, 8, 15], dtype=torch.int32, device=device)
    query = torch.randn(
        heads * query_len, groups, dim, dtype=dtype, device=device
    )
    keys = torch.randn(sum(capacities), 1, dim, dtype=dtype, device=device)
    values = torch.randn_like(keys)
    info = {
        "cumulative_query": torch.tensor([0, 3, 6], dtype=torch.int32, device=device),
        "cumulative_key_capacity": cumulative,
        "used_key_lengths": used,
        "max_query_length": query_len,
        "max_key_capacity": max(capacities),
    }
    scale = dim**-0.5
    actual = ragged_flash_attention(query, keys, values, info, scale)

    expected = []
    for head in range(heads):
        q = query[head * query_len : (head + 1) * query_len].float()
        start = int(cumulative[head])
        length = int(used[head])
        k = keys[start : start + length, 0].float()
        v = values[start : start + length, 0].float()
        scores = torch.einsum("qgd,kd->gqk", q, k) * scale
        query_index = torch.arange(query_len, device=device)[:, None]
        key_index = torch.arange(length, device=device)[None, :]
        valid = key_index <= (length - query_len + query_index)
        probabilities = scores.masked_fill(~valid[None], -torch.inf).softmax(-1)
        expected.append(torch.einsum("gqk,kd->qgd", probabilities, v))
    reference = torch.cat(expected, dim=0)
    torch.testing.assert_close(
        actual.float(), reference, atol=2e-2, rtol=2e-2
    )
