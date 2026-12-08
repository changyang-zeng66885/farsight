from kvzip_corr.collector import scoring_chunk_ranges
from kvzip_corr.evaluation import resolve_kv_budgets
from kvzip_corr.reporting import importance_quantile_labels


def test_8192_candidate_interval_is_split_into_four_reconstruction_chunks():
    ranges = scoring_chunk_ranges(32, 8192 - 512, 2000)
    assert ranges == (
        (32, 2032),
        (2032, 4032),
        (4032, 6032),
        (6032, 7680),
    )
    assert sum(end - start for start, end in ranges) == 8192 - 32 - 512
    assert all(start >= 32 and end <= 7680 for start, end in ranges)


def test_total_budget_excludes_unconditional_regions_from_candidate_budget():
    candidate, total = resolve_kv_budgets(2048, sink_size=32, recent_size=512)
    assert candidate == 1504
    assert total == 2048


def test_candidate_budget_override_preserves_historical_experiments():
    candidate, total = resolve_kv_budgets(
        2048, sink_size=32, recent_size=0, candidate_budget=256
    )
    assert candidate == 256
    assert total == 288


def test_confusion_labels_explain_importance_direction():
    labels = importance_quantile_labels(5)
    assert labels[0].startswith("0-20%")
    assert "least important" in labels[0]
    assert labels[-1].startswith("80-100%")
    assert "most important" in labels[-1]
