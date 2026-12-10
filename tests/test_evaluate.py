"""Tests for detector/evaluate.py: thresholds, counts, margins and AUROC."""

import numpy as np
import pytest

from detector.evaluate import Counts, auroc, flag_counts, style_matched_auroc, threshold_for_rate, wilson


def test_threshold_flags_the_requested_share():
    scores = np.arange(1000) / 1000  # 0.000, 0.001, ..., 0.999
    t = threshold_for_rate(scores, 0.01)
    assert (scores > t).sum() == 10


def test_threshold_handles_rates_that_are_not_exact_in_floating_point():
    scores = np.arange(1000) / 1000
    assert (scores > threshold_for_rate(scores, 0.005)).sum() == 5
    hundred = np.arange(100) / 100
    assert (hundred > threshold_for_rate(hundred, 0.29)).sum() == 29  # 0.29 * 100 is 28.999999999999996


def test_threshold_with_ties_never_exceeds_the_rate():
    scores = np.full(100, 0.5)
    assert (scores > threshold_for_rate(scores, 0.05)).sum() == 0


def test_rate_zero_flags_nothing_and_rate_one_flags_everything():
    scores = np.array([0.2, 0.9, 0.4])
    assert (scores > threshold_for_rate(scores, 0.0)).sum() == 0
    assert (scores > threshold_for_rate(scores, 1.0)).sum() == 3


def test_threshold_needs_human_scores():
    with pytest.raises(ValueError):
        threshold_for_rate(np.array([]), 0.01)


def test_flag_counts_and_rates():
    c = flag_counts(np.array([0.9, 0.2, 0.8, 0.1]), np.array([1, 1, 0, 0]), 0.5)
    assert c == Counts(ai_caught=1, ai_total=2, human_flagged=1, human_total=2)
    assert c.ai_rate == 0.5 and c.human_rate == 0.5


def test_a_score_equal_to_the_threshold_is_not_flagged():
    c = flag_counts(np.array([0.5, 0.5]), np.array([1, 0]), 0.5)
    assert (c.ai_caught, c.human_flagged) == (0, 0)


def test_rates_are_none_without_texts():
    assert Counts(0, 0, 3, 10).ai_rate is None
    assert Counts(4, 5, 0, 0).human_rate is None


def test_wilson_matches_known_values():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


def test_auroc_extremes():
    assert auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.9], [1, 1, 0]) == 0.0


def test_style_matched_auroc_only_compares_texts_of_the_same_style():
    perfect = ([0.9, 0.8, 0.7], [0.1])  # 3 AI texts, all above the human one: AUROC 1
    reversed_ = ([0.1], [0.9])  # 1 AI text below the human one: AUROC 0
    # Weighted by AI texts per style: (3 * 1 + 1 * 0) / 4. Pooling all texts would give 0.5.
    assert style_matched_auroc([perfect, reversed_]) == 0.75
    # Pooled, AI 0.5 (style A) below human 0.6 (style B) would count as a miss (0.75); within each style both are right.
    assert style_matched_auroc([([0.5], [0.4]), ([0.7], [0.6])]) == 1.0
