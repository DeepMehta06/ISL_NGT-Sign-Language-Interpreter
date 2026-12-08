import pytest

from backend.phase3.evaluation.evaluator import bleu_by_order

REFS = ["the cat sat on the mat", "he reads a book every day"]


def test_perfect_match_scores_100_at_every_order():
    scores = bleu_by_order(REFS, REFS)
    assert all(v == pytest.approx(100.0) for v in scores.values())


def test_unrelated_text_scores_near_zero():
    scores = bleu_by_order(["zzz qqq www", "aaa bbb ccc"], REFS)
    assert scores[4] < 1.0


def test_higher_order_never_scores_above_lower_order_for_partial_match():
    hyps = ["the cat sat on a mat", "he reads a book each day"]
    s = bleu_by_order(hyps, REFS)
    assert s[1] >= s[2] >= s[3] >= s[4] > 0
