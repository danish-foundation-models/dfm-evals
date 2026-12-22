from __future__ import annotations

from dfm_evals.tasks.dala import (
    _extract_label,
    _macro_f1_from_pairs,
    _mcc_from_pairs,
    dala_scorer,
)


def test_extract_label_supports_english_and_danish_variants() -> None:
    assert _extract_label("ja") == "correct"
    assert _extract_label("nej") == "incorrect"
    assert _extract_label("correct") == "correct"
    assert _extract_label("Det er korrekt.") == "correct"
    assert _extract_label("incorrect") == "incorrect"
    assert _extract_label("Ukorrekt.") == "incorrect"
    assert _extract_label("forkert") == "incorrect"
    assert _extract_label("maybe") is None


def test_macro_f1_from_pairs_matches_balanced_binary_case() -> None:
    pairs = [
        ("correct", "correct"),
        ("incorrect", "correct"),
        ("correct", "incorrect"),
        ("incorrect", "incorrect"),
    ]

    assert _macro_f1_from_pairs(pairs) == 0.5


def test_mcc_from_pairs_handles_perfect_and_inverted_predictions() -> None:
    perfect_pairs = [
        ("correct", "correct"),
        ("incorrect", "incorrect"),
    ]
    inverted_pairs = [
        ("correct", "incorrect"),
        ("incorrect", "correct"),
    ]

    assert _mcc_from_pairs(perfect_pairs) == 1.0
    assert _mcc_from_pairs(inverted_pairs) == -1.0


def test_dala_scorer_uses_scalar_metric_registration() -> None:
    registry_info = dala_scorer().__registry_info__
    metrics = registry_info.metadata["metrics"]

    assert isinstance(metrics, list)
    assert len(metrics) == 2


def test_sample_score_is_correctness_not_grammaticality_label() -> None:
    import asyncio
    from types import SimpleNamespace
    from inspect_ai.scorer import SampleScore, Target
    from dfm_evals.tasks.dala import dala_macro_f1, dala_mcc

    scores = []
    for target, completion, expected_value in [
        ("incorrect", "nej", 1),
        ("correct", "ja", 1),
        ("incorrect", "ja", 0),
        ("correct", "nej", 0),
        ("incorrect", "ved ikke", 0),
    ]:
        state = SimpleNamespace(output=SimpleNamespace(completion=completion))
        result = asyncio.run(dala_scorer()(state, Target(target)))
        assert result.value == expected_value
        assert result.metadata["target"] == target
        assert result.answer == (result.metadata["prediction"] or "")
        scores.append(SampleScore(score=result))
    # Aggregates depend on the class metadata, not the display value.
    before = (dala_macro_f1()(scores), dala_mcc()(scores))
    for score in scores:
        score.score.value = score.score.metadata["prediction"] or ""
    assert (dala_macro_f1()(scores), dala_mcc()(scores)) == before
