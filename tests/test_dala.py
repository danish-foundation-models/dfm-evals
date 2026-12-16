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


def _capture_hf_dataset_calls(monkeypatch) -> list[dict[str, object]]:
    import dfm_evals.tasks.dala as dala_module
    from inspect_ai.dataset import MemoryDataset, Sample

    calls: list[dict[str, object]] = []

    def fake_hf_dataset(**kwargs: object) -> MemoryDataset:
        calls.append(dict(kwargs))
        return MemoryDataset([Sample(input="x", target="correct")])

    monkeypatch.setattr(dala_module, "hf_dataset", fake_hf_dataset)
    return calls


def test_dala_keeps_original_dataset(monkeypatch) -> None:
    from dfm_evals.tasks.dala import dala

    calls = _capture_hf_dataset_calls(monkeypatch)
    dala()

    assert calls[0]["path"] == "danish-foundation-models/dala"
    assert calls[0]["revision"] == "d4e061834441fdde0ab93a34ae534deb51b58d2c"


def test_dala_oct26_nov26_v2_loads_pinned_dataset_revision(monkeypatch) -> None:
    from inspect_ai._util.registry import registry_info

    from dfm_evals.tasks.dala import dala_oct26_nov26_v2

    calls = _capture_hf_dataset_calls(monkeypatch)
    dala_oct26_nov26_v2()

    assert calls[0]["path"] == "danish-foundation-models/dala"
    assert calls[0]["revision"] == "v2"
    assert registry_info(dala_oct26_nov26_v2).name.endswith("dala-oct26-nov26-v2")


def test_dala_still_supports_full_train_split(monkeypatch) -> None:
    from dfm_evals.tasks.dala import dala

    calls = _capture_hf_dataset_calls(monkeypatch)
    dala(split="full-train")

    assert calls[0]["split"] == "full_train"
