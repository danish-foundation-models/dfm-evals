import pytest

import dfm_evals.tasks.gec_dala as gec_dala_module
from dfm_evals.tasks.gec_dala import (
    _load_hf_dataset,
    _normalize_split_name,
    gec_dala_scorer,
    record_to_sample,
)


def test_normalize_split_name_accepts_aliases() -> None:
    assert _normalize_split_name("training") == "train"
    assert _normalize_split_name("dev") == "val"
    assert _normalize_split_name("test") == "test"


def test_record_to_sample_maps_corrupted_and_original_fields() -> None:
    sample = record_to_sample(
        record={
            "id": "row-1",
            "corrupted": "Jeg går i skole igår.",
            "original": "Jeg gik i skole i går.",
            "corruption_type": "verb_tense",
            "affected_token_1": "går",
            "affected_token_2": "gik",
        },
        prompt_template="Sætning: {{corrupted}}\nSvar:",
        input_field="corrupted",
        target_field="original",
    )

    assert sample.id == "row-1"
    assert sample.input == "Sætning: Jeg går i skole igår.\nSvar:"
    assert sample.target == ["Jeg gik i skole i går."]
    assert sample.metadata["corruption_type"] == "verb_tense"
    assert sample.metadata["affected_token_1"] == "går"
    assert sample.metadata["affected_token_2"] == "gik"


def test_record_to_sample_requires_non_empty_target_field() -> None:
    with pytest.raises(
        ValueError,
        match="Record field 'original' must be a non-empty string",
    ):
        record_to_sample(
            record={"corrupted": "Hej", "original": " "},
            prompt_template="{{corrupted}}",
            input_field="corrupted",
            target_field="original",
        )


def test_load_hf_dataset_retries_without_name_on_missing_builder_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_hf_dataset(**kwargs: object) -> object:
        calls.append(dict(kwargs))
        if "name" in kwargs:
            raise ValueError("BuilderConfig 'gec_dala' not found. Available: ['default']")
        return {"ok": True}

    monkeypatch.setattr(gec_dala_module, "hf_dataset", fake_hf_dataset)

    dataset = _load_hf_dataset(
        {
            "path": "giannor/dala_gen_v2",
            "name": "gec_dala",
            "split": "test",
        }
    )

    assert dataset == {"ok": True}
    assert calls == [
        {
            "path": "giannor/dala_gen_v2",
            "name": "gec_dala",
            "split": "test",
        },
        {
            "path": "giannor/dala_gen_v2",
            "split": "test",
        },
    ]


def test_gec_dala_scorer_registers_exact_match_metric() -> None:
    registry_info = gec_dala_scorer().__registry_info__
    metrics = registry_info.metadata["metrics"]

    assert isinstance(metrics, dict)
    assert "exact_match" in metrics


def _capture_hf_dataset_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    from inspect_ai.dataset import MemoryDataset, Sample

    calls: list[dict[str, object]] = []

    def fake_hf_dataset(**kwargs: object) -> MemoryDataset:
        calls.append(dict(kwargs))
        return MemoryDataset([Sample(input="x", target="y")])

    monkeypatch.setattr(gec_dala_module, "hf_dataset", fake_hf_dataset)
    return calls


def test_gec_dala_keeps_original_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_hf_dataset_calls(monkeypatch)
    gec_dala_module.gec_dala()

    assert calls[0]["path"] == "danish-foundation-models/dala_gen"
    assert calls[0]["revision"] == "01295459c9fe80d0a5e80290b9a2108a23f748cd"


def test_gec_dala_oct26_nov26_v2_loads_pinned_dataset_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_ai._util.registry import registry_info

    calls = _capture_hf_dataset_calls(monkeypatch)
    gec_dala_module.gec_dala_oct26_nov26_v2()

    assert calls[0]["path"] == "danish-foundation-models/dala_gen"
    assert calls[0]["revision"] == "v2"
    assert "name" not in calls[0]
    assert registry_info(gec_dala_module.gec_dala_oct26_nov26_v2).name.endswith(
        "gec_dala-oct26-nov26-v2"
    )
