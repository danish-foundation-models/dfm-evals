"""Zero-shot Danish sentiment on the report's DDSC Angry Tweets test split.

This native Inspect protocol is not the bootstrapped EuroEval mini benchmark.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, accuracy, metric, scorer
from inspect_ai.solver import TaskState, generate

DEFAULT_REVISION = "20b0e6081892e78179356fada741b7afa381443d"
LABELS = ("negativ", "neutral", "positiv")
PROMPT = (
    "Tekst: {text}\n\n"
    "Klassificer tekstens sentiment. Svar kun med negativ, neutral eller positiv, "
    "og intet andet."
)
_LABEL = re.compile(r"\b(negativ|neutral|positiv)\b", re.IGNORECASE)


def record_to_sample(record: Mapping[str, Any]) -> Sample:
    text, label = record.get("text"), record.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Angry Tweets text must be a non-empty string")
    if label not in LABELS:
        raise ValueError(f"Unexpected Angry Tweets label: {label!r}")
    return Sample(input=PROMPT.format(text=text), target=label)


def extract_label(text: str) -> str | None:
    labels = {match.lower() for match in _LABEL.findall(text)}
    return next(iter(labels)) if len(labels) == 1 else None


@metric(name="angry_tweets_macro_f1")
def macro_f1() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        pairs = [(s.score.metadata["target"], s.score.metadata["prediction"]) for s in scores]
        values = []
        for label in LABELS:
            tp = sum(t == label and p == label for t, p in pairs)
            fp = sum(t != label and p == label for t, p in pairs)
            fn = sum(t == label and p != label for t, p in pairs)
            denominator = 2 * tp + fp + fn
            values.append(2 * tp / denominator if denominator else 0.0)
        return sum(values) / len(LABELS)
    return compute


@scorer(metrics=[accuracy(), macro_f1()], name="angry_tweets_sentiment")
def sentiment_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        if target.text not in LABELS:
            raise ValueError(f"Unexpected target: {target.text!r}")
        prediction = extract_label(state.output.completion)
        return Score(
            value=int(prediction == target.text), answer=prediction or "",
            metadata={"prediction": prediction, "target": target.text},
        )
    return score


@task(name="angry-tweets")
def angry_tweets(
    revision: str = DEFAULT_REVISION,
    split: str = "test",
    max_gen_toks: int = 32,
    shuffle: bool = False,
    seed: int | None = None,
    limit: int | None = None,
) -> Task:
    if max_gen_toks < 1:
        raise ValueError("max_gen_toks must be >= 1")
    return Task(
        dataset=hf_dataset(
            path="DDSC/angry-tweets", revision=revision, split=split,
            sample_fields=record_to_sample, auto_id=True,
            shuffle=shuffle, seed=seed, limit=limit,
        ),
        solver=[generate(temperature=0, max_tokens=max_gen_toks)],
        scorer=sentiment_scorer(),
    )
