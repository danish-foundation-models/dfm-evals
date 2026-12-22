import asyncio
from types import SimpleNamespace

import pytest
from inspect_ai.scorer import SampleScore, Target

from dfm_evals.tasks.angry_tweets import extract_label, macro_f1, record_to_sample, sentiment_scorer


@pytest.mark.parametrize('text,expected', [
    ('positiv', 'positiv'), ('Neutral.', 'neutral'), ('Sentiment: negativ.', 'negativ'),
    ('positiv eller negativ', None), ('positiv positiv', 'positiv'),
    ('positivitet', None), ('', None), ('ved ikke', None),
])
def test_parser(text, expected):
    assert extract_label(text) == expected


@pytest.mark.parametrize('label', ['negativ', 'neutral', 'positiv'])
def test_dataset_labels(label):
    sample = record_to_sample({'text': 'En tekst', 'label': label})
    assert sample.target == label
    assert 'En tekst' in sample.input


def test_bad_record_fails():
    with pytest.raises(ValueError):
        record_to_sample({'text': 'En tekst', 'label': 0})


def test_invalid_outputs_count_as_errors_without_creating_fourth_class():
    scores = []
    for target, completion in [('negativ', 'negativ'), ('neutral', 'neutral'), ('positiv', 'ved ikke')]:
        state = SimpleNamespace(output=SimpleNamespace(completion=completion))
        score = asyncio.run(sentiment_scorer()(state, Target(target)))
        scores.append(SampleScore(score=score))
    assert [s.score.value for s in scores] == [1, 1, 0]
    assert macro_f1()(scores) == pytest.approx(2 / 3)
