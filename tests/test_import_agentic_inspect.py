"""Exercise the serialized contract consumed by Inspect View, including errors."""
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest
from inspect_ai.log import write_eval_log

spec = importlib.util.spec_from_file_location(
    "import_agentic_inspect", Path(__file__).parents[1] / "lumi/import_agentic_inspect.py"
)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


@pytest.mark.parametrize("include_valid", [False, True])
def test_ungraded_errors_have_viewer_safe_scores(tmp_path, include_valid):
    episodes = []
    for ok in ([False, True] if include_valid else [False]):
        error = {"type": "ProviderError", "message": "Context limit exceeded"}
        episodes.append({
            "id": str(ok), "ok": ok, "run": {"id": "run"},
            "task": {"data": {"name": str(ok), "prompt": "Solve task"}},
            "errors": [] if ok else [error],
            "traces": [{
                "id": str(ok), "ok": ok,
                "agent": {"config": {"model": "test-model"}},
                "timing": {"start": 1}, "stop_condition": "agent_completed" if ok else "error",
                "nodes": [{"parent": -1, "message": {"role": "user", "content": "Solve task"}}],
                "rewards": {"solved": {"score": 1}} if ok else {},
            }],
        })
    source = tmp_path / "traces.jsonl"
    original = "".join(json.dumps(e) + "\n" for e in episodes)
    source.write_text(original)
    log = importer.convert(source, expected=len(episodes))
    target = tmp_path / "import.eval"
    write_eval_log(log, target, format="eval")
    with zipfile.ZipFile(target) as archive:
        samples = [json.loads(archive.read(n)) for n in archive.namelist() if n.startswith("samples/")]
    assert all(isinstance(s["scores"], dict) for s in samples)
    invalid = next(s for s in samples if s["id"] == "False")
    assert invalid["scores"] == {}
    assert "Context limit exceeded" in invalid["error"]["message"]
    assert log.results.scores[0].unscored_samples == 1
    if include_valid:
        valid = next(s for s in samples if s["id"] == "True")
        assert valid["scores"]["solved"]["value"] == 1
        assert log.results.scores[0].metrics["mean"].value == 1
    else:
        assert "mean" not in log.results.scores[0].metrics
    assert source.read_text() == original


def test_repeated_task_attempts_and_null_root_preserve_conversation(tmp_path):
    episodes = [{"id": str(i), "ok": True, "run": {"id": "run"},
        "task": {"data": {"name": "same-task", "prompt": "Solve task"}},
        "traces": [{"id": str(i), "ok": True,
            "agent": {"config": {"model": "model"}},
            "nodes": [{"parent": None, "message": {"role": "user", "content": "Solve task"}},
                      {"parent": 0, "message": {"role": "assistant", "content": "Answer"}}],
            "rewards": {"solved": {"score": i}}}]} for i in range(2)]
    source = tmp_path / "traces.jsonl"
    source.write_text("".join(json.dumps(e) + "\n" for e in episodes))
    log = importer.convert(source, 2, task_name="swe-calibration", display_name="SWE calibration")
    assert [(s.id, s.epoch) for s in log.samples] == [("same-task", 1), ("same-task", 2)]
    assert all(len(s.messages) == 2 for s in log.samples)
    assert log.eval.dataset.samples == 1
    assert log.eval.config.epochs == 2
    assert log.eval.task == "swe-calibration"
