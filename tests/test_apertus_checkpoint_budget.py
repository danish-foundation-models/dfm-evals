"""Verify the actual MMLU solver's model request, not only the suite's global cap."""
import importlib
from pathlib import Path

from inspect_ai import eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model

from dfm_evals.cli import _load_named_suites


def test_mmlu_thinking_budget_reaches_model(tmp_path, monkeypatch):
    mmlu = importlib.import_module('inspect_evals.mmlu.mmlu')
    monkeypatch.setattr(mmlu, 'get_mmlu_dataset', lambda *a, **kw: MemoryDataset([
        Sample(input='What is 2 + 2?', choices=['4', '5', '6', '7'], target='A'),
    ]))
    suites = _load_named_suites(str(Path(__file__).resolve().parents[1] / 'configs/apertus_checkpoint_v6.yaml'))
    prompts = []
    for name, expected in [('apertus_checkpoint_core', 16), ('apertus_checkpoint_core_thinking', 8192)]:
        task_spec = next(t for t in suites[name].tasks if t.name == 'inspect_evals/mmlu_0_shot')
        args = dict(arg.split('=', 1) for arg in task_spec.args if '=' in arg)
        kwargs = {'shuffle': False}
        if 'max_non_cot_tokens' in args:
            kwargs['max_non_cot_tokens'] = int(args['max_non_cot_tokens'])
        requests = []

        def output(input, tools, tool_choice, config):
            requests.append(config.max_tokens)
            prompts.append([m.content for m in input])
            return ModelOutput.from_content(model='mockllm/model', content='ANSWER: A')

        model = get_model('mockllm/model', custom_outputs=output)
        logs = eval(mmlu.mmlu_0_shot(**kwargs), model=model, max_tokens=8192,
                    log_dir=str(tmp_path / name), display='none')
        assert logs[0].status == 'success'
        assert requests == [expected]
        assert logs[0].results.scores[0].metrics['accuracy'].value == 1
    assert prompts[0] == prompts[1]
