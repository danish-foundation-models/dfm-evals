"""Paired inference-format probes against the native managed local server."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import zipfile

from transformers import AutoTokenizer
from inspect_evals.bfcl.utils.tool_parsing import create_tool_info_from_dict

ROOT = Path('/scratch/project_465002751/rasmus')
OUT = ROOT/'artifacts/evaluations/apertus-diagnosis-20260907'


def main():
    OUT.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL'])
    samples = []
    for family, task in [('core', 'inspect_evals/gsm8k'), ('core', 'inspect_evals/mmlu_0_shot'),
                         ('core', 'ifeval-da'), ('bfcl', 'apertus_bfcl_category')]:
        candidates = []
        for path in (ROOT/f'artifacts/evaluations/logs/apertus-comparison-sft471-{family}-20260907').glob('*.eval'):
            with zipfile.ZipFile(path) as archive:
                header = json.loads(archive.read('header.json'))
                if header['eval']['task'] != task:
                    continue
                if family == 'bfcl' and header['eval']['task_args']['categories'] != 'simple_python':
                    continue
                for name in archive.namelist():
                    if name.startswith('samples/') and name.endswith('.json'):
                        sample = json.loads(archive.read(name))
                        sample['task'] = task
                        candidates.append(sample)
        candidates.sort(key=lambda s: hashlib.sha256(f"4242:{s['id']}".encode()).hexdigest())
        samples.extend(candidates[:16])
    requests = []
    for sample in samples:
        messages = [{k: m[k] for k in ['role', 'content', 'tool_calls', 'tool_call_id', 'name'] if k in m}
                    for m in sample['messages'][:-1]]
        tool_specs = sample.get('metadata', {}).get('tools')
        tool_infos = [{'type': 'function', 'function': create_tool_info_from_dict(t).model_dump(exclude_none=True)}
                      for t in tool_specs] if tool_specs else None
        rendered = tokenizer.apply_chat_template(messages, tools=tool_infos, tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        for mode in ['chat_off', 'chat_on', 'raw_off', 'raw_bare', 'raw_bos_off']:
            body = {'model': os.environ['MODEL'], 'temperature': 0, 'seed': 4242,
                    'max_tokens': 4096, 'stop': ['<|assistant_end|>']}
            if mode.startswith('chat'):
                endpoint = '/chat/completions'
                body.update(messages=messages, chat_template_kwargs={'enable_thinking': mode == 'chat_on'})
                if tool_infos:
                    body.update(tools=tool_infos, tool_choice='auto')
            else:
                endpoint = '/completions'
                prompt = rendered
                if mode == 'raw_bare':
                    assert prompt.endswith('<think>\n\n</think>\n\n')
                    prompt = prompt.removesuffix('<think>\n\n</think>\n\n')
                if mode == 'raw_bos_off':
                    prompt = tokenizer.bos_token + prompt
                body['prompt'] = tokenizer.encode(prompt, add_special_tokens=False)
            requests.append((sample, mode, endpoint, body))

    def run(item):
        sample, mode, endpoint, body = item
        request = urllib.request.Request(os.environ['VLLM_BASE_URL'].rstrip('/') + endpoint,
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer '+os.environ['VLLM_API_KEY'],
                                                     'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
        return {'task': sample['task'], 'id': sample['id'], 'mode': mode, 'target': sample['target'],
                'input': sample['input'], 'metadata': sample.get('metadata'),
                'original_scores': sample['scores'], 'response': result}

    output = OUT/(os.environ['DFM_EVALS_RUN_LABEL']+'.jsonl')
    with output.open('x') as handle, concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        for i, result in enumerate(executor.map(run, requests), 1):
            handle.write(json.dumps(result, ensure_ascii=False)+'\n')
            handle.flush()
            if i % 32 == 0:
                print(f'Completed {i}/{len(requests)} diagnostic requests', flush=True)
    print('Diagnostic outputs:', output, flush=True)


if __name__ == '__main__':
    main()
