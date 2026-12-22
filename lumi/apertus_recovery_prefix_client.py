"""Replay one next action after a source-data error; never execute generated commands."""
import ast
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time
import urllib.request

BENCH = Path('/scratch/project_465002751/rasmus')
OUT = BENCH / 'artifacts/evaluations/apertus-recovery-prefix-20260909'
SNAPSHOT = BENCH / 'artifacts/builds/apertus-sft-v6-20260907/dynamic-r5/runtime/scripts'
MODEL = BENCH / 'artifacts/models/apertus-8b-2509-qwen35-agentic-apertus-tokens-sft-v6-8n-128k-cp4-bs16-lr1e5-s1494-rope16-r1-1494-core-thinking-false-eval'
VERSION = 'qwen35_official_agentic_tool_calls_preserve_think_all_turns_sft_v3'
ERROR = re.compile(r'Traceback \(most recent call last\)|(?:^|\n)(?:bash:|/bin/bash:)[^\n]*(?:No such file or directory|command not found)|(?:^|\n)(?:ModuleNotFoundError|SyntaxError|FileNotFoundError):', re.M)


def function(call):
    f = copy.deepcopy(call.get('function', call))
    if isinstance(f['arguments'], str):
        f['arguments'] = json.loads(f['arguments'])
    return f


def action_key(message):
    return json.dumps([function(c) for c in message.get('tool_calls', [])], sort_keys=True) if message.get('tool_calls') else message.get('content', '')


def converted_call(call):
    f = function(call)
    name, a = f['name'], f['arguments']
    if name in {'bash', 'execute_bash'}:
        if a.get('is_input'):
            raise ValueError('interactive stdin has no faithful bash-call mapping')
        new = {'name': 'bash', 'arguments': {'command': a['command']}}
    elif name in {'str_replace_editor', 'str_replace_based_edit_tool', 'edit'}:
        command = a.get('command', 'str_replace')
        if command == 'str_replace':
            new = {'name': 'edit', 'arguments': {k: a.get(k, '') for k in ['path', 'old_str', 'new_str']}}
        elif command == 'view':
            view = a.get('view_range')
            cmd = 'cat -n -- ' + shlex.quote(a['path'])
            if view:
                end = '$' if view[1] == -1 else str(view[1])
                cmd += ' | sed -n ' + shlex.quote(str(view[0]) + ',' + end + 'p')
            new = {'name': 'bash', 'arguments': {'command': cmd}}
        elif command == 'create':
            code = 'from pathlib import Path; Path(' + repr(a['path']) + ').write_text(' + repr(a['file_text']) + ')'
            new = {'name': 'bash', 'arguments': {'command': 'python3 -c ' + shlex.quote(code)}}
        else:
            raise ValueError('unsupported editor operation ' + command)
    else:
        raise ValueError('unsupported tool ' + name)
    return {'id': call.get('id', 'replay'), 'type': 'function', 'function': new}


def tools_schema():
    p = BENCH / 'tmp/apertus-agentic-ucloud-20260909/verifiers/verifiers/v1/harnesses/bash/program.py'
    nodes = ast.parse(p.read_text()).body
    return [ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in {'BASH_TOOL', 'EDIT_TOOL'} for t in n.targets)]


def eval_format(row, terminal):
    system = (BENCH / 'artifacts/evaluations/apertus-agentic-ucloud-20260909/agent_system_prompt.txt').read_text()
    result = {'messages': [{'role': 'system', 'content': system}], 'tools': tools_schema()}
    pending = None
    for i, original in enumerate(row['messages']):
        m = copy.deepcopy(original)
        if m['role'] == 'system':
            continue
        if terminal:
            if i == 0:
                marker = 'Task Description:'
                if marker not in m['content']:
                    raise ValueError('missing terminal task marker')
                m['content'] = m['content'].split(marker, 1)[1].lstrip()
            elif m['role'] == 'assistant':
                action = json.loads(m['content'])
                commands = [c['keystrokes'] for c in action['commands']]
                if not commands or any(re.search(r'(^|\s)C-[cdz](\s|$)', c) for c in commands):
                    raise ValueError('empty/poll/interactive terminal action')
                pending = 'terminal-' + str(i)
                m['content'] = action['analysis'] + '\n' + action['plan']
                m['tool_calls'] = [{'id': pending, 'type': 'function', 'function': {'name': 'bash', 'arguments': {'command': '\n'.join(commands)}}}]
            elif m['role'] == 'user':
                if pending is None:
                    raise ValueError('terminal observation without action')
                m.update(role='tool', tool_call_id=pending, name='bash')
        else:
            if m.get('tool_calls'):
                m['tool_calls'] = [converted_call(c) for c in m['tool_calls']]
                pending = m['tool_calls'][-1]
            elif m['role'] == 'tool':
                if pending is None:
                    raise ValueError('tool observation without action')
                m.update(tool_call_id=pending['id'], name=pending['function']['name'])
        result['messages'].append(m)
    return result


def prepare():
    sys.path.insert(0, str(SNAPSHOT))
    from transformers import AutoTokenizer
    from sft_semantic_checks import prepare_example
    from sft_preprocess import to_text
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    target = {'openhands': 2, 'sweagent': 2, 'terminus-2': 4}
    selected, seen, skipped = [], set(), {}
    for dirname, terminal in [('nvidia-open-swe-traces-apertus-128k-v1', False), ('nemotron-terminal-skill-apertus-128k-v1', True)]:
        path = BENCH / 'artifacts/datasets/curated' / dirname / 'curated.jsonl'
        with path.open() as handle:
            for row_idx, line in enumerate(handle):
                row = json.loads(line)
                group = 'terminus-2' if terminal else row['curation']['harness']
                if target.get(group, 0) <= 0:
                    if terminal or all(target[g] <= 0 for g in ['openhands', 'sweagent']):
                        break
                    continue
                task_id = row['curation'].get('instance_id', row['curation'].get('task_id'))
                if task_id in seen:
                    continue
                ms = row['messages']
                for i in range(2, len(ms) - 1):
                    m = ms[i]
                    if m['role'] != ('user' if terminal else 'tool') or not ERROR.search(m.get('content', '')):
                        continue
                    if ms[i-1]['role'] != 'assistant' or ms[i+1]['role'] != 'assistant':
                        continue
                    if action_key(ms[i-1]) == action_key(ms[i+1]):
                        continue
                    prefix = {'messages': ms[:i+1], 'tools': row.get('tools', [])}
                    if len(json.dumps(prefix)) > 160000:
                        continue
                    canonical, failure = prepare_example(prefix)
                    if failure:
                        skipped[failure] = skipped.get(failure, 0) + 1
                        continue
                    try:
                        converted = eval_format(canonical, terminal)
                    except ValueError as error:
                        skipped[str(error)] = skipped.get(str(error), 0) + 1
                        continue
                    prompts = {}
                    for fmt, payload in [('native', canonical), ('eval_format', converted)]:
                        for mode in ['thinking', 'direct']:
                            p = copy.deepcopy(payload)
                            if mode == 'direct':
                                for msg in p['messages']:
                                    msg.pop('reasoning_content', None)
                            text = to_text(p, 'text', tokenizer=tok, use_chat_template=True, add_generation_prompt=True,
                                           drop_samples_with_unparsed_tool_calls=True, text_preprocess_format_version=VERSION)
                            if mode == 'direct':
                                assert text.endswith('<think>\n')
                                text += '\n</think>\n\n'
                            prompts[fmt + '-' + mode] = text
                    sizes = {k: len(tok.encode(v, add_special_tokens=False)) for k, v in prompts.items()}
                    if max(sizes.values()) > 48000:
                        continue
                    sample = {'id': group + '-' + str(row_idx) + '-' + str(i), 'group': group, 'source_path': str(path),
                              'row_index': row_idx, 'row_sha256': hashlib.sha256(line.encode()).hexdigest(), 'task_id': task_id,
                              'observation_index': i, 'provenance': row['curation'], 'observation': m['content'],
                              'previous_action': ms[i-1], 'reference_next': ms[i+1], 'prompts': prompts, 'prompt_tokens': sizes}
                    selected.append(sample); seen.add(task_id); target[group] -= 1
                    print('SELECTED', sample['id'], task_id, sizes, flush=True)
                    break
    assert all(n == 0 for n in target.values()), (target, skipped)
    with (OUT / 'samples.json').open('x') as f:
        json.dump(selected, f, indent=2)
    (OUT / 'selection.json').write_text(json.dumps({'remaining': target, 'skipped': skipped,
        'selection': 'First eligible distinct tasks with actual error output and changed teacher action; 2 OpenHands, 2 SWE-agent, 4 Terminus2.',
        'scope': 'Curated training-source prefixes; not held-out. Eval-format is a transcript-format transfer probe, not a live equivalent replay. No tools execute.',
        'direct': 'Prior explicit reasoning removed; empty thinking prefix for current response.',
        'native': 'Pinned training semantic normalizer, message renderer, and deployed checkpoint template.',
        'eval_format': 'Original observation text preserved; source system/interface instructions replaced; supported tool history mapped to bash/edit. Terminal batches become a bash call; timing and PTY persistence are not simulated.'}, indent=2))


def run():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ['MODEL'])
    samples = json.loads((OUT / 'samples.json').read_text())
    runlabel = os.environ['DFM_EVALS_RUN_LABEL']
    path = OUT / (runlabel + '-responses.jsonl')
    def request(item):
        sample, arm, prompt = item
        tokens = tok.encode(prompt, add_special_tokens=False)
        limit = 8192 if arm.endswith('-thinking') else 2048
        assert len(tokens) + limit <= 65536
        body = {'model': os.environ['MODEL'], 'prompt': tokens, 'temperature': 0, 'max_tokens': limit,
                'seed': 4242, 'stop': ['<|assistant_end|>'], 'skip_special_tokens': False}
        req = urllib.request.Request(os.environ['VLLM_BASE_URL'].rstrip('/') + '/completions', data=json.dumps(body).encode(),
            headers={'Authorization': 'Bearer ' + os.environ['VLLM_API_KEY'], 'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as response:
            result = json.load(response)
        return {'id': sample['id'], 'group': sample['group'], 'arm': arm, 'seconds': time.monotonic()-start, 'response': result}
    (OUT / (runlabel + '-protocol.json')).write_text(json.dumps({'model': os.environ['MODEL'],
        'samples_sha256': hashlib.sha256((OUT/'samples.json').read_bytes()).hexdigest(),
        'client_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'requests': len(samples)*4,
        'temperature': 0, 'thinking_budget': 8192, 'direct_budget': 2048, 'endpoint': 'raw token completions, no tool execution'}, indent=2))
    items = [(s, a, p) for s in samples for a, p in s['prompts'].items()]
    with path.open('x') as f, concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for n, result in enumerate(pool.map(request, items), 1):
            f.write(json.dumps(result) + '\n'); f.flush()
            print('DONE', n, '/', len(items), result['id'], result['arm'], result['response']['choices'][0]['finish_reason'], flush=True)


if __name__ == '__main__':
    if '--prepare' in sys.argv:
        prepare()
    else:
        run()
