"""Isolated decoding and reasoning-boundary diagnostics via a native local vLLM server."""
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request

from transformers import AutoTokenizer

ROOT = Path('/pfs/lustrep4/scratch/project_465002751/rasmus')
OUT = Path(os.environ.get('APERTUS_LOOP_DIAG_DIR', str(ROOT / 'artifacts/evaluations/apertus-loop-diagnostics-20260908')))


def main():
    samples = json.loads((OUT / 'samples.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL'])
    manifest = {'model': os.environ['MODEL'], 'samples_sha256': hashlib.sha256((OUT / 'samples.json').read_bytes()).hexdigest(),
                'client_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'max_generation_tokens': 8192,
                'arms': {'greedy': [0, 1, 4242], 'sample_a': [0.6, 0.95, 4242], 'sample_b': [0.6, 0.95, 4243]},
                'gold_prefixes': '50%,90%,100% of supplied retained reasoning tokens; no closing tag supplied',
                'forced_final': 'greedy empty-final IFEval cases only; retain first1024 reasoning tokens, inject closing tag, allow2048 final tokens',
                'endpoint': 'raw completions with special tokens preserved; direct raw arm checks format compatibility',
                'closing_token_ids': tokenizer.encode('</think>', add_special_tokens=False),
                'assistant_end_token_ids': tokenizer.encode('<|assistant_end|>', add_special_tokens=False)}
    (OUT / 'protocol.json').write_text(json.dumps(manifest, indent=2) + '\n')
    all_results = []
    output = OUT / 'responses.jsonl'

    def request(item):
        sample, arm, tokens, settings = item
        body = {'model': os.environ['MODEL'], 'prompt': tokens, 'temperature': 0,
                'max_tokens': 8192, 'seed': 4242, 'top_p': 1,
                'stop': ['<|assistant_end|>'], 'skip_special_tokens': False, **settings}
        req = urllib.request.Request(os.environ['VLLM_BASE_URL'].rstrip('/') + '/completions',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + os.environ['VLLM_API_KEY'],
                                                     'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as response:
            result = json.load(response)
        choice = result['choices'][0]
        text = choice['text']
        if arm == 'direct' or arm == 'forced_final_1024':
            reasoning, final = '', text
        elif '</think>' in text:
            reasoning, final = text.split('</think>', 1)
        else:
            reasoning, final = text, ''
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', reasoning) if len(s.strip()) >= 40]
        counts = collections.Counter(sentences)
        stats = {'empty_final': not final.strip(), 'has_close': '</think>' in text,
                 'capped': choice['finish_reason'] == 'length',
                 'max_sentence_repeats': max(counts.values(), default=0)}
        return {'group': sample['group'], 'id': sample['id'], 'arm': arm,
                'prompt_tokens': len(tokens), 'request_settings': settings,
                'seconds': time.monotonic() - start, 'stats': stats,
                'response': result}

    def phase(items, handle, phase_name):
        print(f'Start {phase_name}: {len(items)} requests', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            futures = [pool.submit(request, item) for item in items]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                result = future.result()
                all_results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + '\n')
                handle.flush()
                if i % 16 == 0 or i == len(items):
                    print(f'{phase_name}: {i}/{len(items)}', flush=True)

    with output.open('x') as handle:
        items = []
        for sample in samples:
            for arm, (temp, top_p, seed) in manifest['arms'].items():
                tokens = tokenizer.encode(sample['prefix'], add_special_tokens=False)
                items.append((sample, arm, tokens, {'temperature': temp, 'top_p': top_p, 'seed': seed}))
            tokens = tokenizer.encode(sample['direct_prefix'], add_special_tokens=False)
            items.append((sample, 'direct', tokens, {}))
        phase(items, handle, 'free_generation')
        items = []
        for sample in samples:
            if 'gold_reasoning' not in sample:
                continue
            prefix_len = len(tokenizer.encode(sample['prefix'], add_special_tokens=False))
            tokens = tokenizer.encode(sample['prefix'] + sample['gold_reasoning'] + '\n', add_special_tokens=False)
            for fraction in [0.5, 0.9, 1.0]:
                cut = prefix_len + int((len(tokens) - prefix_len) * fraction)
                items.append((sample, f'gold_{int(fraction * 100)}', tokens[:cut], {}))
            gold = tokenizer.encode(sample['prefix'] + sample['gold_reasoning'] + '\n</think>\n\n' + sample['gold_final'] + '<|assistant_end|>', add_special_tokens=False)
            items.append((sample, 'gold_logprobs', gold, {'echo': True, 'logprobs': 1, 'max_tokens': 1}))
        by_key = {(s['group'], s['id']): s for s in samples}
        for result in all_results:
            if result['arm'] != 'greedy' or not result['group'].startswith('ifeval') or not result['stats']['empty_final']:
                continue
            sample = by_key[result['group'], result['id']]
            reason = result['response']['choices'][0]['text']
            reason_ids = tokenizer.encode(reason, add_special_tokens=False)[:1024]
            prompt = sample['prefix'] + tokenizer.decode(reason_ids, skip_special_tokens=False) + '\n</think>\n\n'
            items.append((sample, 'forced_final_1024', tokenizer.encode(prompt, add_special_tokens=False), {'max_tokens': 2048}))
        phase(items, handle, 'prefix_and_transition')
    print(f'Finished {len(all_results)} requests: {output}', flush=True)


if __name__ == '__main__':
    main()
