"""Measure action repetition in saved native agent traces without changing scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def canonical_call(call):
    args = call.get('arguments')
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return json.dumps([call.get('name'), args], sort_keys=True, ensure_ascii=False)


def longest_cycle(values):
    best = 0
    for start in range(len(values)):
        for period in range(1, min(6, (len(values)-start)//2)+1):
            end = start + period
            while end < len(values) and values[end] == values[start+(end-start)%period]:
                end += 1
            if end-start >= 2*period:
                best = max(best, end-start)
    return best


def audit(trace_file):
    rows = []
    for line in trace_file.open():
        if not line.endswith('\n'):
            break
        episode = json.loads(line)
        for trace in episode.get('traces', []):
            errors = trace.get('errors') or []
            context_exhausted = any(
                e.get('type') == 'ProviderError' and e.get('status_code') == 400
                and "maximum context length" in e.get('message', '')
                and 'input_tokens' in e.get('message', '')
                for e in errors
            )
            calls = []; observations = {}; ids = []
            for node in trace.get('nodes', []):
                message = node['message']
                for call in message.get('tool_calls', []):
                    calls.append(canonical_call(call)); ids.append(call.get('id'))
                if message.get('role') == 'tool':
                    ident = message.get('tool_call_id')
                    if ident:
                        observations[ident] = hashlib.sha256(json.dumps(message.get('content'),sort_keys=True).encode()).hexdigest()
            observed = [(c, observations[i]) if i in observations else (c, f'unobserved-{j}') for j,(c,i) in enumerate(zip(calls,ids))]
            valid = episode.get('ok', False) and trace.get('ok', False)
            row = {'task':trace['task']['data']['name'], 'valid':valid,
                   'error_types':[e.get('type', 'unknown') for e in errors],
                   'context_exhausted':context_exhausted,
                   'score':((trace.get('rewards') or {}).get('solved') or {}).get('score'),
                   'stop':trace.get('stop_condition'), 'tool_calls':len(calls),
                   'duplicate_calls':len(calls)-len(set(calls)),
                   'longest_call_cycle':longest_cycle(calls),
                   'longest_unchanged_observation_cycle':longest_cycle(observed),
                   'calls_with_linked_observations':sum(i in observations for i in ids),
                   'response_cap':any(c.get('finish_reason')=='length' for c in trace.get('calls', []))}
            rows.append(row)
    return {'trace_file':str(trace_file), 'attempts':len(rows),
            'valid':sum(r['valid'] for r in rows),
            'valid_solved':sum(r['valid'] and r['score']==1 for r in rows),
            'context_exhausted':sum(r['context_exhausted'] for r in rows),
            'error_types':dict(Counter(e for r in rows for e in r['error_types'])),
            'turn_caps':sum(r['stop']=='max_turns' for r in rows),
            'cycles_at_least_50_calls':sum(r['longest_call_cycle']>=50 for r in rows),
            'tool_calls':sum(r['tool_calls'] for r in rows),
            'duplicate_calls':sum(r['duplicate_calls'] for r in rows), 'rows':rows,
            'interpretation':'Repetition is diagnostic, not a grader. Missing observation linkage is unmeasured; final grader success does not establish when success occurred.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=audit(args.traces)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()
