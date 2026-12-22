"""Summarize native verifiers traces without counting infrastructure errors as misses."""
from collections import Counter
import json
from pathlib import Path

OUT = Path('/scratch/project_465002751/rasmus/artifacts/evaluations/apertus-agentic-ucloud-20260909')


def main():
    runs = []
    for path in sorted((OUT / 'traces').glob('apertus-agentic-*/traces.jsonl')):
        rows = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            traces = episode.get('traces', [])
            for trace in traces:
                calls = [c for node in trace['nodes'] for c in node['message'].get('tool_calls', [])]
                repeated = Counter((c.get('name'), c.get('arguments')) for c in calls)
                errors = episode.get('errors', []) + trace.get('errors', [])
                rows.append({
                    'task': trace['task']['data']['name'],
                    'ok': episode.get('ok', False) and trace.get('ok', False),
                    'score': trace.get('rewards', {}).get('solved', {}).get('score'),
                    'stop': trace.get('stop_condition'),
                    "response_cap": bool(trace.get("calls")) and trace["calls"][-1].get("finish_reason") == "length",
                    'turns': len(trace.get('calls', [])),
                    'tool_calls': len(calls),
                    'max_identical_tool_calls': max(repeated.values(), default=0),
                    'completion_tokens': sum(c.get('usage', {}).get('completion_tokens', 0) for c in trace.get('calls', [])),
                    'errors': [{'type': e.get('type'), 'message': e.get('message', '')[:600]} for e in errors],
                })
        valid = [row for row in rows if row['ok']]
        runs.append({'run': path.parent.name, 'valid': len(valid), 'errors': len(rows)-len(valid),
                     'solved': sum(row['score'] == 1 for row in valid),
                     'no_tools': sum(row['tool_calls'] == 0 for row in valid),
                     'turn_caps': sum(row['stop'] == 'max_turns' for row in valid),
                     "response_caps": sum(row["response_cap"] for row in valid),
                     'rows': rows})
    pairs = []
    for suite in ['swe-verified-dev100', 'tblite-v2']:
        prefix = 'apertus-agentic-validated-' + suite + '-'
        members = {run['run'].removeprefix(prefix).removesuffix('-20260909'): run
                   for run in runs if run['run'].startswith(prefix)}
        if len(members) != 3:
            continue
        valid_sets = [{row['task'] for row in run['rows'] if row['ok']} for run in members.values()]
        common = set.intersection(*valid_sets)
        pairs.append({'suite': suite, 'common_valid_tasks': sorted(common),
                      'solved_on_common_tasks': {name: sum(row['score'] == 1 for row in run['rows']
                                                       if row['ok'] and row['task'] in common)
                                                for name, run in members.items()}})
    (OUT / 'results-summary.json').write_text(json.dumps({'runs': runs, 'paired': pairs}, indent=2) + '\n')
    lines = ['# Apertus agentic execution results', '',
             'Smoke/preflight outcomes are diagnostics. The pilot uses 30 SWE and 19 terminal tasks whose supplied reference solutions passed; 15 exclusions from the original 64-task panel were frozen before pilot outcomes in validated-panel.json. '
             'Infrastructure errors are separate from scored misses; comparisons use common valid tasks. '
             'The training-overlap audit remains partial.', '',
             '| Run | Valid | Errors | Solved | No tools | Turn cap | Response cap |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for run in runs:
        lines.append('| {run} | {valid} | {errors} | {solved} | {no_tools} | {turn_caps} | {response_caps} |'.format(**run))
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
