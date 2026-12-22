#!/usr/bin/env python3
"""Read verifiers single-agent episodes into derived Inspect logs; never run a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalMetric, EvalResults, EvalSample, EvalScore, EvalSpec, write_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser
from inspect_ai.scorer import Score
from inspect_ai.tool import ToolCall
from inspect_ai._util.content import ContentReasoning, ContentText
from inspect_ai._util.error import EvalError


def utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def read_episodes(path: Path) -> list[dict]:
    # The harness appends whole episodes. A trailing partial write is retried.
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b'\n') and line.strip()]


def message(raw: dict):
    role = raw['role']
    content = raw.get('content') or ''
    if not isinstance(content, str):
        raise ValueError('Unsupported verifiers content type; preserve source and update importer')
    if role == 'system':
        return ChatMessageSystem(content=content)
    if role == 'user':
        return ChatMessageUser(content=content)
    if role == 'tool':
        return ChatMessageTool(content=content, tool_call_id=raw.get('tool_call_id'), function=raw.get('name'))
    if role != 'assistant':
        raise ValueError(f'Unsupported message role: {role}')
    calls = []
    for call in raw.get('tool_calls', []):
        arguments = call['arguments']
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                # Display malformed arguments verbatim, without executing anything.
                arguments = {'unparsed_arguments': arguments}
        if not isinstance(arguments, dict):
            arguments = {'unparsed_arguments': arguments}
        calls.append(ToolCall(id=call['id'], function=call['name'], arguments=arguments))
    blocks = []
    if raw.get('reasoning_content'):
        blocks.append(ContentReasoning(reasoning=raw['reasoning_content']))
    if content:
        blocks.append(ContentText(text=content))
    return ChatMessageAssistant(content=blocks or '', tool_calls=calls or None)


def convert(path: Path, expected: int, *, task_name: str = "tblite19-traces",
            display_name: str = "TBLite 19 — imported agent traces") -> EvalLog | None:
    episodes = read_episodes(path)
    if not episodes:
        return None
    samples = []
    rewards = []
    starts = []
    models = set()
    attempts = {}
    for episode in episodes:
        traces = episode['traces']
        if len(traces) != 1:
            raise ValueError('This importer requires one agent trace per episode')
        trace = traces[0]
        models.add(trace['agent']['config']['model'])
        task = episode['task']['data']
        start = trace.get('timing', {}).get('start', path.stat().st_mtime)
        starts.append(start)
        ok = episode.get('ok', False) and trace.get('ok', False)
        solved = (trace.get('rewards', {}).get('solved') or {}).get('score')
        if ok and solved is None:
            raise ValueError('Valid episode has no solved grade')
        errors = [*episode.get('errors', []), *trace.get('errors', [])]
        # Follow the final path through the message DAG. Do not duplicate branches.
        nodes = trace['nodes']; chain = []; index = len(nodes) - 1
        while index >= 0:
            node = nodes[index]; chain.append(node)
            parent = node.get('parent')
            if parent is None:
                parent = -1
            if not isinstance(parent, int) or parent >= index:
                raise ValueError('Invalid trace parent link')
            index = parent
        messages = [message(n['message']) for n in reversed(chain)]
        # The pinned viewer calls Object.keys(sample.scores); None is omitted
        # by the log writer. An explicit empty map keeps errors ungraded.
        score = {}
        if ok:
            rewards.append(float(solved))
            score = {'solved': Score(value=float(solved), answer='solved' if solved == 1 else 'not solved', explanation='Original verifiers solved reward; no rescoring.')}
        error = None if ok else EvalError(message=json.dumps(errors, ensure_ascii=False) or 'Invalid rollout', traceback='Original harness errors are retained in sample metadata.', traceback_ansi='')
        attempts[task['name']] = attempts.get(task['name'], 0) + 1
        samples.append(EvalSample(
            id=task['name'], epoch=attempts[task['name']], input=task['prompt'], target='Pass the task verifier',
            messages=messages, scores=score, error=error, started_at=utc(start),
            metadata={'episode_id':episode['id'], 'trace_id':trace['id'], 'valid_rollout':ok,
                      'stop_condition':trace.get('stop_condition'), 'errors':errors,
                      'source_file':str(path), 'source_node_count':len(nodes), 'displayed_node_count':len(chain),
                      'task_name':task['name'], 'harness_timing':trace.get('timing', {})},
        ))
    if len(models) != 1:
        raise ValueError('Mixed models in one run')
    n = len(samples); invalid = n - len(rewards)
    metrics = {'valid_fraction': EvalMetric(name='valid_fraction', value=len(rewards)/n)}
    if rewards:
        metrics['mean'] = EvalMetric(name='mean', value=sum(rewards)/len(rewards))
    identity = hashlib.sha256(path.parent.name.encode()).hexdigest()[:24]
    return EvalLog(
        status='started' if n < expected else ('error' if invalid else 'success'),
        eval=EvalSpec(created=utc(min(starts)), task=task_name, task_id=identity,
                      eval_id=identity, run_id=episodes[0]['run']['id'],
                      task_display_name=display_name,
                      dataset=EvalDataset(name=display_name, samples=len(attempts), shuffled=False),
                      model=next(iter(models)), config=EvalConfig(epochs=max(attempts.values())),
                      metadata={'source_file':str(path), 'source_run':path.parent.name, 'expected_rollouts':expected,
                                'imported_rollouts':n, 'invalid_rollouts':invalid,
                                'live_scope':'Finished rollout snapshots only; no live per-tool streaming',
                                'score_scope':'Solved mean excludes invalid rollouts; validity reported separately'}),
        samples=samples,
        results=EvalResults(total_samples=expected, completed_samples=n,
                            scores=[EvalScore(name='solved', scorer='verifiers/solved', scored_samples=len(rewards),
                                              unscored_samples=invalid, metrics=metrics)]),
        error=EvalError(message=f'{invalid} invalid rollout(s)', traceback='See sample errors and original traces.', traceback_ansi='') if n >= expected and invalid else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--expected', type=int, default=19)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    args.state = args.state.resolve()
    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state/'import.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen = {}
        while True:
            for source in sorted(args.source.glob(args.prefix+'*/traces.jsonl')):
                st = source.stat(); signature = (st.st_mtime_ns, st.st_size)
                if seen.get(source) == signature:
                    continue
                log = convert(source, args.expected)
                if log is None:
                    continue
                target_dir = args.output/(source.parent.name+'-inspect-import')
                target_dir.mkdir(parents=True, exist_ok=True)
                name = log.eval.created[:19].replace(':', '-')+'_tblite19-traces_'+log.eval.task_id+'.eval'
                target = target_dir/name
                temporary = target.with_suffix('.partial')
                write_eval_log(log, temporary, format='eval')
                temporary.replace(target)
                seen[source] = signature
                print(json.dumps({'source':str(source), 'output':str(target), 'samples':len(log.samples), 'status':log.status}), flush=True)
            if not args.watch:
                return
            (args.state/'heartbeat.json').write_text(json.dumps({'updated':time.time(), 'sources_seen':len(seen), 'pid':os.getpid()})+'\n')
            time.sleep(30)


if __name__ == '__main__':
    main()
