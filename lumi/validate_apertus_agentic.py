"""Validate every selected Harbor gold solution through the native UCloud runtime."""
import asyncio
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from dotenv import dotenv_values
from verifiers.v1.harnesses.bash.harness import PROGRAM_SOURCE
from verifiers.v1.runtimes import provision_runtime
from verifiers.v1.tasksets.harbor.taskset import HarborConfig, HarborTask, make_tar, parse_task
from verifiers_ucloud import UCloudRuntimeConfig

BENCH = Path('/scratch/project_465002751/rasmus')
OUT = BENCH / 'artifacts/evaluations/apertus-agentic-ucloud-20260909'


async def validate(row, semaphore):
    name, suite = row['name'], row['suite']
    output = OUT / 'panel-gold' / (name + '.json')
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get('ok'):
            return previous
        raise RuntimeError(f'Previous failed validation needs review: {name}')
    async with semaphore:
        task_dir = OUT / 'panel-datasets' / suite / name
        deadline = time.monotonic() + 7200
        while True:
            # A manifest pins the completed build; task.toml is written next.
            path = task_dir / 'task.toml'
            if path.exists() and 'docker_image' in path.read_text():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{name}: image preparation not ready')
            await asyncio.sleep(10)
        task = HarborTask(parse_task(task_dir, 0, HarborConfig(require_image=True)))
        resources = {k: v for k, v in task.data.resources.model_dump().items() if v is not None}
        config = UCloudRuntimeConfig(image=task.data.image, workdir=task.data.workdir,
                                    ttl_seconds=10800, create_timeout_seconds=900,
                                    labels={'purpose': 'apertus-pilot-gold'}, **resources)
        metrics = {}
        record = {'task': name, 'suite': suite, 'image': task.data.image, 'ok': False}
        print('GOLD_START', suite, name, flush=True)
        try:
            async with asyncio.timeout(7200):
                async with provision_runtime(config, name='apertus-pilot-gold-' + name.replace('_', '-')[:70]) as runtime:
                    await task.setup(runtime)
                    # Match the agent harness's environment preparation.
                    await runtime.prepare_uv_script(PROGRAM_SOURCE, {})
                    await runtime.write('/tmp/solution.tgz', make_tar(task_dir / 'solution'))
                    result = await runtime.run(['sh', '-c', 'mkdir -p /solution && tar -xzf /tmp/solution.tgz -C /solution && bash /solution/solve.sh'], {})
                    record.update(solution_exit=result.exit_code, solution_stdout=result.stdout[-8000:], solution_stderr=result.stderr[-8000:])
                    if result.exit_code != 0:
                        raise RuntimeError(f'Gold solution exited {result.exit_code}')
                    await task.finalize(SimpleNamespace(record_metrics=metrics.update, state=SimpleNamespace()), runtime)
                    score = await task.solved(runtime, SimpleNamespace(record_metrics=metrics.update, state=SimpleNamespace()))
                    record.update(score=score, metrics=metrics)
                    record['ok'] = score == 1 or score == {'reward': 1}
                    if not record['ok']:
                        logs = await runtime.run(['sh', '-c', 'find /logs/verifier -maxdepth 1 -type f -not -name reward.json -not -name reward.txt -exec tail -c 4000 {} \\;'], {})
                        record['verifier_logs'] = (logs.stdout + logs.stderr)[-16000:]
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
        output.write_text(json.dumps(record, indent=2) + '\n')
        print('GOLD_DONE', suite, name, record['ok'], record.get('score'), flush=True)
        return record


async def main():
    for key, value in dotenv_values(BENCH / 'prime-rl/.env').items():
        if key.startswith('UCLOUD_') and value:
            os.environ[key] = value
    os.environ.setdefault('UCLOUD_SANDBOX_URL', os.environ.get('UCLOUD_SANDBOX_API_URL', ''))
    (OUT / 'panel-gold').mkdir(exist_ok=True)
    rows = json.loads((OUT / 'panel-plan.json').read_text())
    rows = [row for pair in zip(rows[:32], rows[32:]) for row in pair]
    semaphore = asyncio.Semaphore(4)
    results = await asyncio.gather(*(validate(row, semaphore) for row in rows), return_exceptions=True)
    errors = [str(row) if isinstance(row, BaseException) else row for row in results
              if isinstance(row, BaseException) or not row['ok']]
    (OUT / 'panel-gold-errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    if errors:
        raise RuntimeError(f'{len(errors)} gold validations need review; see panel-gold-errors.json')


if __name__ == '__main__':
    asyncio.run(main())
