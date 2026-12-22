"""Review gold coverage and revalidate failures after restoring sandbox loopback names."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import time

from dotenv import dotenv_values

BENCH = Path('/scratch/project_465002751/rasmus')
OUT = BENCH / 'artifacts/evaluations/apertus-agentic-ucloud-20260909'
spec = importlib.util.spec_from_file_location('gold_checks', BENCH / 'dfm-evals/lumi/validate_apertus_agentic.py')
gold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gold)
original_graded = gold.HarborTask._graded


async def graded(self, runtime, trace):
    original_run = runtime.run
    async def run(argv, env):
        result = await original_run(argv, env)
        if argv == ['bash', '/tests/test.sh']:
            (OUT / 'panel-gold' / (self.data.name + '-verifier-after-hosts.txt')).write_text(
                f'EXIT {result.exit_code}\nSTDOUT\n{result.stdout}\nSTDERR\n{result.stderr}')
        return result
    runtime.run = run
    try:
        return await original_graded(self, runtime, trace)
    finally:
        runtime.run = original_run


gold.HarborTask._graded = graded


def placeholder(row):
    text = (Path(row['source']) / 'solution/solve.sh').read_text()
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    return lines in [["echo \"no solution written\""], ["echo 'no solution written'"]]


async def main():
    for key, value in dotenv_values(BENCH / 'prime-rl/.env').items():
        if key.startswith('UCLOUD_') and value:
            os.environ[key] = value
    os.environ.setdefault('UCLOUD_SANDBOX_URL', os.environ.get('UCLOUD_SANDBOX_API_URL', ''))
    deadline = time.monotonic() + 10800
    while not (OUT / 'panel-gold-errors.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Initial gold checks did not finish')
        await asyncio.sleep(30)
    rows = json.loads((OUT / 'panel-plan.json').read_text())
    rerun = []
    no_oracle = []
    for row in rows:
        path = OUT / 'panel-gold' / (row['name'] + '.json')
        record = json.loads(path.read_text()) if path.exists() else {}
        if placeholder(row) and not record.get('error') and record.get('score') == 0:
            no_oracle.append(row['name'])
        elif not record.get('ok'):
            if path.exists():
                destination = path.with_suffix('.before-hosts-fix.json')
                if destination.exists():
                    raise RuntimeError(f'Already retried {row["name"]}; inspect previous results')
                path.rename(destination)
            rerun.append(row)
    print('Revalidating', [row['name'] for row in rerun], flush=True)
    print('No supplied oracle', no_oracle, flush=True)
    semaphore = asyncio.Semaphore(4)
    await asyncio.gather(*(gold.validate(row, semaphore) for row in rerun))
    validated, unresolved = [], []
    for row in rows:
        record = json.loads((OUT / 'panel-gold' / (row['name'] + '.json')).read_text())
        if record.get('ok'):
            validated.append(row['name'])
        elif row['name'] not in no_oracle:
            unresolved.append(row['name'])
    result = {'complete': True, 'ready': not unresolved, 'validated_tasks': validated,
              'no_oracle_tasks': no_oracle, 'unresolved_tasks': unresolved,
              'note': 'Placeholder oracle tasks are retained, with oracle coverage explicitly unavailable.'}
    (OUT / 'panel-gold-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if unresolved:
        raise RuntimeError('Gold failures remain; pilot submission stays blocked')


if __name__ == '__main__':
    asyncio.run(main())
