"""Build exact Harbor images and freeze the preselected Apertus pilot panel.

Run with the isolated client environment documented in lumi/README.md.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import tomllib

from dotenv import dotenv_values
from ucloud_sandboxes_sdk import Image, SandboxClient

BENCH = Path('/scratch/project_465002751/rasmus')
OUT = BENCH / 'artifacts/evaluations/apertus-agentic-ucloud-20260909'


def client():
    values = dotenv_values(BENCH / 'prime-rl/.env')
    return SandboxClient(values.get('UCLOUD_SANDBOX_URL') or values['UCLOUD_SANDBOX_API_URL'],
                         api_token=values['UCLOUD_SANDBOX_API_TOKEN'], timeout_seconds=1800)


def prepare(row):
    name, suite = row['name'], row['suite']
    directory = OUT / 'panel-images'
    directory.mkdir(exist_ok=True)
    manifest = directory / (name + '.json')
    source = Path(row['source'])
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob('*')) if p.is_file()}
    context_hashes = {k: v for k, v in hashes.items() if k.startswith('environment/')}
    digest = hashlib.sha256(json.dumps(context_hashes, sort_keys=True).encode()).hexdigest()
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record['source_hashes'] != hashes:
            raise ValueError(f'Source changed for {name}')
        image = record['image']
    else:
        c = client()
        image_id = 'apertus-pilot-' + name.lower().replace('_', '-')[:37] + '-' + digest[:12]
        spec = Image.from_dockerfile(name=image_id, context_path=source / 'environment',
                                    dockerfile='Dockerfile', labels={'purpose': 'apertus-agentic-pilot', 'context_sha256': digest})
        deadline = time.monotonic() + 3600
        print('BUILD', suite, name, flush=True)
        last_status = None
        def status(r):
            nonlocal last_status
            state = r.get('status')
            if state != last_status:
                print('BUILD_STATUS', name, state, flush=True)
                last_status = state
        while True:
            try:
                result = c.build_image(spec, timeout_seconds=max(.01, deadline-time.monotonic()),
                                       poll_interval_seconds=10, on_status=status)
                break
            except Exception as error:
                if (getattr(error, 'status_code', None) != 503 or
                    'no ready builder node is available' not in str(error) or time.monotonic() >= deadline):
                    raise
                time.sleep(min(20, max(0, deadline-time.monotonic())))
        image = result['image']
        if not image.get('available_to_sandboxes') or not image.get('manifest_digest'):
            raise RuntimeError(f'Image unavailable or unpinned: {name}')
        record = {**row, 'source_hashes': hashes, 'context_sha256': digest, 'image': image}
        manifest.write_text(json.dumps(record, indent=2) + '\n')
    tag = image['tag'].rsplit(':', 1)[0] + '@' + image['manifest_digest']
    target = OUT / 'panel-datasets' / suite / name
    if not target.exists():
        shutil.copytree(source, target)
    path = target / 'task.toml'
    config = tomllib.loads(path.read_text())
    workdir = row['docker_workdir'][-1].split(None, 1)[1].strip()
    if not workdir.startswith('/') or '$' in workdir:
        raise ValueError(f'Unresolved workdir: {name}: {workdir}')
    if 'docker_image' not in config.get('environment', {}):
        text = path.read_text()
        entries = '\ndocker_image = ' + json.dumps(tag) + '\n'
        if 'workdir' not in config.get('environment', {}):
            entries += 'workdir = ' + json.dumps(workdir) + '\n'
        if '[environment]' in text:
            text = text.replace('[environment]', '[environment]' + entries, 1)
        else:
            text += '\n[environment]' + entries
        path.write_text(text)
    from verifiers.v1.tasksets.harbor.taskset import HarborConfig, parse_task
    data = parse_task(target, 0, HarborConfig(require_image=True))
    if data.image != tag or data.network_allow != ['*'] or data.verifier is not None:
        raise ValueError(f'Task needs further runtime support: {name}')
    cache = Path.home() / '.cache/harbor' / ('apertus-pilot32-' + suite + '-20260909')
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        cache.symlink_to(target.parent)
    except FileExistsError:
        if cache.resolve() != target.parent.resolve():
            raise
    print('READY', suite, name, flush=True)
    return name


def main():
    rows = json.loads((OUT / 'panel-plan.json').read_text())
    assert len(rows) == 64
    # Alternate the suites so both warm up during preparation.
    rows = [row for pair in zip(rows[:32], rows[32:]) for row in pair]
    client().prepare_builder(count=4, ttl_seconds=7200, prepare_id='apertus-pilot32-20260909')
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(prepare, row): row for row in rows}
        for future in concurrent.futures.as_completed(futures):
            row = futures[future]
            try:
                future.result()
            except Exception as error:
                # Retain failed task IDs; never replace them with easier-to-run tasks.
                record = {'suite': row['suite'], 'name': row['name'], 'error': str(error)}
                errors.append(record)
                print('FAILED', json.dumps(record), flush=True)
    (OUT / 'panel-preparation-errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    if errors:
        raise RuntimeError(f'{len(errors)} tasks need infrastructure fixes; see panel-preparation-errors.json')


if __name__ == '__main__':
    main()
