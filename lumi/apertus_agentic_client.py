"""Run pinned verifiers v1 + external UCloud beside the managed vLLM server.

Client-only dependencies live in a private venv; serving keeps the shared SIF.
"""
import os
from pathlib import Path
import sys

BENCH = Path('/scratch/project_465002751/rasmus')
RUN = BENCH / 'artifacts/evaluations/apertus-agentic-ucloud-20260909'
SOURCE = BENCH / 'tmp/apertus-agentic-ucloud-20260909'
VENV = BENCH / '.cache/venvs/apertus-agentic-ucloud-20260909'


def main():
    if Path(sys.prefix).resolve() != VENV.resolve():
        os.environ['PYTHONPATH'] = ':'.join(map(str, [SOURCE / 'verifiers', SOURCE / 'verifiers-ucloud/src']))
        os.environ['UV_CACHE_DIR'] = str(BENCH / '.cache/uv')
        os.environ['HOME'] = str(BENCH / '.cache/apertus-agentic-client-home')
        os.environ['TMPDIR'] = str(BENCH / 'tmp')
        os.execv(str(BENCH / 'bin/uv'), ['uv', 'run', '--offline', '--no-project', '--python', str(VENV / 'bin/python'), __file__, *sys.argv[1:]])
    import json
    import tomllib
    from dotenv import dotenv_values
    from verifiers.v1.cli.eval.main import main as evaluate
    from verifiers.v1.runtimes import runtime_class
    assert runtime_class('ucloud').__module__ == 'verifiers_ucloud.runtime'
    for key, value in dotenv_values(BENCH / 'prime-rl/.env').items():
        if key.startswith('UCLOUD_') and value:
            os.environ[key] = value
    os.environ.setdefault('UCLOUD_SANDBOX_URL', os.environ.get('UCLOUD_SANDBOX_API_URL', ''))
    config_path = Path(os.environ.get("DFM_AGENTIC_CONFIG", str(RUN / "smoke.toml")))
    config = tomllib.loads(config_path.read_text())
    args = ['@', str(config_path), '--no-serve', '--no-rich',
            '--model', os.environ.get('MODEL', 'apertus-dry-run'),
            '--client.base-url', os.environ.get('VLLM_BASE_URL', 'http://127.0.0.1:8000/v1'),
            '--run.name', os.environ.get('DFM_EVALS_RUN_LABEL', 'config-validation')]
    if '--dry-run' in sys.argv:
        args.append('--dry-run')
    print('Native verifiers/UCloud client; config=' + str(config_path), flush=True)
    evaluate(args)
    if "--dry-run" not in sys.argv:
        label = os.environ.get("DFM_EVALS_RUN_LABEL", "config-validation")
        trace_file = Path(config["output_dir"]) / label / "traces.jsonl"
        traces = [json.loads(line) for line in trace_file.read_text().splitlines() if line.strip()]
        if os.environ.get("DFM_AGENTIC_LOOP_AUDIT") == "1":
            import subprocess
            subprocess.run([sys.executable, str(BENCH / "dfm-evals/lumi/audit_agent_loops.py"),
                            str(trace_file), "--output", str(trace_file.parent / "loop-audit.json")], check=True)
        failures = [t for t in traces if not t.get("ok", False)]
        expected = config["num_tasks"] * config.get("num_rollouts", 1)
        if len(traces) != expected or failures:
            raise RuntimeError(f"Incomplete agentic result: {len(traces)} traces, {len(failures)} invalid rollouts; inspect nested trace errors in {trace_file}")
        print("Agentic evaluation completed with valid graded traces", flush=True)


if __name__ == '__main__':
    main()
