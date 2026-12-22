"""Dry-run or submit paired Apertus comparison jobs through the native launcher."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--suite', choices=['core','long','bfcl','tau','euroeval','tblite','swe'], default='core')
    parser.add_argument('--target', choices=['both','sft471','official2509'], default='both')
    parser.add_argument('--attempt', default='r1', help='New attempt label for inspected failures')
    args = parser.parse_args()
    root = Path('/scratch/project_465002751/rasmus')
    out = root / 'artifacts/evaluations/apertus-comparison-20260907'
    out.mkdir(exist_ok=True)
    model = next((root/'artifacts/models').glob('*rope16-r1-step-471-eval'))
    reference = Path('/scratch/project_465002751/.cache/huggingface/hub/models--swiss-ai--Apertus-8B-Instruct-2509/snapshots/b946d40447b2b597999b9c86d44bee0b452c919f')
    state_path = out/'submissions.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for label, path in [('sft471', model), ('official2509', reference)]:
        if args.target != 'both' and label != args.target:
            continue
        if args.suite == 'long' and label == 'official2509':
            suite = 'apertus_long_context_reference'
        else:
            suite = {'core':'apertus_comparison_core', 'long':'apertus_long_context',
                     'bfcl':'apertus_bfcl_stratified', 'tau':'apertus_tau_retail',
                     'euroeval':'apertus_comparison_core', 'tblite':'apertus_tblite',
                     'swe':'apertus_swe_dev100'}[args.suite]
        key = f'{label}-{args.suite}' + (f'-{args.attempt}' if args.attempt != 'r1' else '')
        if key in state:
            print(key, 'already submitted', state[key]['job_id'])
            continue
        cmd = ['bash',str(root/'dfm-evals/lumi/submit.sh'), '--model',str(path),
               '--suite',suite,'--limit','', '--tp','8',
               '--ctx','131072' if args.suite == 'long' and label == 'sft471' else '65536',
               '--max-connections','16' if args.suite == 'tau' else '128','--max-tasks','1',
               '--openai-base-url','http://127.0.0.1:8000/v1','--no-judge-server',
               '--run-label',f'apertus-comparison-{key}-20260907',
               '--script',str(root/'prime-rl/scripts/lumi_export_eval_checkpoint.sbatch')]
        if label == 'sft471':
            cmd += ['--target-tool-call-parser','qwen3_coder','--target-reasoning-parser','qwen3',
                    '--target-chat-template-kwargs-json','{"enable_thinking":false}']
        else:
            cmd += ['--target-tool-call-parser','apertus']
        env = dict(os.environ, SFT_EVAL_CHECKPOINT='', SBATCH_TIME='08:00:00',
                   DFM_EVALS_SUITES_FILE=str(root/'dfm-evals/configs/apertus_comparison.yaml'))
        if label == 'official2509':
            env['TARGET_TOOL_PARSER_PLUGIN'] = str(root/'dfm-evals/dfm_evals/apertus_tool_parser.py')
            if args.suite in ('bfcl', 'tblite', 'swe', 'tau'):
                env['TARGET_CHAT_TEMPLATE_PATH'] = str(root/'dfm-evals/configs/apertus_2509_openai_tools.jinja')
        if args.suite in ('tblite', 'swe'):
            env.update(DFM_EVALS_SUITES_FILE=str(root/'dfm-evals/configs/apertus_agentic.yaml'),
                       DFM_EVALS_MODAL_SANDBOX_TIMEOUT='3600',
                       DFM_EVALS_MODAL_SANDBOX_IDLE_TIMEOUT='600',
                       DFM_EVALS_RUNNER_IDLE_TIMEOUT='1800')
        if args.suite == 'euroeval':
            env.update(DFM_EVALS_CLIENT_SCRIPT=str(root/'dfm-evals/lumi/euroeval_api_client.py'),
                       DFM_EVALS_EXPORT_EEE='0', DFM_EVALS_RUNNER_IDLE_TIMEOUT='0')
        if args.suite == 'tau':
            for name in ['TAU_SIMULATOR_MODEL','TAU_SIMULATOR_BASE_URL']:
                if not env.get(name):
                    raise ValueError(f'{name} must be configured and generation-tested before tau submission')
        result = subprocess.run(cmd + ([] if args.submit else ['--dry-run']), env=env,
                                text=True,capture_output=True,check=True)
        (out/f'{key}-{"submission" if args.submit else "dry-run"}.txt').write_text(result.stdout)
        if args.submit:
            job = int(re.search(r'Submitted batch job (\d+)',result.stdout)[1])
            state[key] = {'job_id':job, 'model':str(path), 'command':cmd}
            state_path.write_text(json.dumps(state,indent=2)+'\n')
            print(key,job)
        else:
            print(key,'dry-run ready')


if __name__ == '__main__':
    main()
