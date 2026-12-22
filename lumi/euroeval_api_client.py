"""Pinned EuroEval client for the native dfm-evals managed vLLM server."""
import json
import os
from pathlib import Path
import sys

ROOT = Path('/scratch/project_465002751/rasmus')
sys.path.insert(0, str(ROOT/'.cache/euroeval-export-site'))

from euroeval import Benchmarker
from euroeval.enums import GenerativeType
from euroeval.constants import REASONING_MAX_TOKENS


def main():
    output = Path(os.environ['DFM_EVALS_LOG_ROOT'])/os.environ['DFM_EVALS_RUN_LABEL']/'euroeval'
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    datasets = ['angry-tweets','dala','dansk','multi-wiki-qa-da',
                'nordjylland-news','danske-talemaader','danish-citizen-tests','ifeval-da']
    iterations = int(os.environ.get('DFM_EUROEVAL_ITERATIONS', '1'))
    if iterations < 1:
        raise ValueError('DFM_EUROEVAL_ITERATIONS must be positive')
    kind = os.environ.get('DFM_EUROEVAL_GENERATIVE_TYPE', 'instruction_tuned')
    if kind not in ('instruction_tuned', 'reasoning'):
        raise ValueError('Unsupported EuroEval generative type')
    generative_type = GenerativeType.REASONING if kind == 'reasoning' else GenerativeType.INSTRUCTION_TUNED
    protocol = {
        'euroeval_revision': 'ac79c9627c99fae3d380a79dc7cad4e3ed649ef3',
        'datasets': datasets, 'evaluate_test_split': True, 'num_iterations': iterations,
        'model': os.environ['MODEL'],
        'generative_type': kind,
        'max_completion_tokens': REASONING_MAX_TOKENS if kind == 'reasoning' else 'native_dataset_defaults',
        'server_thinking_control': os.environ.get('TARGET_CHAT_TEMPLATE_KWARGS_JSON'),
        'exposure': 'Benchmark-adjacent: official training sets included in SFT; retained overlaps must be reported',
    }
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    benchmarker = Benchmarker(
        dataset=datasets, language='da', evaluate_test_split=True,
        num_iterations=iterations, few_shot=True, raise_errors=True,
        api_base=os.environ['VLLM_BASE_URL'], api_key=os.environ['VLLM_API_KEY'],
        generative_type=generative_type, max_context_length=65536,
        cache_dir=str(ROOT/'.cache/euroeval-benchmark'),
    )
    results = benchmarker.benchmark(os.environ['MODEL'])
    print(f'EuroEval finished: {len(results)} results', flush=True)


if __name__ == '__main__':
    main()
