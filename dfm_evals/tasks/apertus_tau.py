"""Tau2 retail with fixed external simulator and grader roles."""
import os

from inspect_ai import task
from inspect_ai.model import GenerateConfig, get_model
from inspect_evals.tau2.tau2 import tau2_retail


@task
def apertus_tau_retail(message_limit: int = 50):
    simulator = get_model(
        os.environ['TAU_SIMULATOR_MODEL'],
        base_url=os.environ['TAU_SIMULATOR_BASE_URL'],
        api_key=os.environ['OPENAI_API_KEY'],
        config=GenerateConfig(temperature=0, max_tokens=2048, max_connections=16,
                              max_retries=2, timeout=180),
    )
    result = tau2_retail(shuffle=False, message_limit=message_limit)
    result.model_roles = {'user': simulator, 'grader': simulator}
    result.metadata = {**(result.metadata or {}),
                       'simulator_model': os.environ['TAU_SIMULATOR_MODEL'],
                       'simulator_revision_note': 'Provider model ID; immutable backend revision unavailable',
                       'protocol': 'Inspect tau2 retail base split; 50-task development subset'}
    return result
