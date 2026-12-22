"""Harbor comparison with a live Modal sandbox and explicit 64K compaction."""
import asyncio
import fcntl
import os
import time
from pathlib import Path

import modal
from inspect_ai import task
from inspect_ai.agent import react
from inspect_ai.model import CompactionEdit
from inspect_ai.tool import bash, python, update_plan
from inspect_ai.util import sandboxenv
from inspect_harbor.harbor._task import harbor
from inspect_sandboxes.modal._modal import ModalSandboxEnvironment


def _reserve_creation():
    """Pace creation to four per second across bench processes, not inference."""
    path = Path('/scratch/project_465002751/rasmus/.cache/dfm-evals/modal-create.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        previous = float(handle.read() or '0')
        now = time.time()
        reserved = max(now, previous + 0.25)
        handle.seek(0)
        handle.truncate()
        handle.write(str(reserved))
        handle.flush()
    return max(0, reserved - time.time())


@sandboxenv(name='apertus_modal')
class ApertusModalSandbox(ModalSandboxEnvironment):
    @staticmethod
    async def _create_sandbox(sandbox_params):
        await asyncio.sleep(await asyncio.to_thread(_reserve_creation))
        sandbox_params = {
            **sandbox_params,
            'timeout': int(os.environ.get('DFM_EVALS_MODAL_SANDBOX_TIMEOUT', '3600')),
            'idle_timeout': int(os.environ.get('DFM_EVALS_MODAL_SANDBOX_IDLE_TIMEOUT', '600')),
        }
        # Harbor's generated Compose command is tail -f /dev/null. The pinned
        # upstream Modal converter omits it, allowing image CMD to exit early.
        return await modal.Sandbox.create.aio(
            '/bin/sh', '-c', 'exec tail -f /dev/null', **sandbox_params
        )


@task
def apertus_harbor(path: str):
    result = harbor(path=path, sandbox_env_name='apertus_modal')
    result.solver = react(
        tools=[bash(timeout=300), python(timeout=300), update_plan()],
        compaction=CompactionEdit(threshold=56000),
    )
    result.metadata = {
        **(result.metadata or {}), 'context_limit': 65536,
        'compaction_threshold': 56000,
        'sandbox_adapter': 'Explicit Harbor keep-alive; shared 4/sec creation pacing',
    }
    return result
