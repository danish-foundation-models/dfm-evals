"""Build AITER on node-local scratch, share only completed binaries, and run the suite."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile


def binaries(root):
    for path in [*root.glob('*.so'),*root.glob('build/pa_*/lib.so')]:
        if path.is_symlink() or not path.is_file() or (path.parent/'lock').exists():
            continue
        if path.parent==root and (root/'build'/('lock_'+path.stem)).exists():
            continue
        yield path


def copy_binaries(source,target):
    for path in binaries(source):
        dest=target/path.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(path,dest)


def publish_completed(source, shared):
    """Publish completed kernels under the existing cache lock; retain build trees locally."""
    with (shared/'warmup.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ready=shared/'WARMED.json'
        if not ready.exists(): return
        payload=json.loads(ready.read_text())
        for path in binaries(source):
            dest=shared/path.relative_to(source)
            if dest.exists(): continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            fd,staging=tempfile.mkstemp(prefix=dest.name+'.partial-',dir=dest.parent)
            with os.fdopen(fd,'wb') as output, path.open('rb') as source_file:
                shutil.copyfileobj(source_file,output);output.flush();os.fsync(output.fileno())
            Path(staging).rename(dest)
        payload['binaries']={str(p.relative_to(shared)):hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries(shared)}
        fd,staging=tempfile.mkstemp(prefix='WARMED.json.partial-',dir=shared)
        with os.fdopen(fd,'w') as output:
            output.write(json.dumps(payload,indent=2)+'\n');output.flush();os.fsync(output.fileno())
        Path(staging).replace(ready)


def main():
    root=Path('/scratch/project_465002751/rasmus')
    shared=root/'.cache/dfm-evals/nemotron-super-569869-5a4920/compiled-v3-fa2'
    shared.mkdir(parents=True,exist_ok=True)
    # tempfile chooses a fresh unguessable directory; cleanup is fd-anchored and inode checked.
    scratch=Path(tempfile.mkdtemp(prefix=f'nemotron-super-{os.environ["SLURM_JOB_ID"]}-',dir='/tmp'))
    identity=scratch.stat();env=dict(os.environ)
    local=scratch/'aiter';local.mkdir()
    env.update(AITER_ROOT_DIR=str(local),AITER_JIT_DIR=str(local),GPU_ARCHS='gfx90a',
               TMPDIR=str(scratch),XDG_CACHE_HOME=str(root/'.cache'),
               TRITON_CACHE_DIR=env['DFM_EVALS_TRITON_CACHE_DIR'],
               TORCHINDUCTOR_CACHE_DIR=env['DFM_EVALS_TORCHINDUCTOR_CACHE_DIR'],
               AMD_COMGR_CACHE_DIR=str(scratch/'comgr'))
    env['SINGULARITY_BINDPATH']=env.get('SINGULARITY_BINDPATH','')+f',{scratch}:{scratch}'
    if env.get('ROCR_VISIBLE_DEVICES'):
        env.setdefault('HIP_VISIBLE_DEVICES',env.pop('ROCR_VISIBLE_DEVICES'))
    prewarm=root/'dfm-evals/lumi/prewarm_nemotron_super.py'
    fingerprint=hashlib.sha256(prewarm.read_bytes()).hexdigest()
    try:
        with (shared/'warmup.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            copy_binaries(shared,local)
            ready=shared/'WARMED.json'
            if not ready.exists():
                # Reuse only completed binaries from the first validation attempt; no locks or build trees.
                copy_binaries(shared.parent/'compiled-v2',local)
                copy_binaries(shared.parent/'aiter',local)
                cmd=['singularity','exec','--bind',str(scratch)+':'+str(scratch),
                     '/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif',
                     'env','PYTHONPATH='+str(root/'dfm-evals')+':'+env['DFM_EVALS_VLLM_SOURCE'],'/opt/venv/bin/python',str(prewarm)]
                subprocess.run(cmd,env=env,check=True)
                for path in binaries(local):
                    dest=shared/path.relative_to(local);dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists():
                        staging=dest.with_name(dest.name+'.partial-'+os.environ['SLURM_JOB_ID'])
                        with staging.open('xb') as out, path.open('rb') as src:
                            shutil.copyfileobj(src,out);out.flush();os.fsync(out.fileno())
                        staging.rename(dest)
                payload={'prewarm_sha256':fingerprint,'binaries':{str(p.relative_to(shared)):hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries(shared)}}
                temporary=shared/'WARMED.json.partial';temporary.write_text(json.dumps(payload,indent=2)+'\n');temporary.rename(ready)
            else:
                payload=json.loads(ready.read_text())
                if payload['prewarm_sha256']!=fingerprint:raise RuntimeError('Use a new cache key after changing prewarm')
                for name,sha in payload['binaries'].items():
                    if hashlib.sha256((local/name).read_bytes()).hexdigest()!=sha:
                        raise RuntimeError('Compiled kernel cache integrity failure')
        subprocess.run(['bash',str(root/'dfm-evals/lumi/run_suite.sbatch')],env=env,check=True)
    finally:
        publish_completed(local,shared)
        fd=os.open('/tmp',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            current=os.stat(scratch.name,dir_fd=fd,follow_symlinks=False)
            if stat.S_ISDIR(current.st_mode) and (current.st_dev,current.st_ino)==(identity.st_dev,identity.st_ino) and shutil.rmtree.avoids_symlink_attacks:
                shutil.rmtree(scratch.name,dir_fd=fd)
            else:
                print('Retaining scratch with changed identity:',scratch,flush=True)
        finally:os.close(fd)


if __name__=='__main__':main()
