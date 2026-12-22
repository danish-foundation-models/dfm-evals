# LUMI runtime

The active LUMI workflow uses the immutable unified post-training SIF. It uses
this checkout as live source. It keeps runtime state outside the repository. It
does not use an overlay or Singularity `--rocm`.

## Paths

```text
repo                 /scratch/project_465002751/rasmus/dfm-evals
evaluation artifacts /scratch/project_465002751/rasmus/artifacts/evaluations
runtime metadata     /scratch/project_465002751/rasmus/.runtime/dfm-evals-metadata
runtime caches       /scratch/project_465002751/rasmus/.cache/dfm-evals
Hugging Face cache   /scratch/project_465002751/.cache/huggingface
runtime SIF          /scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif
```

## Build contract

The unified SIF contains the GPU stack and the complete eval runtime.
`lumi/check_sif_runtime.sh` verifies its pinned core requirements. The immutable
inputs used to build it are:

- `lumi/eval-runtime-requirements.txt`: the complete core dependency gap plus
  seven compatibility overrides required by the base image.
- `lumi/eval-runtime-extras.txt`: pinned IFEval, Harbor, and sandbox task
  integrations.

Build through the shared PRoot image builder. The operational image is named
`lumi-posttrain-u24r72-t213-vllm028.sif`. Install the core file
with `pip install --no-deps`; its entries are fully pinned. Resolve the optional
extras while constraining Torch, vLLM, Triton, Transformers, Datasets, NumPy,
and ROCm packages to the versions already in the base. Never install the
`uv.lock` CUDA/Torch wheels into this ROCm image. Run the full runtime check
before publication and after publication:

```bash
SIF=/path/to/candidate.sif ./lumi/check_sif_runtime.sh
```

The image build runs `pip check`. The runtime checker verifies pinned packages
and imports. Do not use `pip check` as the only acceptance test. It cannot find
every API-level incompatibility.

The active launcher deliberately defaults to the unified derived runtime SIF. It
fails if that image does not exist; there is no overlay fallback.

## Live source and metadata

dfm-evals declares an `inspect_ai` entry point and the `evals` console script.
Source on `PYTHONPATH` is not enough to expose those entry points from a clean
checkout. Prepare a small commit-keyed distribution target after publishing the
eval SIF:

```bash
./lumi/prepare_source_metadata.sh
```

The submit helper creates it automatically when necessary. Runtime
`PYTHONPATH` places the checkout before the metadata target, so edits in this
repo remain authoritative.

## Run a suite

Dry-run first:

```bash
./lumi/submit.sh \
  --model google/gemma-3-4b-it \
  --suite fundamentals \
  --limit 10 \
  --dry-run
```

Remove `--dry-run` only after you inspect the command and output paths. Useful
overrides include `--tp`, `--pp`, `--dp`, `--ctx`, `--gpu-mem`,
`--max-connections`, `--max-tasks`, and `--run-label`. The wrapper writes runs,
server logs, Slurm logs, and EEE exports under `artifacts/evaluations`.

View Inspect logs using the shared runtime image. The relocated host venv's
`bin/inspect` can retain a stale shebang; use the image rather than executing
that entrypoint:

```bash
BENCH=/scratch/project_465002751/rasmus
HF_HOME=/scratch/project_465002751/.cache/huggingface \
XDG_CACHE_HOME=$BENCH/.cache TMPDIR=$BENCH/tmp \
singularity exec --bind "$BENCH:$BENCH" \
  /scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif \
  /opt/venv/bin/inspect view --host 127.0.0.1 --port 7575 \
  --log-dir "$BENCH/artifacts/evaluations/logs"
```

Check that the port is free first. Forward it through SSH to the host running
the viewer. For a run-specific index, preserve the original log filenames in
run subdirectories and use hard links on the same filesystem: the pinned
Inspect listing excludes symlink files. Verify both `/api/logs` and opening a
result; an HTTP 200 for the UI alone does not prove that logs are visible.
The result endpoint's `header-only` parameter is an integer size threshold in
MB (`0` requests a header), not a boolean. Live event streaming from compute
nodes additionally requires Inspect's shared-log configuration.

## Tournament and EuroEval status

The tournament, EuroEval, rescore, historical smoke, and old image-builder
scripts remain as migration references. They still encode the former external
overlay runtime and are not part of the active immutable-SIF path. Do not use
them until they have been converted to the same direct-SIF and live-metadata
contract as `submit.sh` plus `run_suite.sbatch`.

The following are specifically legacy:

- `build_overlay_minimal.sh`, `build_overlay_rocm72_main.sh`, and
  `install_overlay_dfm_evals.sh`
- `tournament_submit.sh` and `run_tournament.sbatch`
- `euroeval_submit.sh` and `run_euroeval.sbatch`
- `view.sh`
- standalone `*-smoke.sbatch` and COMET maintenance launchers

## Apertus v5 checkpoint evaluations

Paired broader runs use `configs/apertus_comparison.yaml` and
`lumi/submit_apertus_comparison.py` (dry-run by default, `--submit` to enqueue).
The core suite has no sample limit and is a controlled local Inspect comparison,
not a reproduction of the published Swiss-AI harness protocol. The pinned
Inspect BFCL implementation rejects V3 multi-turn categories; the stratified
suite explicitly reports V1/V2 categories.

For EuroEval, set `DFM_EVALS_CLIENT_SCRIPT` to `lumi/euroeval_api_client.py`,
`DFM_EVALS_EXPORT_EEE=0`, and `DFM_EVALS_RUNNER_IDLE_TIMEOUT=0` when submitting
through the same native server launcher. This client uses the isolated
`.cache/euroeval-export-site` installation at the recorded EuroEval revision,
the Danish test splits, and ten iterations. Its own results and exposure labels
are under the evaluation log directory's `euroeval/` subdirectory.
The client must use `VLLM_BASE_URL` and `VLLM_API_KEY`: the OpenAI variables
may contain separate hosted simulator credentials and produce a local HTTP 401.
Use `--attempt r2` to retry inspected failures without overwriting prior logs
or submission records.

Official 2509 BFCL runs use `configs/apertus_2509_openai_tools.jinja` through
`TARGET_CHAT_TEMPLATE_PATH`. This copies the pinned native template and unwraps
OpenAI `function` tool objects before rendering; the native unwrapped schema
and adapted wrapped schema must render identical prompts. The category adapter
also supplies empty descriptions when a benchmark tool omits that optional field.
The server must apply `--chat-template` for full checkpoints as well as LoRA;
do not gate this flag on `USE_LORA_ADAPTER`. Check the actual server arguments
and one completed tool-use task before treating a template override as deployed.

`--suite tblite` runs all 100 TBLite 2.0 tasks through Inspect Harbor and Modal.
Its task files and registry revision are frozen under
`artifacts/evaluations/apertus-comparison-20260907`; downloads use an explicit
scratch directory because Harbor's default task cache is under the home directory.
Validate Harbor in the evaluation image/source environment: PRIME-RL's generated
metadata contains a different top-level `harbor` package and can shadow it.
Modal credentials and a real sandbox command must work before submission.
The partial exact task-ID audit is not evidence that all inherited data is clean.
`--suite swe` uses 100 of the 500 SWE Verified 1.0 tasks, selected by the lowest
SHA256 of `4242:<task-name>`, with the same Inspect Harbor agent, 100-message
budget, and Modal execution for both checkpoints. Source records retain exact
Git revisions. These are development runs, not a full SWE Verified result.

Keep original Inspect scores when investigating answer-format failures. The
MMLU strict solver/scorer requires `ANSWER: <letter>`; bare-letter outputs can
be marked incorrect even when the letter matches. Report a separate parsing
diagnostic, never silently replace the strict score or call it a published rerun.

The `apertus_harbor` task uses the `apertus_modal` adapter because the pinned
Inspect Modal converter drops Harbor's `tail -f /dev/null` command. Explicitly
keeping that process alive prevents image CMD from exiting before agent exec.
The adapter applies the configured sandbox lifetime and idle timeout, and paces
creation at four requests/second across bench processes (Modal's observed limit
is five). This pacing does not limit model inference concurrency. Compaction
uses an explicit 56,000-token threshold with 64K serving and 4,096-token output;
do not rely on the unknown-model fallback of 128K.

Native Apertus template compatibility also serializes non-string enum/union
defaults with JSON. Validate all selected BFCL schemas, including numeric
defaults, before submitting; successful simple-category requests are insufficient.

The checkpoint watcher defaults to 128 client connections, matching the native
eval launcher; override with `--max-connections`. vLLM schedules the actual GPU
batch within its token and KV-cache budgets. Client concurrency is not the
number of 128K sequences that must simultaneously fit in memory. Running
Inspect processes retain their launch-time concurrency setting.

The checkpoint wrapper binds the physical project directory at both its Lustre
path and `/scratch/project_465002751`. Binding only the resolved directory does
not make a `/scratch/...` model argument visible inside the eval container.
The wrapper uses standard-g for whole-node checkpoint evaluations.

For checkpoint comparisons use `apertus_sft_expanded` with `--limit 256`:
256 examples per short task and 32 per RULER variant/context, seed 4242.
Keep the quick suite for startup checks. Report RULER single-key and multi-key
scores separately and label IFEval metrics explicitly.

The single-node checkpoint wrapper clears training rendezvous variables and
selects RCCL's Socket transport on loopback with external network plugins
disabled. This isolates local inference from the training allocation's runtime;
RCCL initialization failures occur before model loading and are not evaluation
scores. Retrying a completed HF export requires unsetting `SFT_EVAL_CHECKPOINT`
and supplying the existing model directory, so the wrapper skips conversion.

The training order remains shuffled packs, seed 42; no length curriculum is
active. The `apertus_sft_quick` dfm-evals suite uses fixed seed 4242, 32 examples
per IFEval-da, English IFEval, GSM8K and BFCL task, plus eight examples for each
single/multi-key RULER variant at 8K/32K/64K/96K/128K. Generation is deterministic,
with 2,048 output tokens for the short tasks and 512 reserved/generated tokens
for RULER. These small development slices are regression indicators, not official
benchmark results or evidence of uncontaminated generalization.

The v5 custom Qwen XML format uses `qwen3_coder` tool parsing and `qwen3` reasoning
parsing, with `enable_thinking=false`. Do not substitute the native Apertus parser.
Inspect parsed tool calls and server errors in the first baseline before trusting
BFCL scores. This is a non-thinking evaluation mode; compare reasoning modes in
finalist runs. Upstream task defaults/category coverage are retained in Inspect
logs; a stratified BFCL milestone remains separate.

From the bench root, dry-run the watcher with:

```bash
UV_CACHE_DIR=$PWD/.cache/uv bin/uv run --offline --no-project --python 3.12   python post/scripts/watch_sft_quick_evals.py artifacts/training/<run>
```

Add `--submit` to enqueue currently ready evaluations; add `--watch` to watch
for up to 72 hours (override with `--timeout-hours`). Steps
100/200/300/400/final run on separate Slurm allocations. The watcher uses the
DCP `.metadata` commit marker, then the native PRIME-RL HF converter and native
dfm-evals suite launcher in one allocation. Checkpoints at multiples of 100 must
have `ckpt.keep_interval=100` so pending exports cannot lose their input.
Submissions and watcher logs are under `artifacts/evaluations/checkpoint-watch`.
The watcher is locked and resumes from submissions.json. Submitted failures are
not automatically retried; inspect their job logs before changing submission
state. HF export itself is not yet exercised until a real checkpoint exists.

This implements the quick tier from the separate evaluation plan. Official
Apertus-Instruct comparison, reviewed Danish assistance cases, stratified BFCL,
tau retail, overlap-audited TBLite/SWE, and Terminal-Bench milestones remain
separate work. Retain benchmark-exposure labels, particularly for EuroEval. No
production training is submitted by this watcher.

Broad chat/agent evals start at the first SFT checkpoint, not the unsupervised
initialization. Use the official Instruct checkpoint with its native template
for the assistant reference. The RoPE candidate builder requires the exact
training tokenizer so its embedded template matches the rendered mixture.

The official 2509 Instruct quick reference uses its own HF chat template, the
`apertus` tool-parser plugin, no Qwen reasoning parser, and at most 65,536 context
tokens. `apertus_instruct_reference_quick` excludes the 96/128K probes used for
our extension candidate. These are local development reruns, not reproductions
of the published full benchmark protocols. vLLM 0.24 uses parser-engine adapters;
the legacy Qwen reasoning-content patch is skipped when its old module is absent.

Checkpoint export/eval jobs bind both the `/scratch/project_465002751` alias
and its physical Lustre path. Watchers resolve paths on the host, and saved
configs may also contain physical paths; both must remain visible inside the
container. Retry failed submissions separately while a watcher is active; do
not edit its in-memory submission state. Inspect individual task statuses,
not just the Slurm exit code, before reporting successful evaluations.

### Thinking-mode diagnostics

A checkpoint trained with both reasoning and direct-answer targets must be
checked in both modes before choosing a serving default. Preserve the original
benchmark results and use a separate run label when overriding
`--target-chat-template-kwargs-json '{"enable_thinking":true}'`. Compare the same
sample IDs, tools, ground truth, generation budget, and native scorer. Score tool
arguments, not merely whether a call was produced; also measure false calls on
irrelevance tasks and reasoning that exhausts the generation budget.

`lumi/apertus_diagnostic_client.py` is a frozen paired 20260907 investigation
client for the managed-server hook `DFM_EVALS_CLIENT_SCRIPT`. It compares chat
thinking on/off, raw completions, bare assistant prefill, and an added BOS. Its
raw completions are parser diagnostics, not replacements for native tool scores.
The client uses frozen artifact paths and refuses to overwrite its output.

### Apertus v6 checkpoint protocol

`configs/apertus_checkpoint_v6.yaml` replaces the old small thinking-off quick
suite for v6 training. The bench watcher in
`../post/scripts/watch_sft_checkpoint_evals.py` launches **both** thinking modes
for core, BFCL, native EuroEval and long-context suites. Pairs share seeded
samples and a default 8192-token output budget. Thinking-mode core uses
`apertus_checkpoint_core_thinking`, which explicitly passes
`-T max_non_cot_tokens=8192` to MMLU. Its `cot=False` solver otherwise silently
overrides `--max-tokens` with 16; the direct-answer MMLU budget stays at 16.
This preserves MMLU prompting/scoring while the server controls thinking.
Check solver parameters and observed truncation, not just the global budget.

The watcher freezes the corrected protocol as `suites-v2.yaml` and
`protocol-v2.json`. Existing submissions and their original `suites.yaml` and
`protocol.json` remain intact; only unsubmitted jobs use v2. Corrected
thinking-core run labels end in `-budget8192`. Restart an active watcher after
upgrading it, and dry-run remaining jobs first. Earlier thinking MMLU results
used 16 tokens and must not be treated as the corrected-budget series.

RULER generation reserves output space
without consuming the entire shortest prompt budget; the largest prompt is
capped to fit prompt plus output within the 128K server context.

The EuroEval client accepts `DFM_EUROEVAL_ITERATIONS` (default 1) and
`DFM_EUROEVAL_GENERATIVE_TYPE` (`instruction_tuned` default or `reasoning`).
The paired v6 protocol selects `reasoning` for both server modes, giving both
native EuroEval's 8192 completion budget and identical scoring protocol. Only
server `enable_thinking` changes. The client records these choices in its
protocol JSON. Report benchmark exposure, task failures and truncated samples;
a Slurm submission or successful server startup alone is not an eval result.

### Isolated Apertus reasoning diagnostics

`apertus_loop_diagnostic_client.py` can run as `DFM_EVALS_CLIENT_SCRIPT` under
`submit.sh` with an existing exported checkpoint. It compares raw greedy and
sampled continuations, retained-target reasoning prefixes, boundary logprobs,
and a forced final transition. Use a fresh artifact directory containing the
frozen samples.json; response files are created exclusively. These are
mechanism diagnostics, not replacements for the scheduled benchmark protocol.

For direct `run_suite.sbatch` launches, pass canonical Lustre paths for local
model and custom client files (`readlink -f`). The launcher binds resolved
artifact/model paths; a `/scratch` alias used in a model tag or client constant
may be absent inside its container. The checkpoint-export wrapper's additional
alias bindings must not be assumed for this direct path. Keep custom-client
artifact paths canonical too. A successful host path lookup is insufficient.

### Independent hybrid and sink checkpoint evaluations

Paired checkpoint jobs run independently as checkpoints become available; no
singleton, previous-eval dependency, or begin-time delay is required. Existing
blocked jobs can be released with `scontrol update JobId=<id> Dependency=`
after verifying the dependency is only eval serialization. Preserve genuine
input-production dependencies for other workflows.

For an isolated sink-aware vLLM build, `DFM_EVALS_VLLM_SOURCE` prepends the
validated source directory to container PYTHONPATH. Set
`DFM_EVALS_PREFIX_SINK_TOKENS=4` to verify the selected vLLM source, cache-spec
extension and exported checkpoint field before serving. The sink watcher
sets these fields and TRITON_ATTN automatically. TP8 uses the patched unified
attention kernel; ordinary evals retain their existing runtime selection.

### Isolated Apertus agentic client

`apertus_agentic_client.py` is an experimental client for the pinned
`rlrs/verifiers` `codex/runtime-providers` branch plus the external
`rlrs/verifiers-ucloud` plugin. It runs through the native `submit.sh` /
`run_suite.sbatch` custom-client hook, with client dependencies in a private venv;
the managed vLLM server retains the shared SIF. Protocol and launch commands are
recorded in `../artifacts/evaluations/apertus-agentic-ucloud-20260909/README.md`
(relative to the dfm-evals repository root).

The private venv must explicitly put both source checkouts first on PYTHONPATH;
system-site-packages can otherwise import the SIF's older verifiers. The SDK owns
sandbox retries. Credentials are loaded at runtime from prime-rl/.env, mapping the
legacy UCLOUD_SANDBOX_API_URL name to UCLOUD_SANDBOX_URL. Exact Harbor images must
be built before evaluation, with explicit task working directories, and checked
with the provided gold solution before treating model outcomes as valid scores.
For this isolated client, bind `/scratch/project_465002751` at the same container
path (the experiment's submit script sets SINGULARITY_BIND). The standard launcher
binds canonical artifact/model paths, which does not guarantee that `/scratch`
model arguments or the private sibling checkouts are visible in the container.
The same isolated client accepts DFM_AGENTIC_CONFIG for a pinned TOML protocol and
checks the expected trace count and native `ok` flags on completion.
`prepare_apertus_agentic.py` materializes the preselected 32+32 pilot and records
source hashes and immutable UCloud image digests. It retains failed task IDs.
`watch_apertus_agentic.sh` advances this pinned pilot after its setup checks pass,
submits the six native GPU jobs independently, and writes final summaries. It
stops on infrastructure errors and uses a process lock and submission receipts.
`summarize_apertus_agentic.py` reports errors separately and compares pilot models
on their common valid task IDs, with tool-use and turn-limit diagnostics.
`validate_apertus_agentic.py` checks all selected gold solutions in fresh UCloud
sandboxes, including native harness setup and Harbor finalization. Its probe trace
must expose `state.artifacts` for Harbor's collect hook, even for shared graders.
Gold-check failures block automatic pilot submission until investigated.
UCloud managed image IDs are limited to 64 characters. The preparation helper
reserves room for its prefix and content-hash suffix before truncating task names.
Some converted TBLite tasks contain literal placeholder oracle scripts.
`finalize_apertus_agentic_setup.py` records those as lacking oracle coverage and
reruns real oracle failures after infrastructure fixes. The pilot watcher requires
its explicit ready review, while retaining all preselected task IDs.

The first agentic pilot uses an explicitly frozen **validated subset**, recorded
in `validated-panel.json`: 30 SWE and 19 terminal tasks with passing supplied
reference solutions. `submit_validated.sh` in the experiment directory launches
this subset independently; the original full-panel watcher remains stopped.
Keep the original selection, failed gold records, and exclusion reasons; freeze
exclusions before pilot model outcomes, use identical task IDs for all models,
and label results as a subset rather than a full benchmark score. Missing or
failing reference solutions are not evidence of a model failure. In particular,
old pytest parameter IDs can differ from modern emitted IDs even when all tests
pass. Preserve the grader and investigate such mismatches separately.

### Recovery-prefix diagnostic

`apertus_recovery_prefix_client.py` tests one next action after a recorded error
using frozen curated training-source prefixes. It uses the v6 build's pinned
normalizer/renderer and saves raw completions, with no generated commands executed.
It is a training-prefix diagnostic, not a held-out score or a live harness replay.
The native and eval-format transcripts retain the observations, but the latter
changes interface instructions and maps supported history to bash/edit; terminal
PTY timing and persistence are not simulated. Unsupported histories are excluded.

Prepare with `artifacts/evaluations/apertus-recovery-prefix-20260909/prepare.sh`
from the bench root. Use the shared SIF's `/opt/venv/bin/python` via uv for this
Transformers/tokenizer diagnostic; the separate UCloud client venv does not contain
Transformers. Submit via the experiment's `submit.sh`, dry-running first. Keep all
prefixes and reference next actions frozen before generation; never put the
reference continuation in the inference request. Results retain raw model output
for semantic review, since a different action alone does not prove recovery.


For v7 checkpoint TBLite diagnostics, the post watcher accepts
`--agentic-config <panel.toml>` and uses a separate state directory with
sink-aware export/inference and protected checkpoint views. The panel contains
19 previously gold-validated tasks; it is not the full100-task benchmark.
`DFM_AGENTIC_LOOP_AUDIT=1` writes `loop-audit.json` beside completed traces:
normalized duplicate calls, longest contiguous call cycle (period1–6), cycles
with identical linked observations, response caps and stop conditions. Counts
include emitted calls that may not execute at the turn cap. These diagnostics
do not alter sampling, prompts, termination rules or task grading. Distinguish
missing observation linkage from absence of repeated observations, and inspect
traces before asserting that the agent looped after completing the task.

The pinned UCloud integration requires SDK 0.4.17 and uses a separate 7200-second
forwarding timeout. Its bash execution path supervises the relay worker alongside
the sandbox operation: failures are recorded as rollout infrastructure errors,
while sibling rollouts continue. External cancellation is preserved. This path
is validated for the bash harness, not live-process harnesses. Check the isolated
agent venv separately from other bench SDK installations. Retry under a fresh
run label to preserve failed attempts and reuse already exported model weights.

For sink checkpoint retries, retain `prime-rl/scripts/lumi_export_eval_checkpoint.sbatch`
as the submission script even when reusing an HF export. Unset
`SFT_EVAL_CHECKPOINT` to skip conversion. The wrapper also supplies project
namespace binds and single-node RCCL settings required by the serving runtime.

Loop audits accept null rewards on failed rollouts and preserve them as unscored;
missing rewards must not prevent a report from being generated.

Evaluation defaults now allocate a unique temporary cache directory per job and
remove it after stopping clients and servers. Explicit DFM_EVALS_CACHE_DIR
locations are never removed automatically. Content-addressed Triton entries are
shared by runtime image identity; per-job Inductor and XDG state is cleaned up.
HF and RULER data caches remain shared. Results and logs are retained. Hard kills
can bypass the EXIT trap; completed-job cache leftovers require separate cleanup.

Automatic scratch cleanup is restricted to fresh private directories created by
post/scripts/job_scratch.py under the fixed physical bench tmp/managed-jobs or
.cache/managed-jobs roots. The caller retains path, random ownership token,
device and inode; cleanup validates these plus UID and an ownership marker.
Symlinks, redirected roots, mounted subtrees, mismatched identities and platforms
without descriptor-based symlink-safe rmtree are refused. Failure retains data.
Custom scratch/cache paths and shared caches are never automatic deletion targets.
No node-wide /tmp or /dev/shm wildcard cleanup is permitted. These checks apply
to newly launched jobs; editing a template does not change an active shell trap.

## Native agentic failure diagnosis

A nonzero panel exit means missing/invalid rollouts; it does not by itself
identify an infrastructure outage. Inspect each `traces[].errors` entry in
`traces.jsonl`, not only the episode's `errors`. `lumi/audit_agent_loops.py`
reports error types and vLLM context exhaustion separately. With a 65536
serving limit and 8192 reserved output tokens, a prompt above 57344 tokens is
rejected before generation. Repeated tool calls/output can exhaust that budget.
Preserve failed attempts in reports; do not silently call them UCloud errors,
count them as valid graded failures, or change context limits mid-comparison.
A future context-budget stop must explicitly finalize grading and be versioned
as a harness change.

### RULER after Apertus distillation and SFT

`configs/apertus_distillation_ruler.yaml` retains a fixed 32-example-per-variant
panel at 8K/32K/64K with seed 731947. Run it after SFT with the supported trained
chat template. Do not select pre-SFT Apertus students by instruction-style RULER
scores; use held-out teacher KL and text-loss retention for distillation.
Keep local serving explicit and use the validated sink-aware source for sink4.

Evaluation containers bind their private cache directory to `/dfm-tmp` and
explicitly set TMPDIR and VLLM_RPC_BASE_PATH there for servers and clients.
Never inherit training job scratch paths for vLLM IPC: Unix sockets have a
107-byte path limit. Host ownership-checked cleanup still uses the canonical
cache path. After a server-start failure with a complete HF export, clear
SFT_EVAL_CHECKPOINT and retry under a new run label without re-exporting.

## Nemotron Super optimized checkpoint serving

Use `lumi/run_nemotron_super.sbatch` through `lumi/submit.sh` for the pinned
Super profile. The profile layers the preserved vLLM/AITER binaries and frozen
copyfree/AITER and MoE correctness overrides over the unified SIF. It uses BF16,
TP8/EP8, compiled execution, ROCM_AITER_FA with CK paged prefill/decode and an FA2
varlen bridge, native
RMSNorm, and eight resident
sequences. Use `nemotron_v3` reasoning and `qwen3_coder` tool parsing, with an
explicit `enable_thinking` mode. ReplaySSM is disabled. New 65,536-context
checkpoint jobs use four-token MTP speculation; 131,072-context RULER/agent jobs
retain the original non-speculative profile and its larger KV cache. Set
`NEMOTRON_EVAL_MTP=0` before submission to use the original profile at 64K.
Already queued jobs retain their spooled wrapper settings.

MTP uses the frozen `optimized-eval-mtp4` profile beside `optimized-eval`, with
its source hashes and validation record. Two changes are required on this pinned
stack: causal multi-token verification uses CK paged attention over the shuffled
copyfree cache, and all-gather uses direct PyNccl for warmup and graph capture.
Mixing the prior ROCm ProcessGroup eager shortcut with captured gathers caused
`hipErrorCapturedEvent`; a capture-only switch was insufficient. Keep AITER
custom all-reduce, TP8/EP8, compilation/graphs, and the existing MoE fixes.

Validation is recorded under
`artifacts/evaluations/nemotron-super-mtp-validation-20260915/validation-report.json`.
It includes exact TP8 collective replay checks, FP32 attention references through
128K, native parser probes, and matched step-50 checkpoint throughput. The warm
short-prompt/512-output-token workload improved 36–40%, with 94.8% draft acceptance;
this is not a cold-start or all-suite speed guarantee. Four of six greedy probes
were token-identical; both first-divergence alternatives were reproduced with
MTP disabled using the same prefixes in a different batch. Preserve that numerical
caveat when comparing results. Auxiliary MTP weights remain frozen during SFT,
while inference shares the target's updated embedding and output head. Monitor
logged acceptance as later checkpoints change.
A subsequent draft-length sweep (`artifacts/evaluations/nemotron-super-mtp-sweep-20260915/report.md`) selected four drafts for concurrent 64K evals: warm throughput at eight requests was 619–638 output tok/s versus 566–570 for two and 465 for one. Single-request decoding favored two drafts (137–141 versus 128–129 tok/s). Four drafts averaged 3.90 output tokens per verification and retained 543K KV tokens. The larger query-length attention/graph checks and native clients passed; the new reasoning divergence also appeared in baseline-only batch controls. These remain step-50 short-prompt measurements, not all-suite or cold-start guarantees. The earlier one-token profile remains preserved.
The former benchmark profile worktree was not retained; the five override
modules were recovered from the retained replayssm-ieee-dot source tree and
are recorded by SHA256 in the launch artifact. Serving must pass the managed
long-prompt/thinking/tool smoke before the training handoff is admitted.

The wrapper binds the project at both its physical and `/scratch` spelling.
This is necessary for the frozen layer and shared AITER/Triton caches; without
it, the generic suite binds leave the `/scratch` cache path read-only inside
the container. No layer rebuild, wheel installation, or deletion of shared caches runs
inside the eval jobs. All checkpoint suites share the trainer-published
`eval-exports/step_N` directory and require its atomic `_READY` marker.

Cold-start correction: `nemotron_super_cache.py` hydrates a fresh node-local
AITER directory from a compact shared binary cache. The first writer prewarms
TP8/BF16 paged-attention variants and the three FMHA modes before starting the
server, then publishes only completed `.so` files. Header/build trees and lock
files are never shared. This prevents first requests from timing out during
cold compilation and avoids copying CK headers onto Lustre for each variant.
The helper removes only its freshly generated `/tmp` directory, checking its
inode and using descriptor-safe removal. Failed historical shared build trees
are retained. Serving uses the benchmark's prefetch weight-loading strategy.

The Super smoke retains every raw chat response before validation and captures
unparsed completion output for failures. It checks final answers, separated
thinking, automatic XML tool calling, and a long-prompt passcode. A successful
HTTP response alone is insufficient. Its result must say `status: passed`.
Requeueing a Slurm job retains the originally spooled batch script: submit a
fresh job if the wrapper/entrypoint changes; sourced Python and environment
files are read again on a requeue.

The Super profile logs its Python bootstrap in each worker and verifies all
override module origins before startup. Keep whole-model AOT reload disabled
while validating runtime changes; ordinary Inductor/Triton caching remains
enabled in a profile-specific cache directory. The AITER CK varlen prefill
returned zero tensors in a gfx90a reference check, so this profile uses the
validated FA2 varlen bridge. The separate CK paged-prefill kernel passes
reference checks through 131,040 keys and is enabled behind the original
dtype/layout/causality guards. Paged decode is checked
separately against PyTorch. End-to-end serving validation is still mandatory.

The sparse gfx90a EP assignment omits nonlocal expert rows. Those rows in the
GEMM workspace are unwritten and may alias GEMM1 output; an unmasked `moe_sum`
reads stale values and corrupts inference. The profile patches both modular
and functional Triton MoE paths to reduce only local assignments using
`dfm_evals.nemotron_moe.sum_local_experts`. Keep the sparse assignment and
copyfree cache optimizations enabled. GPU regression coverage deliberately
poisons skipped rows with NaNs (`tests/test_nemotron_moe.py`). When overriding
`fused_moe.py`, retain its relative `configs/` directory from the pinned layer;
otherwise tuning silently falls back to defaults. Check the server's loaded
MoE config path, numerical smoke, and fresh-prefix 128K throughput together.

For custom smoke/benchmark clients that write JSON instead of Inspect `.eval`
logs, set `DFM_EVALS_EXPORT_EEE=0` in their diagnostic wrapper. Otherwise all
serving checks can pass but the job fails afterward during an empty Inspect-to-EEE
export. Keep EEE export enabled for actual Inspect suites.

## Mimir Danish comparison tasks

`configs/nemotron_mimir.yaml` selects full PIQA-DA, SDU-Daisy, MultiWikiQA-DA
and WMT24++ EN-DA sets at temperature 0, seed 4242, with thinking disabled.
Use the native Super wrapper, context 65536 and eight connections. The explicit
output budgets are 8, 100, 32 and 512 tokens respectively. `piqa` supports
`max_gen_toks` and `require_unambiguous_choice=true`; the latter reproduces the
Mimir reference's rejection of outputs containing both A and B. Its default
parser is preserved for existing runs. WMT reports mean sentence chrF3++
(char order 6, word order 2, beta 3), on a 0–1 scale; multiply by 100 when
comparing to the report. Daisy and WikiQA use exact match.

The report's released HRM submodule confirms the PIQA JSON file, WikiQA
mini-test construction and WMT scoring. The pinned submodule lacks Daisy;
its repository and metric match the paper, but exact historical prompts are
not fully verified. This is a protocol-aligned comparison, not a claim of
bitwise reproduction. Record benchmark exposure separately from scores.

For the current Super run, steps 50 and 250 have full comparison backfills.
Future non-thinking core evaluations include these tasks under the existing
512-example deterministic cap; these are development subsets, not full-report
scores. The thinking core task list remains separate because short reference
budgets would truncate reasoning. The protocol extension and backups are in
`artifacts/evaluations/nemotron-super-mimir-comparison-20260915`.

The comparison also includes full `dala` (2,048 test rows, macro-F1/MCC) and
`angry-tweets` (1,047 DDSC test rows, accuracy/macro-F1). Both pin HF revisions,
use zero shots and appear in native Inspect View. DaLA uses the verified
reference limit of 8 output tokens; Angry Tweets uses 32. The
Angry Tweets task uses the paper's DDSC source, not EuroEval's current mini
source; its historical prompt parity is unverified. Do not label these as
standard EuroEval results. Future non-thinking core applies the same 512-row
cap as its other tasks. Pending Super jobs read the external suite on startup;
check their state with host `squeue` (not available inside the SIF) before
extending it, then update protocol/runtime hashes and record the change.

Short non-thinking Super evaluations (PIQA, Daisy, MultiWikiQA, WMT, DaLA,
Angry Tweets) now use 32 client connections with the MTP4 server's sequence
limit raised to 32. Native suite dispatch applies this per task, after the
launcher's default concurrency argument. Other tasks in the mixed core keep
eight connections; thinking, long-context and custom-client suites keep their
original profile. The source snapshot `optimized-eval-mtp4-c32` preserves the
MTP4 kernels and isolates graph/compiler caches. This concurrency increase was
activated at the user's request without a new benchmark; it is not a measured
speedup claim. `NEMOTRON_EVAL_SHORT_CONCURRENCY=8` selects the original profile.
Already-running servers/clients retain their launch settings.

DaLA sample scores now record prediction correctness as 1/0, while `answer`
and score metadata retain the grammaticality labels `correct`/`incorrect`.
Earlier logs stored the predicted class in `score.value`, which misleadingly
showed a correct rejection as an "incorrect" score. Macro-F1 and MCC always
use the separate prediction/target metadata and are unaffected. Historical
logs retain their original representation; do not infer accuracy from their
string score values.

`lumi/import_agentic_inspect.py` adds native Inspect views of the current
single-agent verifiers TBLite JSONL episodes. It is a read-only importer, not
an evaluator: prompts, reasoning, tool calls/results, original solved grades
and harness errors are preserved. The solved mean excludes invalid
rollouts and reports validity separately. The importer follows the final message
path and retains original trace IDs/source paths for audit; it never executes tools.
Only newline-terminated, finished episodes are imported. Active tool-by-tool
streaming is unavailable because this harness persists an episode at completion.

For Super, the background importer refreshes every 30 seconds and writes derived
`*-inspect-import/*.eval` files under the existing evaluation log root. Inspect
View's own index refresh adds these automatically. Search `tblite19-traces`.
Original JSONL files are never modified. The importer uses an exclusive lock,
atomic log replacement, and a temporary suffix that the viewer does not index.
Runtime state and launch command are recorded under the run's
`evaluations/tblite-inspect-import` directory. This currently supports one rollout
per task and one agent per episode; unsupported shapes fail explicitly.
The imported log identity is based on the run directory name, not its absolute
path: `/scratch` and physical Lustre paths can resolve differently inside the
container. This prevents duplicate entries after an importer restart.

Errored imported episodes must serialize `scores: {}` rather than omit `scores`:
the pinned Inspect viewer calls `Object.keys(sample.scores)` and crashes on a
missing field. Keep these episodes ungraded with their original errors; do not
insert a zero reward. Verify serialized `.eval` samples and viewer sample API
responses, including an errored episode. Restart the importer after changing
its code to regenerate derived logs; the hard-link index refreshes atomically.

### Native RL calibration traces

`lumi/import_agentic_inspect.py` converts completed single-agent episodes without
rescoring. Its `convert` function accepts `task_name` and `display_name` for SWE
calibration runs. Repeated task IDs use separate Inspect epochs; root parent
links can be absent or null. Preserve invalid episodes with empty score maps.
Import only newline-terminated JSONL records and publish derived logs atomically.
The viewer contains completed rollout snapshots, not live command streaming.
