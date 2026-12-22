#!/usr/bin/env bash
# Advance the isolated pilot once preflight and exact image preparation succeed.
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
OUT="$BENCH/artifacts/evaluations/apertus-agentic-ucloud-20260909"
exec 9>"$OUT/pilot-watch.lock"
flock -w 65 9 || exit 1
printf "%s\n" "$BASHPID" > "$OUT/pilot-watch.pid"
cd "$BENCH"
export PATH="$BENCH/bin:$PATH"
variants=(official dense-direct dense-thinking)
preflight_jobs=(21843491 21843197 21843198)
preflight_labels=(official-20260909-eager dense-direct-20260909 dense-thinking-20260909)
deadline=$(( $(date +%s) + 86400 ))
while :; do
  ready=1
  if [[ -f "$OUT/panel-preparation-errors.json" ]]; then
    jq -e 'length == 0' "$OUT/panel-preparation-errors.json" >/dev/null || {
      echo 'STOP: image preparation has errors; retained task IDs need investigation.'; exit 1;
    }
  else
    ready=0
  fi
  if [[ -f "$OUT/panel-gold-review.json" ]]; then
    jq -e ".complete == true and .ready == true" "$OUT/panel-gold-review.json" >/dev/null || {
      echo "STOP: gold validation has errors; inspect panel-gold-review.json"; exit 1;
    }
  else
    ready=0
  fi
  for i in "${!variants[@]}"; do
    file="$OUT/traces/apertus-agentic-preflight-${preflight_labels[$i]}/traces.jsonl"
    state=$(sacct -n -X -j "${preflight_jobs[$i]}" --format=State | awk 'NF {print $1; exit}')
    case "$state" in
      FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*)
        echo "STOP: ${variants[$i]} preflight job ${preflight_jobs[$i]} ended $state"; exit 1;;
    esac
    if [[ "$state" != COMPLETED ]]; then ready=0; continue; fi
    jq -se 'length == 2 and all(.[]; .ok == true) and ([.[].traces[].task.data.name] | sort == ["acl-permissions-inheritance", "astropy__astropy-12907"])' "$file" >/dev/null || {
      echo "STOP: ${variants[$i]} preflight has missing or invalid traces"; exit 1;
    }
  done
  if [[ "$ready" == 1 ]]; then break; fi
  if (( $(date +%s) >= deadline )); then echo 'STOP: readiness deadline reached'; exit 1; fi
  printf '%s Waiting for image preparation and completed valid preflights\n' "$(date -Iseconds)"
  sleep 60
done
jobs=()
for suite in swe-verified-dev100 tblite-v2; do
  for variant in "${variants[@]}"; do
    key="$suite-$variant"
    receipt="$OUT/pilot32-$key-submit.log"
    if [[ ! -s "$receipt" ]]; then
      bash "$OUT/submit_pilot.sh" "$suite" "$variant" --dry-run > "$OUT/pilot32-$key-slurm-dry-run.log"
      # Native submission owns serving and Slurm. No dependencies or CPU jobs.
      bash "$OUT/submit_pilot.sh" "$suite" "$variant" > "$receipt"
    fi
    job=$(awk '/Submitted batch job/ {print $4; exit}' "$receipt")
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "STOP: missing job receipt for $key"; exit 1; }
    jobs+=("$job")
    printf '%s\t%s\n' "$key" "$job"
  done
done
printf '%s\n' "${jobs[@]}" > "$OUT/pilot-job-ids.txt"
job_csv=$(IFS=,; echo "${jobs[*]}")
while [[ -n "$(squeue -h -j "$job_csv" -o '%i')" ]]; do sleep 60; done
sacct -n -X -j "$job_csv" --format=JobID,State,ExitCode > "$OUT/pilot-final-job-states.txt"
bash "$OUT/run_client.sh" "$BENCH/dfm-evals/lumi/summarize_apertus_agentic.py" > "$OUT/summary.log" 2>&1
echo 'Pilot jobs finished; inspect RESULTS.md and pilot-final-job-states.txt.'
