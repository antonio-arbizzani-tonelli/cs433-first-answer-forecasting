#!/bin/bash
# From WORK_DIR, on the login node.
#   bash kuma/submit.sh main       the main runs: one job per language model (train_language_model.py, 25 splits)
#   bash kuma/submit.sh test       the test runs of step 8: one job per language model, with the test package
#   bash kuma/submit.sh all        the job array of every line of kuma/tasks.txt (finished tasks end at once)
#   bash kuma/submit.sh FIRST-LAST only these lines (0-based), e.g. 0-14
set -euo pipefail
source kuma/kuma_settings.sh
if [ "$ACCOUNT" = "FILL_IN" ]; then echo "Fill in ACCOUNT in kuma/kuma_settings.sh"; exit 1; fi
mkdir -p slurm_logs "$OUTPUT_DIR" "$MAIN_RUNS_DIR" "$TEST_RUNS_DIR"
COMMON=(--account="$ACCOUNT" --qos="$QOS" --partition="$PARTITION")
TASKS=$(grep -c . kuma/tasks.txt)
case "${1:-}" in
  main)
    for MODEL in smollm2_360m qwen2_5_0_5b llama_3_2_1b; do
      sbatch "${COMMON[@]}" --export=ALL,MODEL="$MODEL" kuma/kuma_main_run.sbatch
    done ;;
  test)
    for MODEL in smollm2_360m qwen2_5_0_5b llama_3_2_1b; do
      sbatch "${COMMON[@]}" --export=ALL,MODEL="$MODEL",TEST_RUN=1 kuma/kuma_main_run.sbatch
    done ;;
  all)
    sbatch "${COMMON[@]}" --array="0-$((TASKS - 1))%$MAX_PARALLEL_GPUS" kuma/kuma_job_array.sbatch ;;
  [0-9]*-[0-9]*)
    sbatch "${COMMON[@]}" --array="$1%$MAX_PARALLEL_GPUS" kuma/kuma_job_array.sbatch ;;
  *) echo "usage: bash kuma/submit.sh main | test | all | FIRST-LAST"; exit 1 ;;
esac
