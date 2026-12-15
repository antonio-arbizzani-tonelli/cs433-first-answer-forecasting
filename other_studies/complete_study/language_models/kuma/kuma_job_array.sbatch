#!/bin/bash -l
# One array task = one line of kuma/tasks.txt (run, model, outer split), on one L40S.
# Submitted by submit.sh, which passes the account, QOS, partition and the array range.
#SBATCH --job-name=cs433-lm-secondary
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -eo pipefail  # no -u: the module system reads unset variables
source kuma/kuma_settings.sh
module load gcc python
source "$VENV_DIR/bin/activate"
export HF_HOME HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EXCHANGE_KEY="$(cat "$KEY_FILE")"
export EXCHANGE_KEY
read -r RUN MODEL SPLIT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" kuma/tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID: $RUN $MODEL $SPLIT on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python kuma/run_secondary_task.py language_model_inputs.bin "$OUTPUT_DIR" "$RUN" "$MODEL" "$SPLIT"
