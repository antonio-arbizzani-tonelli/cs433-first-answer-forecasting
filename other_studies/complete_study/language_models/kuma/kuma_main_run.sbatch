#!/bin/bash -l
# The main run of one language model (25 splits and the two controls, protocol section 7) on one L40S:
# train_language_model.py. Submitted by submit.sh main, once per model (MODEL).
# With TEST_RUN=1 (submit.sh test): the test run of step 8, with the test package and its key.
# A job stopped by its time limit is submitted again: finished splits are kept and skipped.
#SBATCH --job-name=cs433-lm-main
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -eo pipefail  # no -u: the module system reads unset variables
source kuma/kuma_settings.sh
module load gcc python
source "$VENV_DIR/bin/activate"
export HF_HOME HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [ -n "${TEST_RUN:-}" ]; then
  PACKAGE=language_model_test_inputs.bin RUNS_DIR="$TEST_RUNS_DIR" KEY_FILE="$TEST_KEY_FILE"
else
  PACKAGE=language_model_inputs.bin RUNS_DIR="$MAIN_RUNS_DIR"
fi
EXCHANGE_KEY="$(cat "$KEY_FILE")"
export EXCHANGE_KEY
echo "run of $PACKAGE: $MODEL on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python train_language_model.py "$MODEL" "$PACKAGE" "$RUNS_DIR"
