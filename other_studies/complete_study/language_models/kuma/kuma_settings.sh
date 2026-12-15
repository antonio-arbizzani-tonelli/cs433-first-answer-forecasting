# Settings of the Kuma runs, read by every script of this folder. Fill in the two marked lines
# before the first run; the rest can stay as it is.
ACCOUNT="FILL_IN"                      # the Slurm account (sacctmgr show associations user=$USER format=account%30)
QOS="normal"                           # the default QOS of Kuma (jobs up to 3 days)
PARTITION="l40s"                       # Kuma has no default partition
MAX_PARALLEL_GPUS=4                    # GPUs this array may use at once; lower it while other jobs of the user need GPUs
WORK_DIR="$HOME/cs433_kuma"            # where the bundle was unzipped
OUTPUT_DIR="$WORK_DIR/output"          # forecasts and logs of the secondary runs
MAIN_RUNS_DIR="$WORK_DIR/main_runs"     # the main runs: one MODEL_forecasts.bin per model
TEST_RUNS_DIR="$WORK_DIR/test_runs"     # the test runs of step 8: one MODEL_forecasts.bin per model
VENV_DIR="$HOME/cs433_kuma_venv"       # the Python environment of setup_environment.sh
HF_HOME="$WORK_DIR/huggingface"        # model weights, downloaded once on the login node
KEY_FILE="$HOME/.cs433_exchange_key"   # one line, the key; written by the user, chmod 600, never in the bundle
TEST_KEY_FILE="$HOME/.cs433_test_key"  # the key of the test package, kept the same way
