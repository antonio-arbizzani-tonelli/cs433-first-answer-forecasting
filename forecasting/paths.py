"""Where the data, the prepared tables and the results live."""

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]

# The data folder stays out of Git (docs/DATA.md, section 8).
DATA = REPOSITORY / "data"
RAW_DELIVERY = DATA / "raw" / "schole_delivery"      # Scholé's delivery, as received
PREPARED = DATA / "prepared"                        # learner-level tables written by step 1

FIRST_ATTEMPTS = PREPARED / "first_attempts.csv.gz"
EXERCISE_TEXTS = PREPARED / "exercise_texts.jsonl.gz"
NEW_WORDING = PREPARED / "new_wording.csv.gz"
LESSON_PLAYS = PREPARED / "lesson_plays.csv.gz"
TEST_OUTCOMES = PREPARED / "test_outcomes.csv.gz"
FORECASTS = DATA / "forecasts"                      # learner-level forecasts of every step
REPORT_STUDY_FORECASTS = FORECASTS / "report_study"
COMPLETE_STUDY_FORECASTS = FORECASTS / "other_studies" / "complete_study"
TRAINED_MODELS = DATA / "trained_models"            # the main models fitted on every development learner (step 8)
TEXT_VECTORS = DATA / "text_vectors"                # one vector per displayed text and encoder
DOWNLOADED_MODELS = DATA / "downloaded_models"      # text encoders, at a fixed revision
GPU_EXCHANGE = DATA / "gpu_exchange"                # encrypted files to and from the GPU cluster, and their keys
# Compressed tables are written without the time of writing in their header, so that the same
# content gives the same bytes on every run and a run can be checked by comparing file hashes.
REPEATABLE_GZIP = {"method": "gzip", "mtime": 0}

# Aggregate results, one folder per study and step. These are in Git.
RESULTS = REPOSITORY / "results"
REPORT_STUDY_RESULTS = RESULTS / "report_study"
COMPLETE_STUDY_RESULTS = RESULTS / "other_studies" / "complete_study"
