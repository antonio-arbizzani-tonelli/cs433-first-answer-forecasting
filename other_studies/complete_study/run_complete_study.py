"""Run the steps of the complete study in order, or only the ones named.

    python other_studies/complete_study/run_complete_study.py        # steps 5 to 7
    python other_studies/complete_study/run_complete_study.py 6      # step 6 only
    python other_studies/complete_study/run_complete_study.py 8      # the test: it runs only when named

The complete study starts from the data and the feature study of the report study: run
run_report_study.py first (steps 1 to 4). Step 5 needs the language models' forecasts, made on a GPU
(language_models/). Step 6 runs in two parts: the final tuning, then the choice. Step 8 makes the test
forecasts once, then scores them once both studies have saved theirs (the order is in
run_report_study.py)."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run_report_study import run, run_test  # noqa: E402

STEPS = [(HERE / "step_05_tune_model_families.py", []),
         (HERE / "step_05_tune_model_families_secondary_analyses.py", []),
         (HERE / "step_05_language_models_secondary_runs.py", []),
         (HERE / "step_06_choose_one_model.py", ["tune"]),
         (HERE / "step_06_choose_one_model.py", ["choose"]),
         (HERE / "step_07_checks_on_development.py", []),
         (HERE / "step_08_score_the_test.py", [])]
ONLY_WHEN_NAMED = {"8"}


def main(chosen):
    unknown = [step for step in chosen if step not in {"5", "6", "7", "8"}]
    if unknown:
        sys.exit(f"Unknown step {', '.join(unknown)}: name steps 5 to 8.")
    for script, arguments in STEPS:
        step = str(int(script.stem.split("_")[1]))
        if step == "8" and step in chosen:
            run_test(script, "complete study")
        elif step in chosen or (not chosen and step not in ONLY_WHEN_NAMED):
            run(script, arguments)


if __name__ == "__main__":
    main(sys.argv[1:])
