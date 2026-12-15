"""Run the steps of the report study in order, or only the ones named.

    python run_report_study.py          # steps 1 to 7
    python run_report_study.py 1 2      # steps 1 and 2 only
    python run_report_study.py 8        # the test: it runs only when named
    python run_report_study.py report   # the report: its figures, its results tables and report.pdf

Each step is a script of report_study/ and writes its results to results/report_study/<step>/.
Before step 4, the local text vectors are computed once if they are missing
(report_study/compute_text_vectors.py). The language model runs on a GPU before step 5
(data/forecasts/report_study/language_model/).

The test (step 8) is opened once for both studies: each study saves its test forecasts once, and the
scores wait until both have. So the order is: `run_report_study.py 8` (forecasts), then
`other_studies/complete_study/run_complete_study.py 8` (its forecasts, then the scores of both
studies), then `run_report_study.py 8` again (the scores of the report study). The forecasts are made
only by the run that finds them missing; the scores are computed again at every later run, from the same
saved forecasts."""

import os
from pathlib import Path
import subprocess
import sys

from analysis_settings import LOCAL_TEXT_ENCODERS
from forecasting.evaluation import test_forecasts
from forecasting.paths import TEXT_VECTORS

REPORT_STUDY = Path(__file__).resolve().parent / "report_study"
REPORT = Path(__file__).resolve().parent / "report"
# Each step: its script and the arguments of each run, in order.
STEPS = {
    1: [("step_01_build_dataset.py", ())],
    2: [("step_02_explore_data.py", ())],
    3: [("step_03_very_basic_baselines.py", ())],
    4: [("step_04_feature_study.py", ())],
    5: [("step_05_tune_models.py", ())],
    6: [("step_06_compare_on_development.py", ("final_tuning",)), ("step_06_compare_on_development.py", ("compare",))],
    7: [("step_07_diagnostics.py", ())],
    8: [("step_08_score_the_test.py", ())],  # forecast, then score: see run_test
}
STUDY = "report study"
ONLY_WHEN_NAMED = {8}
# The results were made with two threads. With another number, the numerical libraries add in
# another order and the last digits of some forecasts can change.
TWO_THREADS = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}


def run(script, arguments=()):
    print(f"--- {Path(script).stem} {' '.join(arguments)}", flush=True)
    subprocess.run([sys.executable, "-B", str(script), *arguments], check=True, env=TWO_THREADS)


def run_test(script, study):
    """Step 8 of a study: its test forecasts if they are not saved yet, then its scores once both studies
    have saved theirs."""
    if not test_forecasts.saved(study):
        run(script, ("forecast",))
    waiting = [name for name in test_forecasts.HASHES if not test_forecasts.saved(name)]
    if waiting:
        print(f"The test forecasts of the {study} are saved; the scores wait for those of the "
              f"{' and the '.join(waiting)}.")
    else:
        run(script, ("score",))


def build_report():
    """The report's figures and results tables from results/, then report/report.pdf (needs latexmk)."""
    run(REPORT / "make_report_figures.py")
    run(REPORT / "make_report_tables.py")
    print("--- latexmk report.tex", flush=True)
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "report.tex"], cwd=REPORT, check=True)


def main(chosen):
    unknown = [step for step in chosen if step != "report" and not (step.isdigit() and int(step) in STEPS)]
    if unknown:
        sys.exit(f"Unknown step {', '.join(unknown)}: name steps 1 to 8 or report.")
    steps = [int(step) for step in chosen if step != "report"]
    if not chosen:
        steps = [step for step in STEPS if step not in ONLY_WHEN_NAMED]
    for step in steps:
        if step == 4 and not all((TEXT_VECTORS / f"{name}.npz").exists() for name in LOCAL_TEXT_ENCODERS):
            run(REPORT_STUDY / "compute_text_vectors.py")
        if step == 8:
            run_test(REPORT_STUDY / STEPS[8][0][0], STUDY)
            continue
        for script, arguments in STEPS[step]:
            run(REPORT_STUDY / script, arguments)
    if "report" in chosen:
        build_report()


if __name__ == "__main__":
    main(sys.argv[1:])
