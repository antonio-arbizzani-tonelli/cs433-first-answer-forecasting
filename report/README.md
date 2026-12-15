# The report

The report, in LaTeX (IEEE two-column format). Nothing is fitted or scored here: every number comes from the result files of the [report study](../report_study/README.md), in [`results/report_study/`](../results/report_study/), and, for the appendix on the complete study, [`results/other_studies/complete_study/`](../results/other_studies/complete_study/).

## Build it

From the root of the repository, after the steps whose results it shows:

```powershell
python run_report_study.py report
```

This runs, in order:
1. [`make_report_figures.py`](make_report_figures.py), which draws the seven figures into `figures/`;
2. [`make_report_tables.py`](make_report_tables.py), which writes the two results tables into `tables/`;
3. `latexmk`, which compiles `report/report.pdf` (needs a LaTeX distribution, such as MiKTeX or TeX Live).

- Scripts generate the seven figures and the two main results tables (`main_results.tex`, `all_results.tex`), so those numbers are not copied by hand; the remaining tables and numbers in the text are written in `report.tex` and checked against `RESULTS.md`. A number whose step has not run yet prints as a red dash; a passage still to be written is marked in red.
- `figures/`, `tables/` and the compiled `report.pdf` are kept in Git, so the report compiles without running the scripts; the LaTeX build files are not.
- **Why separate figures.** Each step's own figures in `results/` are made to be read full width, with every comparison. The report has one column per figure and speaks of the three main models only, so the script draws compact versions from the same result files, with a model's gain over the format rate (higher is better) in place of the difference. The full figures stay in `results/` and on the results pages.

## Where each figure and table comes from

| In the report | Made by | From |
| --- | --- | --- |
| Fig. 1, full credit by format (`figures/full_credit_by_format.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 2, [`data_description.json`](../results/report_study/step_02_explore_data/data_description.json): share of full credit of each format and of all development answers (dashed line) |
| Fig. 2, answers by history length (`figures/answers_by_history_length.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 2, [`data_description.json`](../results/report_study/step_02_explore_data/data_description.json): development answers by the learner's number of earlier answers |
| Fig. 3, what each block of inputs adds (`figures/what_each_input_adds.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 4, [`feature_study.json`](../results/report_study/step_04_feature_study/feature_study.json): gain (sign turned) of each block added to the ones before it, on newly worded exercises |
| Fig. 4, the gain of the three models (`figures/main_results.png`) | [`make_report_figures.py`](make_report_figures.py) | Development: step 5, [`models.json`](../results/report_study/step_05_tune_models/models.json); test: step 8, [`test_scores.json`](../results/report_study/step_08_score_the_test/test_scores.json). Gain (sign turned) of each model over the format rate on newly worded exercises |
| Fig. 5, the gain by the learner's history (`figures/gain_by_history.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 5, [`models.json`](../results/report_study/step_05_tune_models/models.json): each model against the format rate, on newly worded exercises, by number of earlier answers |
| Fig. 6, words by format (`figures/length_by_format.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 2, [`data_description.json`](../results/report_study/step_02_explore_data/data_description.json): percentiles of the words in the exercise, by format |
| Fig. 7, calibration and learning curves (`figures/calibration_and_learning_curves.png`) | [`make_report_figures.py`](make_report_figures.py) | Step 7, [`diagnostics.json`](../results/report_study/step_07_diagnostics/diagnostics.json): calibration on newly worded exercises (bins of at least 30 answers) and learning curves |
| Table "Learners and first answers" | written in [`report.tex`](report.tex) | Learners, answers and new-wording shares per fold and in the test: step 1, [`dataset_summary.json`](../results/report_study/step_01_build_dataset/dataset_summary.json). The 5,430 newly worded development answers: step 3, [`baseline_scores.json`](../results/report_study/step_03_very_basic_baselines/baseline_scores.json). Full credit: step 2, [`data_description.json`](../results/report_study/step_02_explore_data/data_description.json) |
| Table II, the three models (development and test) | [`make_report_tables.py`](make_report_tables.py), into [`tables/main_results.tex`](tables/main_results.tex) | Development: step 5, [`models.json`](../results/report_study/step_05_tune_models/models.json); test: step 8, [`test_scores.json`](../results/report_study/step_08_score_the_test/test_scores.json) |
| Appendix table of every model of the report study, with the 12 primary comparisons | [`make_report_tables.py`](make_report_tables.py), into [`tables/all_results.tex`](tables/all_results.tex) | Base rate: step 3, [`baseline_scores.json`](../results/report_study/step_03_very_basic_baselines/baseline_scores.json). Development scores and differences: step 5, [`models.json`](../results/report_study/step_05_tune_models/models.json). Primary comparisons: step 6, [`comparison.json`](../results/report_study/step_06_compare_on_development/comparison.json), and step 8, [`test_scores.json`](../results/report_study/step_08_score_the_test/test_scores.json) |
| Appendix table of the main models and baselines (grids and chosen settings) | written in [`report.tex`](report.tex) | Grids: [`analysis_settings.py`](../analysis_settings.py). Settings chosen in the 5 outer folds: step 5, [`models_tables.md`](../results/report_study/step_05_tune_models/models_tables.md) |
| Appendix tables of the 20 model families (scores; grids and chosen settings) | written in [`report.tex`](report.tex) | The complete study's step 5, [`model_families_tables.md`](../results/other_studies/complete_study/step_05_tune_model_families/model_families_tables.md); grids from [`analysis_settings.py`](../analysis_settings.py) |
| Numbers in the text | written in [`report.tex`](report.tex) | The results pages, [report_study/RESULTS.md](../report_study/RESULTS.md) and [complete_study/RESULTS.md](../other_studies/complete_study/RESULTS.md), which link each step's numbers to its result files |

## Files

| File | Content |
| --- | --- |
| [`report.tex`](report.tex) | The text |
| [`make_report_figures.py`](make_report_figures.py) | Draws `figures/*.png` |
| [`make_report_tables.py`](make_report_tables.py) | Writes `tables/main_results.tex` and `tables/all_results.tex` |
| `figures/`, `tables/` | Written by the two scripts |
