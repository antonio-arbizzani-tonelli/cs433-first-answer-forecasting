"""Write the results tables of the report from the result files of the report study, so that no number
is copied by hand.

Reads results/report_study/: step 3 (the base rate), step 5 (the scores on the 5 outer folds), step 6
(the primary comparisons on development) and step 8 (the test). A number whose step has not run yet is
printed as a red dash. Writes, in report/tables/, which report.tex includes:
  main_results.tex  the three models and the format rate (Table II of the report);
  all_results.tex   every model of the report study, with the 12 primary comparisons (appendix).

Usage: python report/make_report_tables.py"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import REPORT_MODEL_ORDER  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.evaluation.report_comparisons import PANELS_COMPARED, PRIMARY_PAIRS  # noqa: E402
from forecasting.evaluation.reporting import p_value_text  # noqa: E402
from forecasting.models.report_models import NAMES  # noqa: E402

TABLES = Path(__file__).resolve().parent / "tables"
RESULTS = paths.REPORT_STUDY_RESULTS
SOURCES = {"step_3": RESULTS / "step_03_very_basic_baselines" / "baseline_scores.json",
           "step_5": RESULTS / "step_05_tune_models" / "models.json",
           "step_6": RESULTS / "step_06_compare_on_development" / "comparison.json",
           "step_8": RESULTS / "step_08_score_the_test" / "test_scores.json"}
MISSING = r"\tbc"
ROW_NAMES = {**NAMES, "very_basic_baselines": "Format rate", "logistic": "Logistic regression", "dkt_three_seeds": "DKT"}
MAIN_MODELS = ("logistic", "dkt_three_seeds", "language_model")
# Shorter names in the primary comparisons, so that the table fits the page; the caption says DKT has three seeds.
COMPARISON_NAMES = {"logistic": "Logistic", "dkt_three_seeds": "DKT", "language_model": "Language model",
                    "very_basic_baselines": "format rate"}


def read(step):
    return json.loads(SOURCES[step].read_text(encoding="utf-8")) if SOURCES[step].exists() else {}


def look_up(item, *keys):
    """The nested value, or None when a key is missing."""
    for key in keys:
        if not isinstance(item, dict) or key not in item:
            return None
        item = item[key]
    return item


def number(value, signed=False):
    if value is None:
        return MISSING
    return f"${value:+.3f}$" if signed else f"{value:.3f}"


def with_interval(item):
    if item is None:
        return MISSING
    low, high = item["interval_95"]
    return f"{number(item['difference'], True)} ({number(low, True)}, {number(high, True)})"


def model_row(name, step_3, step_5, step_8):
    """Log loss and AUC on new wording, on development and test; for the models compared with it, the
    difference from the very basic baseline on new wording and the folds where the model is lower."""
    if name == "base_rate":
        scores, difference, folds = look_up(step_3, "outer_scores", "base_rate"), "", ""
    elif name == "very_basic_baselines":
        scores, difference, folds = look_up(step_5, "outer_scores", name), "", ""
    else:
        scores = look_up(step_5, "outer_scores", name)
        versus = look_up(step_5, "against_the_very_basic_baseline", name, "new_wording")
        difference = with_interval(versus)
        folds = MISSING if versus is None else str(versus["folds_lower_than_compared"])
    cells = [ROW_NAMES[name], number(look_up(scores, "new_wording", "log_loss")),
             number(look_up(scores, "all_activities", "log_loss")), number(look_up(scores, "new_wording", "auc")),
             difference, folds,
             number(look_up(step_8, "scores", name, "new_wording", "log_loss")),
             number(look_up(step_8, "scores", name, "all_activities", "log_loss")),
             number(look_up(step_8, "scores", name, "new_wording", "auc"))]
    return " & ".join(cells) + r" \\"


def comparison_cell(summary, pair, panel):
    item = look_up(summary, "primary_comparisons", pair, panel)
    if item is None:
        return MISSING
    return f"{number(item['difference'], True)} ({p_value_text(item['p_value_holm']).replace('< ', '$<$')})"


def main_results(step_5, step_8):
    """Log loss on newly worded exercises, on all exercises and AUC, on development and on the test."""
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Development} & \multicolumn{3}{c}{Test} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & Loss & Loss, all & AUC & Loss & Loss, all & AUC \\", r"\midrule"]
    for name in ("very_basic_baselines", *MAIN_MODELS):
        cells = [ROW_NAMES[name]] + [number(look_up(source, key, name, panel, score))
                 for source, key in ((step_5, "outer_scores"), (step_8, "scores"))
                 for panel, score in (("new_wording", "log_loss"), ("all_activities", "log_loss"), ("new_wording", "auc"))]
        lines.append(" & ".join(cells) + r" \\")
    return lines + [r"\bottomrule", r"\end{tabular}"]


def all_results(step_3, step_5, step_6, step_8):
    """Every model of the report study, then the 12 primary comparisons with their Holm-adjusted p."""
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{5}{c}{Development (5 outer folds)} & \multicolumn{3}{c}{Test} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
             r"Model & Newly worded & All & AUC & Difference & Folds & Newly worded & All & AUC \\",
             r"\midrule"]
    for name in ("base_rate", *REPORT_MODEL_ORDER):
        lines.append(model_row(name, step_3, step_5, step_8))
        if name == "pfa":
            lines.append(r"\midrule")
    lines += [r"\midrule", r"\multicolumn{9}{l}{\emph{Primary comparisons: difference in log loss (Holm-adjusted $p$)}} \\",
              r" & \multicolumn{2}{c}{Newly worded} & \multicolumn{2}{c}{All} & & \multicolumn{2}{c}{Newly worded} & All \\"]
    for first, second in PRIMARY_PAIRS:
        pair = f"{first} minus {second}"
        label = f"{COMPARISON_NAMES[first]} $-$ {COMPARISON_NAMES[second].replace('Language', 'language')}"
        dev_new, dev_all = (comparison_cell(step_6, pair, panel) for panel in PANELS_COMPARED)
        test_new, test_all = (comparison_cell(step_8, pair, panel) for panel in PANELS_COMPARED)
        lines.append(" & ".join([label, rf"\multicolumn{{2}}{{c}}{{{dev_new}}}", rf"\multicolumn{{2}}{{c}}{{{dev_all}}}", "",
                                 rf"\multicolumn{{2}}{{c}}{{{test_new}}}", test_all]) + r" \\")
    return lines + [r"\bottomrule", r"\end{tabular}"]


def main():
    step_3, step_5, step_6, step_8 = (read(step) for step in SOURCES)
    TABLES.mkdir(exist_ok=True)
    for name, lines in (("main_results", main_results(step_5, step_8)),
                        ("all_results", all_results(step_3, step_5, step_6, step_8))):
        (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
