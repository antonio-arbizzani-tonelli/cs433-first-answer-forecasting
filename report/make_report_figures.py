"""The figures of the report, drawn from the result files of the report study.

Nothing is fitted or scored here: every number is read from results/report_study/. In every figure, a
model's gain is the format rate's log loss minus the model's, on newly worded exercises, so that higher
is better; the bars are 95% learner-bootstrap intervals.

Usage: python report/make_report_figures.py
Writes, in report/figures/:
  what_each_input_adds.png  step 4: the gain of each block of inputs, added in order
  main_results.png       steps 5 and 8: the gain of the three models, on development and on the test
  gain_by_history.png    step 5: the gain of the three models by the learner's number of earlier answers
  full_credit_by_format.png  step 2: the share of full credit of each exercise format
  length_by_format.png   step 2: the words in the exercise by format
  answers_by_history_length.png  step 2: the answers by the learner's number of earlier answers
  calibration_and_learning_curves.png  step 7: calibration, and log loss with fewer fitting learners"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting import paths  # noqa: E402

FIGURES = Path(__file__).resolve().parent / "figures"
RESULTS = paths.REPORT_STUDY_RESULTS
STEP_2 = RESULTS / "step_02_explore_data" / "data_description.json"
STEP_4 = RESULTS / "step_04_feature_study" / "feature_study.json"
STEP_5 = RESULTS / "step_05_tune_models" / "models.json"
STEP_7 = RESULTS / "step_07_diagnostics" / "diagnostics.json"
STEP_8 = RESULTS / "step_08_score_the_test" / "test_scores.json"
COLUMN_WIDTH = 3.5  # inches, one column of the report
MODELS = {"logistic": ("Logistic regression", "#2166AC"),
          "dkt_three_seeds": ("DKT", "#E08214"),
          "language_model": ("Language model", "#7B3294")}
BLOCK_NAMES = {"H": "+ learner's history (H)", "S": "+ exercise structure (S)", "T": "+ exercise text (T)",
               "R": "+ other learners (R)", "L": "+ lessons seen (L)"}
HELPS, HURTS, UNCLEAR = "#2E7D32", "#C62828", "#9E9E9E"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False})


def gain(item):
    """A paired difference (model minus reference, lower is better) turned into a gain (higher is better)."""
    low, high = item["interval_95"]
    return -item["difference"], -high, -low


def draw_gain(ax, y, item, color, marker="o", filled=True, label=None):
    value, low, high = gain(item)
    ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt=marker, color=color, capsize=1.5,
                markersize=3.5, linewidth=1, markerfacecolor=color if filled else "white", label=label)


def save(fig, name, rect=(0, 0, 1, 1)):
    fig.tight_layout(pad=0.3, rect=rect)
    fig.savefig(FIGURES / name, dpi=300)
    plt.close(fig)


def draw_what_each_input_adds(study):
    """The gain of each block added to the ones before it (H to the base rate), on new wording."""
    blocks = list(BLOCK_NAMES)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.2))
    for i, name in enumerate(study["ladder"]):
        item = study["ladder"][name]["new_wording"]
        value, low, high = gain(item)
        color = HELPS if low > 0 else HURTS if high < 0 else UNCLEAR
        draw_gain(ax, i, item, color)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(range(len(blocks)), [BLOCK_NAMES[block] for block in blocks])
    ax.set_ylim(len(blocks) - 0.5, -0.5)
    ax.set_xlabel("Gain in log loss (higher: better)")
    save(fig, "what_each_input_adds.png")


def draw_main_results(development, test):
    """Each model's gain over the format rate on new wording: development (filled) and test (open)."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.35))
    for i, (name, (label, color)) in enumerate(MODELS.items()):
        draw_gain(ax, i - 0.15, development["against_the_very_basic_baseline"][name]["new_wording"], color,
                  label="development (571 learners)" if i == 0 else None)
        draw_gain(ax, i + 0.15, test["primary_comparisons"][f"{name} minus very_basic_baselines"]["new_wording"],
                  color, marker="s", filled=False, label="test (143 learners)" if i == 0 else None)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(range(len(MODELS)), [label for label, _ in MODELS.values()])
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.set_xlabel("Gain in log loss over the format rate")
    legend = ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                       handletextpad=0.3)
    for handle in legend.legend_handles:
        handle.set_color("#444444")
    save(fig, "main_results.png")


def draw_gain_by_history(development):
    """Each model's gain over the format rate on new wording, by the learner's number of earlier answers."""
    groups = development["new_wording_by_history"]
    labels = list(groups)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.55))
    width = 0.22
    for i, (name, (label, color)) in enumerate(MODELS.items()):
        for position, group in enumerate(labels):
            item = groups[group]["differences"][name]
            value, low, high = gain(item)
            ax.errorbar(position + (i - 1) * width, value, yerr=[[value - low], [high - value]], fmt="o",
                        color=color, markersize=3, capsize=1.5, linewidth=0.9, label=None if position else label)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(labels)),
                  [f"{group.replace('-', '–')}\n{groups[group]['answers']:,}" for group in labels])
    ax.set_xlabel("Earlier answers of the learner (below: answers scored)")
    ax.set_ylabel("Gain over the\nformat rate")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    save(fig, "gain_by_history.png")


def formats_by_full_credit(development):
    formats = development["categorical_fields"]["exercise_format"]
    names = sorted(formats, key=lambda name: formats[name]["full_credit_share"])
    return formats, names, [name.replace("_", " ") for name in names]


def draw_full_credit_by_format(description):
    """The share of full credit of each exercise format, against that of all answers (dashed)."""
    development = description["development"]
    formats, names, labels = formats_by_full_credit(development)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.05))
    ax.barh(range(len(names)), [formats[name]["full_credit_share"] for name in names], color="#4C72B0", height=0.65)
    ax.axvline(development["full_credit_share"], color="grey", linestyle="--", linewidth=0.8)
    ax.text(development["full_credit_share"], 1.0, "all formats", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color="grey", fontsize=6)
    ax.set_yticks(range(len(names)), labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of first answers with full credit")
    save(fig, "full_credit_by_format.png")


def draw_length_by_format(description):
    """Words in the exercise by format (same order as the full-credit figure): median, middle half and
    10th to 90th percentile."""
    development = description["development"]
    _, names, labels = formats_by_full_credit(development)
    words = development["words_by_format"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.05))
    for y, name in enumerate(names):
        p = words[name]
        ax.plot([p["percentile_10"], p["percentile_90"]], [y, y], color="#4C72B0", linewidth=0.8)
        ax.plot([p["percentile_25"], p["percentile_75"]], [y, y], color="#4C72B0", linewidth=3.5, solid_capstyle="butt")
        ax.plot(p["percentile_50"], y, "o", color="white", markeredgecolor="#4C72B0", markersize=3)
    ax.set_yticks(range(len(names)), labels)
    ax.set_xlabel("Words in the exercise")
    save(fig, "length_by_format.png")


def draw_answers_by_history_length(description):
    """The number of development answers by the learner's number of earlier answers; at most 2 in red."""
    bins = description["development"]["full_credit_by_earlier_answers"]
    counts = [bins[name]["activities"] for name in bins]
    short = sum(counts[:3]) / sum(counts)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.2))
    ax.bar(range(len(counts)), counts, color=["#C62828"] * 3 + ["#4C72B0"] * (len(counts) - 3), width=0.7)
    ax.set_xticks(range(len(counts)), list(bins))
    ax.text(1, max(counts) * 0.75, f"{short:.0%} of answers\nafter at most 2", ha="center", color="#C62828", fontsize=6)
    ax.set_yticks([0, 500, 1000, 1500])
    ax.set_xlabel("Earlier answers of the learner")
    ax.set_ylabel("Answers")
    save(fig, "answers_by_history_length.png")


def draw_calibration_and_learning_curves(diagnostics):
    """Calibration of the three models on new wording (bins of at least 30 answers), and the log loss
    on new wording of logistic regression and DKT fitted on a share of the fitting learners."""
    fig, (calibration, learning) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.75))
    calibration.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    for name, (label, color) in MODELS.items():
        bins = [b for b in diagnostics["calibration"][name]["new_wording"] if b["answers"] >= 30]
        calibration.plot([b["mean_forecast"] for b in bins], [b["share_correct"] for b in bins], "o-",
                         color=color, markersize=2.5, linewidth=0.9, label=label)
    calibration.set_xlim(0.1, 0.9)
    calibration.set_ylim(0.1, 0.9)
    calibration.set_xlabel("Forecast")
    calibration.set_ylabel("Share with full credit")
    calibration.set_title("(a) Calibration", loc="left")

    for name in ["logistic", "dkt_three_seeds"]:
        label, color = MODELS[name]
        curve = diagnostics["learning_curves"][name]
        shares = sorted(curve, key=float)
        learning.plot([100 * float(s) for s in shares], [curve[s]["new_wording"] for s in shares], "o-",
                      color=color, markersize=2.5, linewidth=0.9, label=label)
    learning.set_xticks([25, 50, 75, 100])
    learning.set_xlabel("Fitting learners used (%)")
    learning.set_ylabel("Log loss")
    learning.set_title("(b) More learners", loc="left")
    handles, labels = calibration.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=6, handlelength=1.5)
    save(fig, "calibration_and_learning_curves.png", rect=(0, 0, 1, 0.88))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    FIGURES.mkdir(exist_ok=True)
    development = read(STEP_5)
    draw_what_each_input_adds(read(STEP_4))
    draw_main_results(development, read(STEP_8))
    draw_gain_by_history(development)
    draw_full_credit_by_format(read(STEP_2))
    draw_length_by_format(read(STEP_2))
    draw_answers_by_history_length(read(STEP_2))
    draw_calibration_and_learning_curves(read(STEP_7))


if __name__ == "__main__":
    main()
