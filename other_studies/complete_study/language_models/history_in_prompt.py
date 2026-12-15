"""How much of a learner's history the language models' prompt shows, by context size.

The prompts are built by encode_prompts of train_language_model.py, unchanged, with the Qwen2.5-0.5B
tokenizer (the other two models' tokenizers cut at about the same places), for the context sizes of
the main recipe and of the secondary runs (analysis_settings.py). An earlier exercise is shown when
its whole line is in the prompt. Reads no forecast.

Usage: python other_studies/complete_study/language_models/history_in_prompt.py
Writes results/other_studies/complete_study/step_05_tune_model_families/language_models/history_in_prompt.json and
history_in_prompt.md."""

import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import transformers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[2] / "report_study" / "large_language_model"))
from analysis_settings import LANGUAGE_MODEL_RECIPE, LANGUAGE_MODEL_SECONDARY_RUNS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from train_language_model import encode_prompts  # noqa: E402

TOKENIZER = paths.DOWNLOADED_MODELS / "Qwen--Qwen2.5-0.5B"
OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families" / "language_models"
GROUP_BINS = [0, 2, 9, 49, np.inf]  # the groups of step 5 with at least one earlier answer
GROUP_LABELS = ["1-2", "3-9", "10-49", "50+"]
SHOWN_LINE = re.compile(r" -> (?:correct|wrong)\n")


def prompt_rows():
    """The development rows as the language models' package holds them."""
    rows = dataset.development_rows()
    texts = dataset.exercise_texts()
    return [{"activity_id": row.activity_id, "learner_id": row.learner_id, "format": row.exercise_format.replace("_", " "),
             "text": texts[row.activity_id]["whole_text"], "earlier_answers": int(row.earlier_answers),
             "correct": int(row.correct)} for row in rows.itertuples()]


def shown_earlier_exercises(rows, tokenizer, context_tokens):
    """For each row, the number of earlier exercises its prompt shows."""
    prompts = encode_prompts(rows, tokenizer, context_tokens)
    return np.array([len(SHOWN_LINE.findall(tokenizer.decode(prompt).split("Current exercise:\n")[0]))
                     for prompt in prompts])


def coverage(earlier, shown):
    with_history = earlier > 0
    groups = pd.cut(pd.Series(earlier[with_history]), GROUP_BINS, labels=GROUP_LABELS)
    frame = pd.DataFrame({"group": groups, "earlier": earlier[with_history], "shown": shown[with_history]})
    frame["cut"] = frame["shown"] < frame["earlier"]
    return {"rows_with_history": int(with_history.sum()),
            "share_with_history_cut": float(frame["cut"].mean()),
            "share_of_earlier_answers_shown": float(frame["shown"].sum() / frame["earlier"].sum()),
            "by_earlier_answers": {str(label): {"rows": len(part), "share_cut": float(part["cut"].mean()),
                                                "median_shown": float(part["shown"].median())}
                                   for label, part in frame.groupby("group", observed=True)}}


def table(summary):
    lines = ["**Earlier exercises shown in the language models' prompt, by context size** (rows with at least "
             "one earlier answer; Qwen2.5-0.5B tokenizer)", "",
             "| Context (tokens) | History cut | Earlier answers shown | "
             + " | ".join(f"Cut, {label} earlier (median shown)" for label in GROUP_LABELS) + " |",
             "| ---: | ---: | ---: | " + " | ".join("---:" for _ in GROUP_LABELS) + " |"]
    for context, item in summary["by_context"].items():
        groups = item["by_earlier_answers"]
        lines.append(f"| {context} | {item['share_with_history_cut']:.0%} | {item['share_of_earlier_answers_shown']:.0%} | "
                     + " | ".join(f"{groups[label]['share_cut']:.0%} ({groups[label]['median_shown']:.0f})"
                                  for label in GROUP_LABELS) + " |")
    return "\n".join(lines) + "\n"


def main():
    rows = prompt_rows()
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    earlier = np.array([row["earlier_answers"] for row in rows])
    contexts = sorted({LANGUAGE_MODEL_RECIPE["context_tokens"],
                       *(plan["context_tokens"] for plan in LANGUAGE_MODEL_SECONDARY_RUNS.values())})
    summary = {"by_context": {str(context): coverage(earlier, shown_earlier_exercises(rows, tokenizer, context))
                              for context in contexts}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "history_in_prompt.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (OUTPUT / "history_in_prompt.md").write_text(table(summary), encoding="utf-8")
    print(table(summary))


if __name__ == "__main__":
    main()
