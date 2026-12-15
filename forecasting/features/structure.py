"""Block S of protocol section 4: the release fields and simple quantities of the exercise, and
its extended alternative. Nothing here reads an outcome."""

import math

import numpy as np
import pandas as pd

from forecasting.features.text_utils import option_groups, word_overlap, word_set

RELEASE_CATEGORIES = ("exercise_format", "language", "lesson_class", "topic_category")
RELEASE_NUMBERS = ("section_order", "subsection_order_is_special", "is_remedial", "added_after_start",
                   "from_bank", "premade", "lesson_missing", "language_missing", "subsection_position_missing")
NEGATION_WORDS = {"not", "no", "never", "except", "without", "incorrect", "false"}
EXPLANATION_WORDS = {"explain", "justify", "describe", "reason", "why"}
# The cue words are English: in exercises of other languages these two counts are 0.


def simple_quantities(table, texts):
    """The 7 simple quantities of the displayed exercise."""
    rows = []
    for activity in table["activity_id"]:
        fields = texts[activity]
        text, options = fields["whole_text"], sum(len(group) for group in option_groups(fields))
        rows.append({
            "log_characters": np.log1p(len(text)), "log_words": np.log1p(len(text.split())),
            "share_of_digits": sum(c.isdigit() for c in text) / max(1, len(text)),
            "context_present": float(bool(fields["context"])), "options_present": float(options > 0),
            "log_options": np.log1p(options), "log_blanks": np.log1p(len(fields["blank_option_groups"])),
        })
    return pd.DataFrame(rows)


def parts_and_choices(exercise_format, fields):
    """Number of parts to answer, choices per part, and the log number of possible answers."""
    if exercise_format == "multiple_choice":
        options = len(fields["options"])
        return 1, options, math.log(options)
    if exercise_format == "fill_in_the_blank":
        sizes = [len(group) for group in fields["blank_option_groups"]]
        return len(sizes), np.mean(sizes), sum(math.log(size) for size in sizes if size)
    if exercise_format == "categorization":
        items, categories = len(fields["items"]), len(fields["categories"])
        return items, categories, items * math.log(categories) if categories else np.nan
    if exercise_format in ("sequencing", "matching"):
        items = len(fields["items"] or fields["left_items"])
        return items, items, math.lgamma(items + 1)  # log of the number of orders
    return 1, np.nan, np.nan  # open answer


def exercise_kind(exercise_format, fields):
    """What the learner has to do, from what is displayed only (protocol of the report study, section 6):
    choose one answer (one part, with options), answer several parts, or write the answer."""
    if exercise_format == "open_answer":
        return "write_the_answer"
    parts, _, _ = parts_and_choices(exercise_format, fields)
    return "choose_one_answer" if parts == 1 else "several_parts"


def extended_structure(table, texts):
    """The 7 simple quantities and 11 more: lengths of the stem and context, parts and choices,
    the number of possible answers, option lengths and overlaps, and wording cues."""
    rows = []
    for activity, exercise_format in zip(table["activity_id"], table["exercise_format"]):
        fields = texts[activity]
        parts, choices, log_answers = parts_and_choices(exercise_format, fields)
        choice_texts = [text for group in option_groups(fields) for text in group] or \
            fields["items"] + fields["left_items"] + fields["right_items"]
        lengths = np.array([len(text.split()) for text in choice_texts])
        stem_words = word_set(fields["stem"])
        stem_tokens = fields["stem"].lower().replace("n't", " not").split()
        option_pairs = [word_overlap(word_set(a), word_set(b)) for group in option_groups(fields)
                        for i, a in enumerate(group) for b in group[i + 1:]]
        rows.append({
            "log_stem_words": np.log1p(len(fields["stem"].split())),
            "log_context_words": np.log1p(len((fields["context"] or "").split())),
            "log_parts": np.log1p(parts),
            "log_choices_per_part": np.log1p(choices),
            "log_possible_answers": log_answers,
            "mean_words_per_choice": lengths.mean() if len(lengths) else np.nan,
            "choice_length_spread":
                lengths.std() / lengths.mean() if len(lengths) > 1 and lengths.mean() else np.nan,
            "word_overlap_stem_choices":
                word_overlap(stem_words, word_set(" ".join(choice_texts))) if choice_texts else np.nan,
            "max_word_overlap_between_options": max(option_pairs) if option_pairs else np.nan,
            "negation_word_count": sum(token.strip(".,;:?!") in NEGATION_WORDS for token in stem_tokens),
            "explanation_word_count": sum(token.strip(".,;:?!") in EXPLANATION_WORDS for token in stem_tokens),
        })
    return pd.concat([simple_quantities(table, texts), pd.DataFrame(rows)], axis=1)
