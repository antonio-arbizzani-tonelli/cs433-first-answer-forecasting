"""Grade every learner's first answer to every exercise, from Scholé's delivery.

One row per delivered exercise: the learner's first non-skipped answer, graded full credit (1)
or not (0) with the rules of Scholé's tutor. The share of the exercise's parts answered right
(blanks, items, pairs or positions; 0 or 1 for multiple choice and open answers) is kept as
partial credit. Decision-tree exercises are left out: they have no right answer. Exercises whose
stored content cannot be graded or shown reliably are excluded,
each with a named reason (`exclusion_reason`)."""

from collections import Counter
import json

# Source format names -> the names used in this project.
FORMATS = {"mcq": "multiple_choice", "multiple-choice-question": "multiple_choice",
           "fill-blank": "fill_in_the_blank", "fill-in-the-blank-question": "fill_in_the_blank",
           "categorization": "categorization", "connection": "matching", "sequencing": "sequencing",
           "decision-tree": "decision_tree", "open-answer": "open_answer",
           "open-answer-question": "open_answer"}


def share_of_parts_correct(exercise_format, content, answer):
    """Return the share of the exercise's parts answered right (1 is full credit), or None when
    the answer cannot be graded."""
    try:
        if exercise_format == "multiple_choice":
            chosen = answer.get("selected_option_id")
            options = content["options"]
            if not isinstance(chosen, int) or not 0 <= chosen < len(options):
                return None
            return float(bool(options[chosen].get("is_correct")))
        if exercise_format == "fill_in_the_blank":
            answers = answer.get("answers", {})
            blanks = content.get("content", {}).get("blanks", [])
            if not blanks:
                return None
            parts = []
            for blank in blanks:
                key = {option["text"]: option.get("is_correct") for option in blank.get("options", [])}
                if answers.get(blank["id"]) not in key:
                    return None
                parts.append(bool(key[answers.get(blank["id"])]))
            return sum(parts) / len(parts)
        if exercise_format == "categorization":
            placements = answer.get("placements", {})
            items = content.get("data", {}).get("items", [])
            if not items or len(placements) < len(items):
                return None
            parts = [placements.get(str(i)) == item.get("correctZone") for i, item in enumerate(items)]
            return sum(parts) / len(parts)
        if exercise_format == "matching":
            pairs = answer.get("pairs", {})
            items = content.get("data", {}).get("items", [])
            if not items or len(pairs) < len(items):
                return None
            parts = [pairs.get(item["id"]) == item["id"] for item in items]
            return sum(parts) / len(parts)
        if exercise_format == "sequencing":
            order = answer.get("order")
            items = content.get("data", {}).get("items", [])
            if not isinstance(order, list) or len(order) != len(items):
                return None
            positions = [item.get("correctPosition", i) for i, item in enumerate(items)]
            target = sorted(range(len(items)), key=lambda i: positions[i])
            parts = [a == b for a, b in zip(order, target)]
            return sum(parts) / len(parts)
        if exercise_format == "open_answer":
            verdict = answer.get("llm_feedback", {}).get("is_correct")
            if verdict is None:
                return None
            return float(bool(verdict))
    except (KeyError, IndexError, TypeError):
        return None
    return None


def is_blank(value):
    if isinstance(value, str):
        return not value.strip()
    return value is None or (isinstance(value, (list, dict)) and not value)


def exclusion_reason(exercise_format, content, answer):
    """The reason to exclude an exercise, or None. The checks run in this order."""
    if exercise_format == "fill_in_the_blank":
        answers = answer.get("answers", {})
        conflicting_texts, chosen_keys = False, []
        for blank in content.get("content", {}).get("blanks", []):
            keys_by_text = {}
            for option in blank.get("options", []):
                keys_by_text.setdefault(option.get("text"), set()).add(option.get("is_correct"))
            conflicting_texts |= any(len(keys) > 1 for keys in keys_by_text.values())
            if answers.get(blank.get("id")) not in keys_by_text:
                return "fill_in_the_blank_answer_not_among_options"
            chosen_keys.append({key for key in keys_by_text[answers.get(blank.get("id"))] if type(key) is bool})
        if any(len(keys) > 1 for keys in chosen_keys) and all(True in keys for keys in chosen_keys):
            return "fill_in_the_blank_grade_ambiguous"
        if conflicting_texts:
            return "fill_in_the_blank_option_text_with_two_keys"
    data = content.get("data", {})
    if exercise_format == "categorization":
        descriptions = {}
        for zone in data.get("zones", []):
            descriptions.setdefault(zone.get("id"), set()).add(str(zone.get("description")))
        if any(len(found) > 1 for found in descriptions.values()):
            return "categorization_category_ids_collide"
        if (any(is_blank(item.get("hint")) for item in data.get("items", []))
                or any(is_blank(zone.get("description")) for zone in data.get("zones", []))):
            return "categorization_text_incomplete"
    if exercise_format == "sequencing" and any(is_blank(item.get("description")) for item in data.get("items", [])):
        return "sequencing_text_incomplete"
    return None


def first_answer(activity):
    """The learner's first non-skipped answer to a delivered exercise, or None."""
    plays = sorted(activity.get("engagement") or [],  # null for some activities of the delivery
                   key=lambda play: (play.get("play_number", 0), play.get("submitted_at", "")))
    return next((play for play in plays if not play.get("skipped")), None)


def answered_exercises(raw_delivery, left_out):
    """Yield (activity, format, first answer) for every answered exercise with a right answer.

    Counts in `left_out` the decision-tree exercises and the exercises never answered."""
    with (raw_delivery / "prod" / "activities.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            activity = json.loads(line)
            exercise_format = FORMATS.get(activity.get("modality"))
            first = first_answer(activity)
            if exercise_format == "decision_tree":
                left_out["decision_tree_exercises"] += 1
            elif exercise_format is None:
                left_out["not_a_graded_exercise"] += 1  # text, video, role-play and other activities
            elif first is None:
                left_out["never_answered_or_only_skipped"] += 1
            else:
                yield activity, exercise_format, first


def read_first_attempts(raw_delivery):
    """Return the graded first attempts (one dict each, with the exercise content) and the
    number of delivered exercises left out, by reason."""
    attempts, left_out = [], Counter()
    for activity, exercise_format, first in answered_exercises(raw_delivery, left_out):
        content, answer = activity.get("chunk") or {}, first.get("modality_engagement", {})  # chunk: can be null
        reason = exclusion_reason(exercise_format, content, answer)
        share = share_of_parts_correct(exercise_format, content, answer)
        if reason or share is None:
            left_out[reason or "answer_cannot_be_graded"] += 1
            continue
        attempts.append({"activity_id": activity["round"], "generation": activity["generation"],
                         "exercise_format": exercise_format, "content": content,
                         "submitted_at": first["submitted_at"], "correct": int(share == 1),
                         "share_of_parts_correct": share})
    return attempts, left_out
