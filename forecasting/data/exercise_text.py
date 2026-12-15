"""The text of an exercise as the learner sees it, before answering.

Only displayed strings are kept, never the answer key, the rationale or the learner's answer.
Options are sorted so that their stored order (which can reveal the key) is not kept."""

import hashlib
import json

EMPTY_FIELDS = {"stem": None, "context": None, "options": [], "blank_option_groups": [],
                "items": [], "categories": [], "left_items": [], "right_items": []}


def sorted_texts(parts, field):
    return sorted(part[field] for part in parts)


def exercise_fields(exercise_format, content):
    """Return the displayed fields: stem, context, options and the format's own lists."""
    fields = {key: (list(value) if isinstance(value, list) else value) for key, value in EMPTY_FIELDS.items()}
    if exercise_format in ("multiple_choice", "open_answer"):
        fields["stem"], fields["context"] = content["question_text"], content.get("scenario")
        if exercise_format == "multiple_choice":
            fields["options"] = sorted_texts(content["options"], "option_text")
    elif exercise_format == "fill_in_the_blank":
        fields["stem"] = content["content"]["text"]
        fields["blank_option_groups"] = [sorted_texts(blank["options"], "text")
                                         for blank in content["content"]["blanks"]]
    else:
        data = content["data"]
        fields["stem"], fields["context"] = data["title"], data.get("subtitle")
        if exercise_format == "categorization":
            fields["items"] = sorted_texts(data["items"], "hint")
            fields["categories"] = sorted_texts(data["zones"], "description")
        elif exercise_format == "sequencing":
            fields["items"] = sorted_texts(data["items"], "description")
        else:  # matching
            fields["left_items"] = sorted(item["left"]["text"] for item in data["items"])
            fields["right_items"] = sorted(item["right"]["text"] for item in data["items"])
    return fields


def whole_text(fields):
    """All displayed strings, one per line: stem, context, options, blank options, lists."""
    parts = [fields["stem"], fields["context"], *fields["options"]]
    for group in fields["blank_option_groups"]:
        parts.extend(group)
    for name in ("items", "categories", "left_items", "right_items"):
        parts.extend(fields[name])
    return "\n".join(part for part in parts if part)


def exercise_id(exercise_format, fields):
    """The same id for the same displayed exercise, whoever was shown it."""
    canonical = json.dumps({"format": exercise_format, **fields}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
