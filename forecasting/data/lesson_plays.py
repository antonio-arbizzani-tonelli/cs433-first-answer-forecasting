"""The lesson screens each learner played: text, video, diagram and image activities of the delivery.

A play is one non-skipped viewing of a screen. Plays are records, not evidence of reading or
attention."""

import csv
import json

import pandas as pd

SCREEN_KINDS = {"text-statement": "text", "text-band": "text", "explanation": "text", "video": "video",
                "mindmap": "diagram", "flowchart": "diagram", "diagram-flowchart": "diagram",
                "quadrant-diagram": "diagram", "image": "image", "generated-image": "image"}


def read_lesson_plays(delivery, learners):
    """One row per play by one of these learners, in learner order then time order. Text screens
    keep their displayed text."""
    with (delivery / "prod" / "generations.csv").open(encoding="utf-8-sig", newline="") as source:
        owners = {row["generation"]: (row["learner"], row["lesson"]) for row in csv.DictReader(source)}
    plays = []
    with (delivery / "prod" / "activities.jsonl").open(encoding="utf-8-sig") as source:
        for activity in map(json.loads, source):
            kind = SCREEN_KINDS.get(activity.get("modality"))
            learner, lesson = owners.get(activity.get("generation"), (None, None))
            if kind is None or learner not in learners:
                continue
            content = (activity.get("chunk") or {}).get("content") if kind == "text" else None
            for play in activity.get("engagement") or []:
                if not play.get("skipped") and play.get("submitted_at"):
                    plays.append({"learner_id": learner, "lesson": lesson, "screen": activity["round"],
                                  "kind": kind, "played_at": play["submitted_at"],
                                  "text": content if isinstance(content, str) else ""})
    plays = pd.DataFrame(plays)
    plays["played_at"] = pd.to_datetime(plays["played_at"], utc=True, format="ISO8601")
    return plays.sort_values(["learner_id", "played_at", "screen"], ignore_index=True)
