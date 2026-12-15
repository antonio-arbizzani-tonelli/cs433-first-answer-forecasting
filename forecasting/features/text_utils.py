"""Small helpers on displayed text, shared by the input blocks."""

import hashlib
import re


def word_set(text):
    """Lower-case words of two letters or more."""
    return set(re.findall(r"[^\W\d_]{2,}", text.lower()))


def word_overlap(a, b):
    """Share of words in common: |a ∩ b| / |a ∪ b| (0 for two empty sets)."""
    return len(a & b) / len(a | b) if a | b else 0.0


def text_hash(text):
    """The key of a text in the stored text vectors."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def option_groups(fields):
    """The multiple-choice options as one group, or the options of each blank."""
    return [fields["options"]] if fields["options"] else [group for group in fields["blank_option_groups"] if group]
