"""The complete study's five other sequence models (protocol section 7), as short PyTorch reimplementations.

Each keeps its model's main idea, not its full original architecture, so that all six share one
training recipe. They share DKT's exercise and answer vectors, batches, training loop and forecast head
(forecasting/models/dkt.py):
- SAKT: one attention layer; the exercise asks, the earlier answers answer;
- simpleKT: SAKT with Rasch-style exercise vectors (format vector + exercise scalar x format
  variation vector, the scalar 0 for an exercise absent from the fitting rows) and keys from the
  earlier exercises;
- AKT: simpleKT with attention that decays with the number of answers in between, at a learned rate;
- EERNN: an LSTM over the answers; the forecast attends to the earlier states by exercise similarity;
- EKT: one LSTM state per exercise format, updated by that format's answers, read for the
  exercise's format.
EERNN and EKT always read the text (block T), and the structure (block S) on request."""

import numpy as np
import torch
from torch import nn

from analysis_settings import MAX_SEQUENCE_POSITIONS
from forecasting.models.dkt import ExerciseVectors, SequenceFamily, after_each_answer

FAMILIES_WITH_TEXT_ALWAYS = ("eernn", "ekt")
FAMILIES_WITH_RASCH_EXERCISES = ("simplekt", "akt")


class RaschExerciseVectors(ExerciseVectors):
    """The format's vector plus a scalar per fitted exercise times a variation vector of its format
    (index 0: an exercise absent from the fitting rows, kept at 0), plus the features."""

    def __init__(self, width, formats, features, exercises):
        super().__init__(width, formats, features)
        self.variation = nn.Embedding(formats, width)
        self.scalar = nn.Embedding(exercises + 1, 1, padding_idx=0)

    def forward(self, batch):
        vectors = self.format(batch["format"])
        vectors = vectors + self.scalar(batch["exercise"]) * self.variation(batch["format"])
        if self.features is not None:
            vectors = vectors + self.features(batch["features"])
        return vectors


def masked_attention(query, keys, values, visible, decay=None):
    """Scaled dot-product attention; visible[b, i, k] says whether row i may read slot k."""
    scores = query @ keys.transpose(1, 2) / keys.shape[-1] ** 0.5
    if decay is not None:
        scores = scores - decay
    scores = scores.masked_fill(~visible, float("-inf"))
    return torch.softmax(scores, dim=-1) @ values


class SequenceNetwork(nn.Module):
    """One network for the five families: `kind` picks how the answer history is read (an LSTM for
    EERNN, attention for SAKT, simpleKT and AKT, one state per format for EKT)."""

    def __init__(self, kind, width, formats, features, exercises):
        super().__init__()
        self.kind = kind
        self.exercise = (RaschExerciseVectors(width, formats, features, exercises)
                         if kind in FAMILIES_WITH_RASCH_EXERCISES else ExerciseVectors(width, formats, features))
        self.outcome = nn.Embedding(2, width)
        if kind == "eernn":
            self.recurrent = nn.LSTM(width, width, batch_first=True)
        if kind == "ekt":
            self.cell = nn.LSTMCell(width, width)
        if kind in ("sakt", "simplekt", "akt"):
            self.start = nn.Parameter(torch.zeros(2, width))  # key and value of an always-visible slot
            self.position = nn.Embedding(MAX_SEQUENCE_POSITIONS, width)
            self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
            self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.feed_forward = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        if kind == "akt":
            self.decay_rate = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch):
        """Logit of full credit for every position of every learner of the batch."""
        exercise = self.exercise(batch)
        answer = exercise + self.outcome(batch["correct"])
        history = batch["history"]  # (learners, positions): number of history rows
        if self.kind == "eernn":
            states = after_each_answer(self.recurrent(answer)[0])
            slots = torch.arange(states.shape[1])
            visible = ((slots[None, None, :] >= 1) & (slots[None, None, :] <= history[..., None])) | \
                      ((slots[None, None, :] == 0) & (history[..., None] == 0))
            similarity = nn.functional.normalize(exercise, dim=-1)
            similarity = similarity @ torch.cat([similarity[:, :1] * 0, similarity], dim=1).transpose(1, 2)
            weights = torch.softmax(similarity.masked_fill(~visible, float("-inf")), dim=-1)
            state = weights @ states
        elif self.kind == "ekt":
            state = self.per_format_states(answer, batch["format"], history)
        else:
            state = self.attend(exercise, answer, history)
        return self.head(torch.cat([state, exercise], dim=-1)).squeeze(-1)

    def attend(self, exercise, answer, history):
        """One attention block: each position reads only the answers before it."""
        learners, positions, width = answer.shape
        place = self.position(torch.arange(1, positions + 1))
        keys = (exercise if self.kind in FAMILIES_WITH_RASCH_EXERCISES else answer) + place
        keys = torch.cat([self.start[0].expand(learners, 1, width), keys], dim=1)
        values = torch.cat([self.start[1].expand(learners, 1, width), answer + place], dim=1)
        # Slot 0 is the always-visible start; slot k >= 1 holds the k-th answer. A row reads the
        # slots up to its number of history rows, so never its own answer or a later one.
        slots = torch.arange(positions + 1)
        visible = slots[None, None, :] <= history[..., None]
        decay = None
        if self.kind == "akt":
            distance = (history[..., None] - slots[None, None, :]).clamp(min=0) * (slots[None, None, :] > 0)
            decay = nn.functional.softplus(self.decay_rate) * distance
        read = masked_attention(self.query(exercise), self.key(keys), self.value(values), visible, decay)
        read = self.norm1(read + exercise)
        return self.norm2(read + self.feed_forward(read))

    def per_format_states(self, answer, formats, history):
        """EKT's knowledge state per format: each answer updates the state of its own format only."""
        learners, positions, width = answer.shape
        number_of_formats = self.exercise.format.num_embeddings
        hidden = answer.new_zeros(learners, number_of_formats, width)
        memory = answer.new_zeros(learners, number_of_formats, width)
        after = [hidden]
        rows = torch.arange(learners)
        for t in range(positions):
            new_hidden, new_memory = self.cell(answer[:, t], (hidden[rows, formats[:, t]], memory[rows, formats[:, t]]))
            hidden, memory = hidden.clone(), memory.clone()
            hidden[rows, formats[:, t]], memory[rows, formats[:, t]] = new_hidden, new_memory
            after.append(hidden)
        after = torch.stack(after, dim=1)  # (learners, positions + 1, formats, width)
        index = history[..., None, None].expand(-1, -1, number_of_formats, width)
        at_history = after.gather(1, index)
        return at_history.gather(2, formats[..., None, None].expand(-1, -1, 1, width)).squeeze(2)


class OtherSequenceFamily(SequenceFamily):
    """forecast(split, setting) for SAKT, simpleKT, AKT, EERNN or EKT, trained as DKT is."""

    def network(self, width, formats, features, exercises):
        return SequenceNetwork(self.kind, width, formats, features, exercises)

    def features(self, split, setting):
        if self.kind not in FAMILIES_WITH_TEXT_ALWAYS:
            return super().features(split, setting)
        text = self.blocks.block("T", split, setting)
        structure = self.blocks.block("S", split, setting)
        return np.hstack([text, structure]) if setting["exercise_features"] else text
