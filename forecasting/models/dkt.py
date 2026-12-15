"""Deep knowledge tracing (DKT, protocol section 7), a short PyTorch reimplementation.

- An exercise is a vector of the model's width: an embedding of its format, plus a linear map of its
  exercise features (blocks S and T) when the setting asks for them.
- An answer is the exercise vector plus an embedding of its outcome; an LSTM reads the answers.
- The forecast of a row reads the state reached after the row's history rows (the learner's first
  `earlier_answers` rows) and passes it, with the exercise vector, through one hidden layer.

The training loop, the batches and the family are written for any network of this shape, so that the
complete study's other sequence models (other_studies/complete_study/models/sequence_models.py) reuse them."""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from analysis_settings import GRIDS, SEED, SEQUENCE_TRAINING
from forecasting.models.tuning import setting_key

torch.set_num_threads(1)  # the same arithmetic on every machine, and room for parallel runs
LEARNERS_PER_BATCH = SEQUENCE_TRAINING["learners_per_batch"]


class ExerciseVectors(nn.Module):
    """An exercise as a vector: its format's embedding, plus a linear map of its features if any."""

    def __init__(self, width, formats, features):
        super().__init__()
        self.format = nn.Embedding(formats, width)
        self.features = nn.Linear(features, width) if features else None

    def forward(self, batch):
        vectors = self.format(batch["format"])
        if self.features is not None:
            vectors = vectors + self.features(batch["features"])
        return vectors


def after_each_answer(outputs):
    """Prepend the empty state: slot k holds the state after the first k answers."""
    return torch.cat([outputs[:, :1] * 0, outputs], dim=1)


class DKTNetwork(nn.Module):
    """DKT: an LSTM over the learner's answers (exercise vector plus outcome) whose state, with the next
    exercise's vector, goes through a one-layer ReLU head to the logit of full credit."""

    def __init__(self, width, formats, features):
        super().__init__()
        self.exercise = ExerciseVectors(width, formats, features)
        self.outcome = nn.Embedding(2, width)
        self.recurrent = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch):
        """Logit of full credit for every position of every learner of the batch."""
        exercise = self.exercise(batch)
        answer = exercise + self.outcome(batch["correct"])
        history = batch["history"]  # (learners, positions): number of history rows
        states = after_each_answer(self.recurrent(answer)[0])
        state = states.gather(1, history[..., None].expand(-1, -1, states.shape[-1]))
        return self.head(torch.cat([state, exercise], dim=-1)).squeeze(-1)


class SequenceData:
    """The rows of a split's learners, as padded batches of whole learners."""

    def __init__(self, rows, features):
        self.learner_positions = [np.asarray(group)
                                  for group in rows.groupby("learner_id", sort=False).indices.values()]
        self.columns = {"format": torch.as_tensor(rows["exercise_format"].factorize()[0]),
                        "correct": torch.as_tensor(rows["correct"].to_numpy(dtype=int)),
                        "history": torch.as_tensor(rows["earlier_answers"].to_numpy(dtype=int)),
                        "features": torch.as_tensor(features, dtype=torch.float32)}

    def batch(self, learners, exercise_codes):
        """The padded tensors of a batch of learners, each with their rows in order."""
        groups = [self.learner_positions[i] for i in learners]
        length = max(len(group) for group in groups)
        index = np.zeros((len(groups), length), dtype=int)
        present = np.zeros((len(groups), length), dtype=bool)
        for i, group in enumerate(groups):
            index[i, :len(group)], present[i, :len(group)] = group, True
        index = torch.as_tensor(index)
        batch = {name: column[index] for name, column in self.columns.items()}
        batch["exercise"] = torch.as_tensor(exercise_codes)[index]
        batch["present"], batch["positions"] = torch.as_tensor(present), index
        batch["history"] = batch["history"] * batch["present"]  # padding reads the empty state
        return batch


def train_and_forecast(make_network, data, exercise_codes, fitting_learners, scored_learners, width, weight_decay,
                       seed, epochs, kept_epoch):
    """{epoch: forecasts of the scored learners' rows, by row} after each epoch of one training run,
    the mean training loss of each epoch, and the network's weights after epoch `kept_epoch`.
    make_network(width, formats, features, exercises) builds the network once the seed is set."""
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    model = make_network(width, int(data.columns["format"].max()) + 1, data.columns["features"].shape[1],
                         int(exercise_codes.max()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=SEQUENCE_TRAINING["learning_rate"], weight_decay=weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    forecasts, training_losses = {}, []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        shuffled = order.permutation(fitting_learners)
        for start in range(0, len(shuffled), LEARNERS_PER_BATCH):
            batch = data.batch(shuffled[start:start + LEARNERS_PER_BATCH], exercise_codes)
            logits = model(batch)
            loss = loss_function(logits[batch["present"]], batch["correct"][batch["present"]].float())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), SEQUENCE_TRAINING["gradient_clip"])
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        by_row = {}
        with torch.no_grad():
            for start in range(0, len(scored_learners), LEARNERS_PER_BATCH):
                batch = data.batch(scored_learners[start:start + LEARNERS_PER_BATCH], exercise_codes)
                probability = torch.sigmoid(model(batch))
                by_row.update(zip(batch["positions"][batch["present"]].tolist(),
                                  probability[batch["present"]].tolist()))
        forecasts[epoch] = by_row
        training_losses.append(float(np.mean(losses)))
        if epoch == kept_epoch:
            kept_weights = copy.deepcopy(model.state_dict())
    return forecasts, training_losses, kept_weights


class SequenceFamily:
    """forecast(split, setting) for DKT; setting has width, weight_decay, epochs, exercise_features and the
    logistic's text settings. The complete study's sequence models override `network` and `features`."""

    def __init__(self, rows, blocks, kind="dkt", seed=SEED):
        self.rows, self.blocks, self.kind, self.seed = rows, blocks, kind, seed
        self.longest_grid_epochs = max(GRIDS[kind]["epochs"])  # one training run serves every epoch of the grid
        self.learners = rows["learner_id"].to_numpy()
        self.trained = {}  # (split, setting without epochs) -> {epoch: {row: forecast}}
        self.training_losses = {}  # same key -> mean training loss of each epoch
        self.trained_weights = None  # the network of the last training run, at its setting's epochs (step 8 saves it)

    def network(self, width, formats, features, exercises):
        return DKTNetwork(width, formats, features)

    def features(self, split, setting):
        """Blocks S and T if the setting asks for exercise features, otherwise none."""
        text = self.blocks.block("T", split, setting)
        structure = self.blocks.block("S", split, setting)
        return np.hstack([structure, text]) if setting["exercise_features"] else np.zeros((len(self.rows), 0))

    def forecast(self, split, setting):
        name, fitting, scored = split
        key = (name, setting_key({key: value for key, value in setting.items() if key != "epochs"}))
        if setting["epochs"] not in self.trained.get(key, {}):
            data = SequenceData(self.rows, self.features(split, setting))
            # 1, 2, ... for the exercises of the fitting rows; 0 for an exercise they do not have.
            fitted_exercises = pd.Index(self.rows.loc[fitting, "exercise_id"].unique())
            exercise_codes = fitted_exercises.get_indexer(self.rows["exercise_id"]) + 1
            learner_index = {learner: i for i, learner in enumerate(self.rows["learner_id"].unique())}
            fitting_learners = np.array(sorted({learner_index[x] for x in self.learners[fitting]}))
            scored_learners = np.array(sorted({learner_index[x] for x in self.learners[scored]}))
            self.trained[key], self.training_losses[key], self.trained_weights = train_and_forecast(
                self.network, data, exercise_codes, fitting_learners, scored_learners, setting["width"],
                setting["weight_decay"], self.seed, max(self.longest_grid_epochs, setting["epochs"]), setting["epochs"])
        by_row = self.trained[key][setting["epochs"]]
        return np.array([by_row[row] for row in np.flatnonzero(scored)])
