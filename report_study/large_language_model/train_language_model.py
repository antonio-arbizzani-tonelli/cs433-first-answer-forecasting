"""On a GPU: fine-tune one language model on the package's splits and forecast (protocol section 7): the
25 development splits of step 5, or the one split of the test package of step 8.

Usage (from kuma/kuma_main_run.sbatch, with the key in the environment variable EXCHANGE_KEY):
    python train_language_model.py MODEL PACKAGE OUTPUT_FOLDER
MODEL is a key of LANGUAGE_MODELS in analysis_settings.py (the package carries them).

- Prompt: the learner's earlier exercises, most recent first, each with its format, text and
  "correct" or "wrong", then the current exercise and "Answer:"; older exercises are dropped first
  to fit the context. The forecast is the two-way softmax of the next-token scores of " correct"
  and " wrong"; training uses the usual loss on that one token.
- Every split: fitted on its fitting rows (one epoch, the fixed recipe), forecasts its scored rows.
- Controls, on the outer splits of the development package only: the same fit with the exercise
  texts shuffled among exercises, and the pretrained model with no training (zero-shot).
Each finished split is saved in OUTPUT_FOLDER/MODEL/<run>/<split>.csv, so a stopped job can
resume. At the end, OUTPUT_FOLDER/MODEL_forecasts.bin holds every forecast, encrypted with the key."""

import gzip
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

from cryptography.fernet import Fernet
import numpy as np
import peft
import torch
import transformers

HEADER = "Earlier exercises of this learner, most recent first:\n"


def read_package(path, key):
    return json.loads(gzip.decompress(Fernet(key).decrypt(Path(path).read_bytes())))


def shuffled_texts(rows, seed):
    """Every distinct exercise text replaced by another one, the same way everywhere."""
    texts = sorted({row["text"] for row in rows})
    permuted = np.random.default_rng(seed).permutation(len(texts))
    mapping = {text: texts[j] for text, j in zip(texts, permuted)}
    return [{**row, "text": mapping[row["text"]]} for row in rows]


def encode_prompts(rows, tokenizer, context_tokens):
    """Token ids of every row's prompt; rows are in learner order, then submission order."""
    def ids(text, special=False):
        return tokenizer(text, add_special_tokens=special).input_ids

    header = ids(HEADER, special=True)
    lines = [ids(f"[{row['format']}] {row['text']} -> {'correct' if row['correct'] else 'wrong'}\n") for row in rows]
    first_of_learner, prompts = {}, []
    for i, row in enumerate(rows):
        start = first_of_learner.setdefault(row["learner_id"], i)
        prefix, text, suffix = ids(f"Current exercise:\n[{row['format']}] "), ids(row["text"]), ids("\nAnswer:")
        room = context_tokens - len(header) - len(prefix) - len(suffix)
        current = prefix + text[:room] + suffix
        history = []
        for j in range(start + row["earlier_answers"] - 1, start - 1, -1):  # most recent first
            if len(header) + sum(map(len, history)) + len(lines[j]) + len(current) > context_tokens:
                break
            history.append(lines[j])
        prompts.append(header + [token for line in history for token in line] + current)
    return prompts


def batches(prompts, positions, size, pad_id):
    """Left-padded batches, so that the last position of every row is its last prompt token."""
    for start in range(0, len(positions), size):
        chosen = [prompts[p] for p in positions[start:start + size]]
        width = max(map(len, chosen))
        ids = torch.full((len(chosen), width), pad_id)
        mask = torch.zeros((len(chosen), width), dtype=torch.long)
        for i, prompt in enumerate(chosen):
            ids[i, width - len(prompt):], mask[i, width - len(prompt):] = torch.tensor(prompt), 1
        yield ids.cuda(), mask.cuda(), positions[start:start + size]


def last_scores(model, ids, mask):
    """Next-token scores at the last prompt position. The output layer runs in float32: in half
    precision it rounds the scores to steps of up to 0.125, and the forecasts to a few dozen values."""
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    hidden = model.get_decoder()(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 use_cache=False).last_hidden_state[:, -1]  # no cache: one forward pass only
    head = model.get_output_embeddings()
    with torch.autocast("cuda", enabled=False):
        # .to(): with the model spread over several GPUs, the head may sit on another one
        return torch.nn.functional.linear(hidden.float().to(head.weight.device), head.weight.float(),
                                          None if head.bias is None else head.bias.float())


def load_model(settings, revision_log):
    model = transformers.AutoModelForCausalLM.from_pretrained(settings["model"], revision=settings["revision"],
                                                              dtype=torch.float32).cuda()
    revision_log[settings["model"]] = model.config._commit_hash
    return model


def prepare_training(model, settings):
    if settings["training"] == "lora":
        config = peft.LoraConfig(r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], lora_dropout=0.0,
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
        return peft.get_peft_model(model, config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in (*model.model.layers[-2:], model.lm_head):  # the head shares its weights with the embeddings
        for parameter in module.parameters():
            parameter.requires_grad = True
    return model


def fit(model, prompts, targets, fitting, recipe, pad_id):
    """One epoch over the fitting rows in a seeded order; the learning rate decays linearly to 0."""
    torch.manual_seed(recipe["seed"])
    order = np.random.default_rng(recipe["seed"]).permutation(fitting)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    steps = math.ceil(len(order) / recipe["effective_batch"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)
    half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=half == torch.float16)
    model.train()
    for step in range(steps):
        chunk = order[step * recipe["effective_batch"]:(step + 1) * recipe["effective_batch"]]
        for ids, mask, rows in batches(prompts, chunk, recipe["micro_batch"], pad_id):
            with torch.autocast("cuda", dtype=half):
                scores = last_scores(model, ids, mask).float()
            answers = torch.tensor(targets[rows], device=scores.device)
            loss = torch.nn.functional.cross_entropy(scores, answers, reduction="sum")
            scaler.scale(loss / len(chunk)).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        schedule.step()


@torch.no_grad()
def forecast(model, prompts, scored, answer_ids, pad_id):
    model.eval()
    half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    result = np.empty(len(scored))
    done = 0
    for ids, mask, rows in batches(prompts, scored, 16, pad_id):
        with torch.autocast("cuda", dtype=half):
            scores = last_scores(model, ids, mask).float()[:, answer_ids]
        result[done:done + len(rows)] = torch.softmax(scores, dim=-1)[:, 0].cpu().numpy()
        done += len(rows)
    return result


def main(model_name, package_path, output_folder):
    key = os.environ["EXCHANGE_KEY"].encode()
    package = read_package(package_path, key)
    settings, recipe, rows = package["models"][model_name], package["recipe"], package["rows"]
    folder = Path(output_folder) / model_name
    tokenizer = transformers.AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    answer_ids = [tokenizer(word, add_special_tokens=False).input_ids[0] for word in recipe["answer_words"]]
    targets = np.array([answer_ids[0] if row["correct"] else answer_ids[1] for row in rows])
    folds = np.array([row["fold"] for row in rows])
    runs = {"trained": (rows, package["splits"]),
            "shuffled_texts": (shuffled_texts(rows, recipe["seed"]),
                               [split for split in package["splits"] if split["name"].startswith("outer")]),
            "zero_shot": (rows, [split for split in package["splits"] if split["name"].startswith("outer")])}
    log_path = folder / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {"model": settings["model"], "revisions": {},
                                                                       "seconds": {}, "gpus": [], "versions": []}
    log["gpus"].append(torch.cuda.get_device_name())
    log["versions"].append({"python": platform.python_version(), "torch": torch.__version__,
                            "transformers": transformers.__version__, "peft": peft.__version__})
    for run, (run_rows, splits) in runs.items():
        prompts = encode_prompts(run_rows, tokenizer, recipe["context_tokens"])
        for split in splits:
            target = folder / run / f"{split['name']}.csv"
            if target.exists():
                continue
            started = time.time()
            torch.manual_seed(recipe["seed"])  # the LoRA matrices start the same way in every split and session
            model = load_model(settings, log["revisions"])
            scored = np.flatnonzero(folds == split["scored_fold"])
            if run != "zero_shot":
                model = prepare_training(model, settings)
                fit(model, prompts, targets, np.flatnonzero(np.isin(folds, split["fitting_folds"])), recipe, pad_id)
            probabilities = forecast(model, prompts, scored, answer_ids, pad_id)
            target.parent.mkdir(parents=True, exist_ok=True)
            lines = ["activity_id,forecast"] + [f"{rows[i]['activity_id']},{p:.6f}"
                                                for i, p in zip(scored, probabilities)]
            target.write_text("\n".join(lines) + "\n")
            log["seconds"][f"{run}/{split['name']}"] = round(time.time() - started)
            log_path.write_text(json.dumps(log, indent=1))
            print(run, split["name"], log["seconds"][f"{run}/{split['name']}"], "seconds", flush=True)
            del model
            torch.cuda.empty_cache()
    forecasts = {run: {path.stem: path.read_text() for path in sorted((folder / run).glob("*.csv"))} for run in runs}
    payload = gzip.compress(json.dumps({"log": log, "forecasts": forecasts}).encode())
    (Path(output_folder) / f"{model_name}_forecasts.bin").write_bytes(Fernet(key).encrypt(payload))
    print("done:", Path(output_folder) / f"{model_name}_forecasts.bin")


if __name__ == "__main__":
    main(*sys.argv[1:4])
