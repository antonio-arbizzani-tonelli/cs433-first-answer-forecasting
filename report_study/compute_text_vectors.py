"""Before step 4, once: the E5 and frozen Qwen vectors of every displayed text (protocol section 4).

A vector depends on the text only, never on an outcome, so it is computed once per distinct text:
the whole exercise, the stem, the context and every single option (multiple-choice options and
the options of each blank). The models are downloaded at a fixed revision into
data/downloaded_models/ and run on the CPU. It takes about half an hour.

Writes data/text_vectors/e5.npz and data/text_vectors/frozen_qwen.npz (text_sha256, vectors) and
results/report_study/step_04_feature_study/text_vectors_summary.json. The Azure vectors come with the data
(data/text_vectors/azure.npz, docs/DATA.md); this script only checks that they cover every text."""

import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import LOCAL_TEXT_ENCODERS, TEXT_ENCODER_MAX_TOKENS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.features.text_utils import option_groups, text_hash  # noqa: E402

BATCH = 32


def distinct_texts():
    """Every displayed string that gets a vector, in a fixed order."""
    texts = set()
    for fields in dataset.exercise_texts().values():
        texts.update([fields["whole_text"], fields["stem"]])
        texts.update(option for group in option_groups(fields) for option in group)
        if fields["context"]:
            texts.add(fields["context"])
    return sorted(texts)


def encode(name, texts):
    """Mean of the last hidden states over the text's tokens (and unit length for E5)."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    setting = LOCAL_TEXT_ENCODERS[name]
    folder = snapshot_download(setting["model"], revision=setting["revision"],
                               local_dir=paths.DOWNLOADED_MODELS / setting["model"].replace("/", "--"),
                               allow_patterns=["*.json", "model.safetensors", "*.txt", "*.model"])
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder, dtype=torch.float32).eval()
    inputs = [setting["prefix"] + text for text in texts]
    lengths = np.array([len(ids) for ids in tokenizer(inputs, add_special_tokens=True)["input_ids"]])
    order = np.argsort(lengths, kind="stable")
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    start_time = time.time()
    with torch.inference_mode():
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            batch = tokenizer([inputs[i] for i in rows], padding=True, truncation=True,
                              max_length=TEXT_ENCODER_MAX_TOKENS, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = ((hidden * mask).sum(1) / mask.sum(1)).numpy()
            if setting["unit_length"]:
                pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            vectors[rows] = pooled
            if start // BATCH % 50 == 0:
                seconds = time.time() - start_time
                print(f"{name}: {start + len(rows)} of {len(texts)} texts, {seconds:.0f} s", flush=True)
    return vectors, {"model": setting["model"], "revision": setting["revision"], "prefix": setting["prefix"],
                     "pooling": "mean of the last hidden states over the text's tokens",
                     "unit_length": setting["unit_length"], "dimensions": int(vectors.shape[1]),
                     "median_tokens": float(np.median(lengths)), "max_tokens": int(lengths.max()),
                     "truncated_texts": int((lengths > TEXT_ENCODER_MAX_TOKENS).sum())}


def main():
    texts = distinct_texts()
    hashes = np.array([text_hash(text) for text in texts])
    paths.TEXT_VECTORS.mkdir(parents=True, exist_ok=True)
    summary = {"distinct_texts": len(texts)}
    for name in LOCAL_TEXT_ENCODERS:
        vectors, summary[name] = encode(name, texts)
        np.savez(paths.TEXT_VECTORS / f"{name}.npz", text_sha256=hashes, vectors=vectors)
    with np.load(paths.TEXT_VECTORS / "azure.npz", allow_pickle=False) as azure:
        covered = set(azure["text_sha256"].tolist())
        summary["azure"] = {"model": "text-embedding-3-small", "dimensions": int(azure["vectors"].shape[1]),
                            "texts_without_vector": int(sum(h not in covered for h in hashes))}
    summary_path = paths.REPORT_STUDY_RESULTS / "step_04_feature_study" / "text_vectors_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
