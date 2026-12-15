"""The fixed placement of Qwen4-35B-A3B on the 4 A100 GPUs of one job.

Imported by train_on_inner_splits.py and run_outer_control_and_test_parts.py. create_manifest builds the
content of device_map.json from the model's config.json and weight index: decoder layers 0-9, 10-19, 20-30 and
31-39 on GPUs 0, 1, 2 and 3, the output head on GPU 3, the rest on GPU 0. preserve_native_cpu_table expands the
map, at loading, so that the n-gram table the architecture keeps in host memory stays there."""

from itertools import chain


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
LAYER_PREFIX = "model.language_model.layers"
TEXT_LAYER_PREFIX = "model.layers"
LAYER_RANGES = ((0, 10), (10, 20), (20, 31), (31, 40))
NGRAM_TABLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"


def create_manifest(weight_names, config):
    if config["tie_word_embeddings"] or config["text_config"]["tie_word_embeddings"]:
        raise ValueError("The split embedding and head placement requires untied weights.")
    checkpoint_layers = {
        int(name.removeprefix(f"{LAYER_PREFIX}.").split(".", 1)[0])
        for name in weight_names if name.startswith(f"{LAYER_PREFIX}.")
    }
    placement = {"lm_head": 3, "model.visual": 2, "mtp": 3}
    layer_placement = {
        layer: gpu for gpu, (start, stop) in enumerate(LAYER_RANGES)
        for layer in range(start, stop)
    }
    if checkpoint_layers != set(layer_placement):
        raise ValueError("The map does not cover the decoder layers in this checkpoint.")
    placement.update({f"{LAYER_PREFIX}.{layer}": gpu for layer, gpu in layer_placement.items()})
    placement[""] = 0
    return {"model": MODEL, "revision": REVISION, "device_map": placement}


def preserve_native_cpu_table(model, placement):
    """The map with one entry per parameter or buffer wherever a prefix would also cover the n-gram table,
    and the table's name, which the map leaves out."""
    parameters = dict(model.named_parameters())
    native_names = [name for name in parameters if name.endswith(NGRAM_TABLE_SUFFIX)]
    if (len(native_names) != 1
            or NGRAM_TABLE_SUFFIX[1:] not in getattr(model, "_no_placement_params", ())):
        raise ValueError("Expected the Qwen4 architecture-managed n-gram table.")
    table = native_names[0]
    # AutoModelForCausalLM can load the text-only view of the same checkpoint.
    if table.startswith(TEXT_LAYER_PREFIX + "."):
        placement = {
            key.replace(LAYER_PREFIX + ".", TEXT_LAYER_PREFIX + ".", 1)
            if key.startswith(LAYER_PREFIX + ".") else key: gpu
            for key, gpu in placement.items()
        }
    prefixes = tuple(sorted(placement, key=len, reverse=True))
    explicit = {}
    for name in chain(parameters, dict(model.named_buffers())):
        if name == table:
            continue
        group = next((key for key in prefixes if key and name.startswith(key + ".")), "")
        # A parent prefix would implicitly include the table in CUDA placement.
        key = name if not group or table.startswith(group + ".") else group
        explicit[key] = placement[group]
    if set(explicit.values()) != set(range(4)):
        raise ValueError("The explicit map must use all four GPUs.")
    return explicit, table
