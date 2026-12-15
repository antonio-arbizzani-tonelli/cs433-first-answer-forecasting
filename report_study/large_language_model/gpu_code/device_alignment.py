"""On a GPU: keep Qwen4's tensor operations on the GPU that holds each decoder layer.

Imported by fit_large_model_parts.py and run_outer_control_and_test_parts.py. The device map is read from the
file named by the environment variable DEVICE_MAP_FILE (device_map.json, written by device_placement.py); the
layers whose inputs can arrive from another GPU get a forward that moves the inputs to the layer's GPU and the
output back."""

from contextlib import nullcontext
from functools import wraps
import json
import os
from pathlib import Path

from accelerate.utils import send_to_device
import torch


_CACHE_KEYS = ("cache", "past_key_values", "cache_params")
_NGRAM_TABLE = "ple.ple_embedding.ngram_embedding.weight"


def configured_device_map_path():
    path = os.environ.get("DEVICE_MAP_FILE")
    return Path(path) if path else None


def model_device_map(model_name, revision):
    """The placement of device_map.json, after checking it names this model and uses the 4 GPUs."""
    path = configured_device_map_path()
    if path is None:
        return None
    manifest = json.loads(path.read_text())
    placement = manifest["device_map"]
    if (manifest["model"] != model_name or manifest["revision"] != revision
            or torch.cuda.device_count() != 4 or set(placement.values()) != set(range(4))):
        raise ValueError("The Qwen4 device map requires the pinned model and all four GPUs.")
    return placement


def aligned_forward(layer):
    original = layer.forward

    @wraps(original)
    def forward(input_ids, *args, **kwargs):
        source = input_ids.device
        target = layer.layer_multipliers.device
        if source == target:
            return original(input_ids, *args, **kwargs)
        if layer.ngram_heads_vocab_sizes.device != target or layer.ngram_heads_offsets.device != target:
            raise RuntimeError("Qwen4 n-gram index buffers are on different devices.")
        return original(input_ids.to(target), *args, **kwargs).to(source)

    return forward


def aligned_ple_forward(layer):
    original = layer.forward

    @wraps(original)
    def forward(hidden_states, input_ids, cache=None, conv_mask=None, **kwargs):
        source = hidden_states.device
        target = layer.key_proj.weight.device
        if conv_mask is not None:
            conv_mask = conv_mask.to(target)
        embedded = original(hidden_states.to(target), input_ids.to(target), cache=cache,
                            conv_mask=conv_mask, **send_to_device(kwargs, target, skip_keys=_CACHE_KEYS))
        return embedded.to(source)

    return forward


def aligned_decoder_forward(layer):
    original = layer.forward

    @wraps(original)
    def forward(hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                ple_input_ids=None, **kwargs):
        target = torch.device(layer.attn_hyper_connection.hc_norm.weight.device)
        # Some CUDA kernels also consult the current device when launching.
        with torch.cuda.device(target) if target.type == "cuda" else nullcontext():
            return original(
                hidden_states.to(target),
                send_to_device(position_embeddings, target),
                attention_mask=send_to_device(attention_mask, target),
                conv_mask=send_to_device(conv_mask, target),
                cache=cache,
                ple_input_ids=send_to_device(ple_input_ids, target),
                **send_to_device(kwargs, target, skip_keys=_CACHE_KEYS),
            )

    return forward


def aligned_residual_forward(layer):
    original = layer.forward

    @wraps(original)
    def forward(hyper_input):
        target = layer.hc_norm.weight.device
        return send_to_device(original(hyper_input.to(target)), hyper_input.device)

    return forward


def aligned_norm_forward(layer):
    original = layer.forward

    @wraps(original)
    def forward(x):
        return original(x.to(layer.weight.device)).to(x.device)

    return forward


def check_decoder_placement(layer):
    target = layer.attn_hyper_connection.hc_norm.weight.device
    for name, parameter in layer.named_parameters():
        if name != _NGRAM_TABLE and parameter.device != target:
            raise RuntimeError(f"Qwen4 decoder parameter {name} is on {parameter.device}, expected {target}.")


def install_qwen4_ngram_alignment(model):
    """Wrap the forward of every layer kind that can receive inputs from another GPU; returns the number of
    n-gram embeddings found."""
    wrappers = {
        "Qwen4MoeTextDecoderLayer": aligned_decoder_forward,
        "Qwen4MoeTextGatedResidual": aligned_residual_forward,
        "Qwen4MoeTextNGramEmbedding": aligned_forward,
        "Qwen4MoeTextPLELayer": aligned_ple_forward,
        "Qwen4MoeTextRMSNorm": aligned_norm_forward,
    }
    ngram_count = 0
    for layer in model.modules():
        name = type(layer).__name__
        if name not in wrappers:
            continue
        if name == "Qwen4MoeTextNGramEmbedding":
            ngram_count += 1
        if name == "Qwen4MoeTextDecoderLayer":
            check_decoder_placement(layer)
        if not getattr(layer, "_aligned_to_layer_device", False):
            layer.forward = wrappers[name](layer)
            layer._aligned_to_layer_device = True
    if not ngram_count:
        raise RuntimeError("No Qwen4 n-gram embedding module was found.")
    return ngram_count
