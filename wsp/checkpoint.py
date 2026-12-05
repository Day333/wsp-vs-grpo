"""The base checkpoint's tensors as stored on disk: one model.safetensors, or shards listed in an index.

Edits use the stored tensor names. A multimodal checkpoint (e.g. Qwen3.5) keeps its language model under
`model.language_model.` next to tensors a text-only model does not use (vision encoder, MTP head); loaded as
a causal LM, the language-model parameters are named `model.<rest>`.
"""

import json
import struct
from pathlib import Path

LANGUAGE_PREFIX = "model.language_model."
DTYPE_NAMES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def weight_files(model_dir):
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return [model_dir / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return [model_dir / "model.safetensors"]


def stored_tensors(model_dir):
    """{name: (dtype, shape)} for every stored tensor, from the safetensors headers alone."""
    found = {}
    for path in weight_files(model_dir):
        with open(path, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        header.pop("__metadata__", None)
        found.update({name: (value["dtype"], tuple(value["shape"])) for name, value in header.items()})
    return found


def load_tensors(model_dir):
    from safetensors.torch import load_file
    tensors = {}
    for path in weight_files(model_dir):
        tensors.update(load_file(str(path)))
    return tensors


def language_model_names(names):
    """The stored tensors a text-only model uses: those under model.language_model. if there are any, else all."""
    names = list(names)
    if any(name.startswith(LANGUAGE_PREFIX) for name in names):
        return [name for name in names if name.startswith(LANGUAGE_PREFIX)]
    return names


def parameter_name(name, parameters):
    """Name of the loaded text model's parameter that holds stored tensor `name`, or None."""
    if name in parameters:
        return name
    if name.startswith(LANGUAGE_PREFIX) and "model." + name[len(LANGUAGE_PREFIX):] in parameters:
        return "model." + name[len(LANGUAGE_PREFIX):]
    return None
