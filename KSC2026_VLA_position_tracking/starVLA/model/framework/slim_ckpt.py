"""Slim checkpoints: only the tensors that differ from the pretrain checkpoint (action expert, LoRA) are stored.

The frozen weights (Qwen base, V-JEPA encoder / predictor) of a post-training checkpoint are bit-identical to
VLA-JEPA-pretrain.pt, so a checkpoint can be stored as {"__vj_slim__": meta, "tensors": {...}} and expanded back to
the full state dict (same keys, same order, same tensors). The released policy checkpoints use this format;
they are expanded with the public VLA-JEPA pretrain checkpoint (${VLA_JEPA_PRETRAIN}).
"""
import collections
import os

import torch

SLIM_KEY = "__vj_slim__"


def pretrain_key(key):
    """Key of the same tensor in the pretrain checkpoint (LoRA wraps a Linear as <name>.base_layer)."""
    return key.replace(".base_layer.", ".")


def is_slim(obj):
    return isinstance(obj, dict) and SLIM_KEY in obj


def expand_slim(obj, pretrain_path=None):
    meta, tensors = obj[SLIM_KEY], obj["tensors"]
    path = pretrain_path or os.environ.get("VLA_JEPA_PRETRAIN") or meta["pretrain"]
    if os.path.getsize(path) != meta["pretrain_size"]:
        raise RuntimeError(f"slim checkpoint: {path} is not the pretrain checkpoint it was made from (size differs)")
    pre = torch.load(path, map_location="cpu", mmap=True)
    out = collections.OrderedDict()
    for k in meta["keys"]:
        out[k] = tensors[k] if k in tensors else pre[pretrain_key(k)]
    return out
