"""Launcher for MuseTalk's scripts.inference with Blackwell/torch-2.7 shims.

Placed at the MuseTalk repo root. It applies one compatibility shim before
handing off to the stock inference script:

  * torch>=2.6 flipped ``torch.load`` to ``weights_only=True`` by default, which
    breaks loading MuseTalk's UNet / S3FD / BiSeNet / resnet checkpoints. We
    restore the old behaviour globally instead of editing every call site.

All real CLI args are forwarded untouched to ``scripts.inference``.
"""
import functools
import runpy

import torch

_orig_load = torch.load


@functools.wraps(_orig_load)
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)


torch.load = _patched_load

# argv[1:] (the inference flags) flow straight through to the stock parser.
runpy.run_module("scripts.inference", run_name="__main__")
