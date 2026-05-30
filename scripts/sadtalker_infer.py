#!/usr/bin/env python
"""Launcher for SadTalker (R4) — run by the ISOLATED sadtalker venv interpreter.

We drive SadTalker's stock ``inference.py`` WITHOUT editing its source. This
launcher only installs two compatibility shims that SadTalker (pinned to a 2023
dep set) needs on our torch 2.7 / torchvision 0.22 stack, then forwards all CLI
args to ``inference.py`` via runpy:

  1. ``torch.load`` defaults to ``weights_only=True`` on torch >= 2.6, which breaks
     SadTalker's pickled ``mapping_*.pth.tar`` loads. We restore the pre-2.6
     default (``weights_only=False``) for calls that don't specify it. The model
     weights are our own pinned, gated download — not untrusted input.
  2. ``basicsr`` imports ``torchvision.transforms.functional_tensor`` (removed in
     torchvision >= 0.17). We alias it to ``functional`` in sys.modules before any
     import, exactly like app/pipeline/upscale.py does for GFPGAN.

The SadTalkerEngine shells out to ``/opt/sadtalker-venv/bin/python this_script
<inference.py args...>`` and locates the produced mp4 in --result_dir, so this
launcher needs no special output handling.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path(os.environ.get("SADTALKER_REPO", "/opt/SadTalker"))


def _install_shims() -> None:
    import torch

    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        # Restore pre-2.6 behaviour only when the caller didn't decide for itself.
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load

    import torchvision.transforms.functional as _tvF

    sys.modules.setdefault("torchvision.transforms.functional_tensor", _tvF)

    # SadTalker (2023) still uses bare ``np.float`` / ``np.int`` aliases (e.g.
    # src/face3d/util/my_awing_arch.py); these were removed in numpy >= 1.24 and
    # the system pin is 1.26.4. Re-add them as float/int rather than patching
    # source. Defensive for the other commonly-removed aliases too.
    import numpy as _np

    for _name, _builtin in (("float", float), ("int", int),
                            ("bool", bool), ("complex", complex),
                            ("object", object), ("str", str)):
        if not hasattr(_np, _name):
            setattr(_np, _name, _builtin)


def main() -> int:
    inference = REPO / "inference.py"
    if not inference.exists():
        print(f"ERROR: SadTalker inference.py not found at {inference}", file=sys.stderr)
        return 2

    _install_shims()

    # SadTalker uses relative paths (./checkpoints) and derives its config dir from
    # sys.argv[0]; run from the repo with an absolute argv[0] so both resolve.
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    sys.argv = [str(inference), *sys.argv[1:]]

    try:
        runpy.run_path(str(inference), run_name="__main__")
    except SystemExit as exc:  # inference.py may call sys.exit()
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
