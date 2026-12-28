"""Shared import bootstrap for tests that run outside an installed ComfyUI."""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    nn.functional = functional
    torch.nn = nn
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional

if "rlxds_ultraface" not in sys.modules:
    package = types.ModuleType("rlxds_ultraface")
    package.__path__ = [str(ROOT)]
    sys.modules["rlxds_ultraface"] = package

from rlxds_ultraface import face_reader, nodes, router  # noqa: E402, F401
