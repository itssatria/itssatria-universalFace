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

if "universal_face" not in sys.modules:
    package = types.ModuleType("universal_face")
    package.__path__ = [str(ROOT)]
    sys.modules["universal_face"] = package

from universal_face import face_reader, nodes, router  # noqa: E402, F401
