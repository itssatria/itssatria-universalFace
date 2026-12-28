"""
itssatria-universalFace
Prototype ComfyUI node for extracting a face embedding and attaching it to a model.

Current status: the node extracts an InsightFace embedding and attaches it to the
model as `_face_embedding`. Attention-layer identity injection is not implemented yet.
"""

import os
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from .nodes import UniversalFacePromptNode

# Node mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "UniversalFacePromptNode": UniversalFacePromptNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalFacePromptNode": "itssatria - Universal Face (Prototype)"
}


def setup_model_dirs():
    """Create local model folders. Model files must be placed manually."""
    models_dir = Path(__file__).parent / "models"
    insightface_dir = models_dir / "insightface" / "buffalo_l"
    pulid_dir = models_dir / "pulid"

    insightface_dir.mkdir(parents=True, exist_ok=True)
    pulid_dir.mkdir(parents=True, exist_ok=True)

    expected = [
        insightface_dir / "det_10g.onnx",
        insightface_dir / "w600k_r50.onnx",
        pulid_dir / "pulid_flux_v0.9.0.safetensors",
        pulid_dir / "pulid_sdxl_v0.9.0.safetensors",
    ]
    missing = [path for path in expected if not path.exists()]
    if missing:
        print(
            "[itssatria-universalFace] Prototype build: model auto-download is not "
            "implemented. Place model files under models/ manually. Missing: "
            + ", ".join(str(path.relative_to(models_dir)) for path in missing)
        )


# Run setup on import
try:
    setup_model_dirs()
except Exception as e:
    print(f"[itssatria-universalFace] Model setup warning: {e}")

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
