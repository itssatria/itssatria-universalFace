"""
itssatria-universalFace
Face identity reference conditioning for ComfyUI.

Current status: Flux2 Klein is supported through native reference-latent
conditioning. Z-Image is supported through reference conditioning matching
ComfyUI's TextEncodeZImageOmni path.
"""

import os
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from .nodes import UniversalFacePromptNode

NODE_CLASS_MAPPINGS = {
    "UniversalFacePromptNode": UniversalFacePromptNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalFacePromptNode": "itssatria - Universal Face (Flux2 / Z-Image Reference)"
}


def setup_model_dirs():
    """Create the local InsightFace model folder. Model files must be placed manually."""
    insightface_dir = Path(__file__).parent / "models" / "insightface" / "models" / "buffalo_l"
    insightface_dir.mkdir(parents=True, exist_ok=True)

    expected = [
        insightface_dir / "det_10g.onnx",
        insightface_dir / "w600k_r50.onnx",
    ]
    missing = [path for path in expected if not path.exists()]
    if missing:
        print(
            "[itssatria-universalFace] Model auto-download is not implemented. "
            "Place InsightFace buffalo_l files under models/insightface/models/buffalo_l/. Missing: "
            + ", ".join(path.name for path in missing)
        )


# Run setup on import
try:
    setup_model_dirs()
except Exception as e:
    print(f"[itssatria-universalFace] Model setup warning: {e}")

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
