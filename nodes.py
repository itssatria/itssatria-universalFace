"""
Main Node Module - RLXDS_UltraFace
Defines the RLXDS_UltraFaceNode for ComfyUI
"""

from .face_reader import prepare_reference_image
from .router import build_reference_conditioning


class RLXDS_UltraFaceNode:
    """
    ComfyUI node for face identity reference conditioning

    Supports Flux2 Klein models through native reference-latent conditioning
    and Z-Image models through the TextEncodeZImageOmni reference path.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE", {
                    "tooltip": "Reference photo of the person whose face should guide generation"
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A portrait photo, highly detailed, professional photography",
                    "tooltip": "Text prompt describing the image you want to generate"
                }),
                "model": ("MODEL", {
                    "tooltip": "Flux2 Klein or Z-Image model (used to detect architecture and passed through)"
                }),
                "clip": ("CLIP", {
                    "tooltip": "Flux2 Klein or Z-Image text encoder"
                }),
                "vae": ("VAE", {
                    "tooltip": "VAE matching the model: Flux2 VAE for Flux2 Klein, Flux VAE for Z-Image"
                }),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION", {
                    "tooltip": "Optional SigLIP CLIP vision encoder for Z-Image Omni reference features (ignored by Flux2 Klein)"
                }),
                "use_face_crop": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Detect the largest face with InsightFace and crop around it. Disable for a pre-cropped image."
                }),
                "crop_margin": ("FLOAT", {
                    "default": 0.6,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Extra margin around the detected face box as a fraction of its size"
                }),
                "reference_size": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 16,
                    "tooltip": "Square size in pixels for the reference image before VAE encoding (must be divisible by 16)"
                }),
            }
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "conditioning")
    FUNCTION = "apply_face_reference"
    CATEGORY = "RLXDS/UltraFace"
    OUTPUT_NODE = False

    def apply_face_reference(
        self,
        reference_image,
        prompt,
        model,
        clip,
        vae,
        clip_vision=None,
        use_face_crop=True,
        crop_margin=0.6,
        reference_size=1024,
    ):
        print("[RLXDS_UltraFace] Preparing face reference conditioning...")

        prepared_image = prepare_reference_image(
            reference_image,
            use_face_crop=use_face_crop,
            crop_margin=crop_margin,
            reference_size=reference_size,
        )

        conditioning = build_reference_conditioning(
            model=model,
            clip=clip,
            vae=vae,
            prompt=prompt,
            reference_image=prepared_image,
            clip_vision=clip_vision,
        )

        print("[RLXDS_UltraFace] Reference conditioning ready.")
        return (model, conditioning)


NODE_CLASS_MAPPINGS = {
    "RLXDS_UltraFaceNode": RLXDS_UltraFaceNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RLXDS_UltraFaceNode": "RLXDS_UltraFace (Flux2 / Z-Image Reference)"
}
