"""
Main Node Module - itssatria-universalFace
Defines the UniversalFacePromptNode for ComfyUI
"""

from .face_reader import prepare_reference_image
from .router import build_reference_conditioning


class UniversalFacePromptNode:
    """
    ComfyUI node for face identity reference conditioning

    Currently supports Flux2 Klein models through native reference-latent
    conditioning. Z-Image support is planned next.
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
                    "tooltip": "Flux2 Klein model (used to detect architecture and passed through)"
                }),
                "clip": ("CLIP", {
                    "tooltip": "Flux2 Klein text encoder"
                }),
                "vae": ("VAE", {
                    "tooltip": "Flux2 VAE used to encode the reference image"
                }),
            },
            "optional": {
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
    CATEGORY = "itssatria/Face"
    OUTPUT_NODE = False

    def apply_face_reference(
        self,
        reference_image,
        prompt,
        model,
        clip,
        vae,
        use_face_crop=True,
        crop_margin=0.6,
        reference_size=1024,
    ):
        print("[itssatria-universalFace] Preparing face reference conditional...")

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
        )

        print("[itssatria-universalFace] Reference conditioning ready.")
        return (model, conditioning)


NODE_CLASS_MAPPINGS = {
    "UniversalFacePromptNode": UniversalFacePromptNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalFacePromptNode": "itssatria - Universal Face (Flux2 Klein Reference)"
}
