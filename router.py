"""
Router Module - itssatria-universalFace
Detects the diffusion model architecture and builds reference conditioning.

Supported:
- FLUX2 (Flux.2 Klein): native reference-latent conditioning
- Z_IMAGE (Z-Image): reference conditioning matching ComfyUI TextEncodeZImageOmni

Detected but rejected:
- LUMINA2: original Lumina 2, which uses a different text encoder and model config
- ZIMAGE_PIXEL: pixel-space Z-Image, which has no VAE latent path
- MING_IMAGE: Ming-Image, which uses ref_frames instead of reference_latents
"""

ZIMAGE_REFERENCE_PROMPT_TEMPLATE = "<|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n<|vision_start|>"
ZIMAGE_REFERENCE_EXTRA_PROMPTS = [
    "<|im_start|>user\n<|vision_start|>",
    "<|vision_end|><|im_end|>",
]


def detect_model_architecture(model):
    """
    Detect the architecture of a ComfyUI model or model patcher

    Args:
        model: ComfyUI MODEL (ModelPatcher) or BaseModel object

    Returns:
        str: Architecture label. Supported labels are "FLUX2" and "Z_IMAGE".
        Other labels are "LUMINA2", "ZIMAGE_PIXEL", "MING_IMAGE", "FLUX_UNKNOWN",
        or "UNKNOWN".
    """
    base = getattr(model, "model", model)
    model_config = getattr(base, "model_config", None)
    unet_config = getattr(model_config, "unet_config", None) or {}

    image_model = unet_config.get("image_model")
    if image_model == "flux2":
        return "FLUX2"
    if image_model == "lumina2":
        if unet_config.get("z_image_modulation") or unet_config.get("dim") == 3840:
            return "Z_IMAGE"
        return "LUMINA2"
    if image_model == "zimage_pixel":
        return "ZIMAGE_PIXEL"
    if image_model == "ming_image":
        return "MING_IMAGE"

    diffusion_model = getattr(base, "diffusion_model", None)
    if diffusion_model is None:
        diffusion_model = getattr(base, "model", None)

    class_name = type(diffusion_model).__name__.lower() if diffusion_model is not None else ""
    module_name = type(diffusion_model).__module__.lower() if diffusion_model is not None else ""
    combined = f"{module_name}.{class_name}"

    if "pixelspace" in class_name:
        return "ZIMAGE_PIXEL"
    if "mingimage" in class_name:
        return "MING_IMAGE"
    if "lumina" in combined or "zimage" in combined or "z_image" in combined:
        has_omni_features = (
            getattr(diffusion_model, "siglip_embedder", None) is not None
            or getattr(diffusion_model, "pad_tokens_multiple", None) is not None
        )
        return "Z_IMAGE" if has_omni_features else "LUMINA2"
    if "flux" in combined:
        return "FLUX_UNKNOWN"

    return "UNKNOWN"


def _append_conditioning_values(conditioning, values):
    """Return a copy of a ComfyUI conditioning list with values appended to each entry."""
    out = []
    for cond_tensor, cond_dict in conditioning:
        updated = cond_dict.copy()
        for key, value in values.items():
            existing = updated.get(key)
            if existing is not None:
                value = existing + value
            updated[key] = value
        out.append([cond_tensor, updated])
    return out


def _encode_reference_latent(vae, reference_image):
    encoded = vae.encode(reference_image)
    if isinstance(encoded, dict):
        encoded = encoded.get("samples")
    if encoded is None:
        raise RuntimeError("[itssatria-universalFace] VAE encode returned no latent samples")
    return encoded


def build_flux2_klein_conditioning(clip, vae, prompt, reference_image):
    """Build Flux2 Klein conditioning with the cropped face as a native reference latent."""
    reference_latent = _encode_reference_latent(vae, reference_image)

    tokens = clip.tokenize(prompt)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if not conditioning:
        raise RuntimeError("[itssatria-universalFace] CLIP returned empty conditioning")

    return _append_conditioning_values(
        conditioning,
        {"reference_latents": [reference_latent]},
    )


def build_zimage_conditioning(clip, vae, prompt, reference_image, clip_vision=None):
    """
    Build Z-Image conditioning with the cropped face as a reference image.

    Mirrors ComfyUI's TextEncodeZImageOmni path for a single reference image:
    reference_latents, reference_latents_text_embeds, and optional
    clip_vision_outputs from a SigLIP vision encoder.
    """
    reference_latent = _encode_reference_latent(vae, reference_image)

    tokens = clip.tokenize(prompt, llama_template=ZIMAGE_REFERENCE_PROMPT_TEMPLATE)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if not conditioning:
        raise RuntimeError("[itssatria-universalFace] CLIP returned empty conditioning")

    extra_text_embeds = []
    for extra_prompt in ZIMAGE_REFERENCE_EXTRA_PROMPTS:
        extra_tokens = clip.tokenize(extra_prompt, llama_template="{}")
        extra_conditioning = clip.encode_from_tokens_scheduled(extra_tokens)
        if not extra_conditioning:
            raise RuntimeError("[itssatria-universalFace] CLIP returned empty reference text conditioning")
        extra_text_embeds.append(extra_conditioning[0][0])

    values = {
        "reference_latents": [reference_latent],
        "reference_latents_text_embeds": extra_text_embeds,
    }

    if clip_vision is not None:
        values["clip_vision_outputs"] = [clip_vision.encode_image(reference_image)]

    return _append_conditioning_values(conditioning, values)


def build_reference_conditioning(model, clip, vae, prompt, reference_image, clip_vision=None):
    """
    Build identity-aware conditioning for the detected architecture.

    Args:
        model: ComfyUI MODEL object (used for architecture detection and passed through)
        clip: ComfyUI CLIP object
        vae: ComfyUI VAE object
        prompt: generation prompt string
        reference_image: prepared reference image tensor [1, S, S, 3]
        clip_vision: optional ComfyUI CLIP_VISION object for Z-Image Omni features

    Returns:
        list: ComfyUI CONDITIONING
    """
    architecture = detect_model_architecture(model)
    print(f"[itssatria-universalFace] Detected model architecture: {architecture}")

    if architecture == "FLUX2":
        return build_flux2_klein_conditioning(clip, vae, prompt, reference_image)

    if architecture == "Z_IMAGE":
        return build_zimage_conditioning(
            clip=clip,
            vae=vae,
            prompt=prompt,
            reference_image=reference_image,
            clip_vision=clip_vision,
        )

    if architecture == "ZIMAGE_PIXEL":
        raise ValueError(
            "[itssatria-universalFace] Pixel-space Z-Image variants have no VAE latent path "
            "and are not supported. Use the latent Z-Image model with image_model 'lumina2'."
        )

    if architecture == "LUMINA2":
        raise ValueError(
            "[itssatria-universalFace] Original Lumina 2 models are not Z-Image and are not "
            "supported. Use a Z-Image model with z_image_modulation and image_model 'lumina2'."
        )

    if architecture == "MING_IMAGE":
        raise ValueError(
            "[itssatria-universalFace] Ming-Image models are not supported. "
            "Use Flux2 Klein or Z-Image."
        )

    raise ValueError(
        f"[itssatria-universalFace] Unsupported model architecture '{architecture}'. "
        "Supported: Flux2 Klein (image_model 'flux2') and Z-Image (image_model 'lumina2')."
    )
