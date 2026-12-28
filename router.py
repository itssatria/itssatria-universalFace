"""
Router Module - itssatria-universalFace
Detects the diffusion model architecture and builds reference conditioning.

Current support:
- FLUX2 (Flux.2 Klein): native reference-latent conditioning
- Z_IMAGE: detected but not implemented yet
"""


def detect_model_architecture(model):
    """
    Detect the architecture of a ComfyUI model or model patcher

    Args:
        model: ComfyUI MODEL (ModelPatcher) or BaseModel object

    Returns:
        str: Architecture label: "FLUX2", "Z_IMAGE", "FLUX_UNKNOWN", or "UNKNOWN"
    """
    base = getattr(model, "model", model)
    model_config = getattr(base, "model_config", None)
    unet_config = getattr(model_config, "unet_config", None) or {}

    image_model = unet_config.get("image_model")
    if image_model == "flux2":
        return "FLUX2"
    if image_model in ("lumina2", "zimage_pixel", "ming_image"):
        return "Z_IMAGE"

    diffusion_model = getattr(base, "diffusion_model", None)
    if diffusion_model is None:
        diffusion_model = getattr(base, "model", None)

    class_name = type(diffusion_model).__name__.lower() if diffusion_model is not None else ""
    module_name = type(diffusion_model).__module__.lower() if diffusion_model is not None else ""
    combined = f"{module_name}.{class_name}"

    if "lumina" in combined or "zimage" in combined or "z_image" in combined:
        return "Z_IMAGE"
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


def build_reference_conditioning(model, clip, vae, prompt, reference_image):
    """
    Build identity-aware conditioning for the detected architecture.

    Args:
        model: ComfyUI MODEL object (used for architecture detection and passed through)
        clip: ComfyUI CLIP object
        vae: ComfyUI VAE object
        prompt: generation prompt string
        reference_image: prepared reference image tensor [1, S, S, 3]

    Returns:
        list: ComfyUI CONDITIONING
    """
    architecture = detect_model_architecture(model)
    print(f"[itssatria-universalFace] Detected model architecture: {architecture}")

    if architecture == "FLUX2":
        return build_flux2_klein_conditioning(clip, vae, prompt, reference_image)

    if architecture == "Z_IMAGE":
        raise NotImplementedError(
            "[itssatria-universalFace] Z-Image reference conditioning is planned next "
            "but is not implemented in this build. Only Flux2 Klein is supported."
        )

    raise ValueError(
        f"[itssatria-universalFace] Unsupported model architecture '{architecture}'. "
        "This build supports Flux2 Klein models with image_model 'flux2'."
    )
