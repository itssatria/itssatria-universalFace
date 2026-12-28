"""
Router Module - itssatria-universalFace
Detects model architecture and routes the face embedding to the prototype adapter
"""

import os
import torch
from pathlib import Path

# Global cache for adapter models
_adapter_cache = {}


def detect_model_architecture(model):
    """
    Detect the architecture type of the loaded model
    
    Args:
        model: ComfyUI MODEL object
    
    Returns:
        str: Architecture type ("FLUX", "TRANSFORMER", "SDXL", "SD15", "UNKNOWN")
    """
    # Check model type based on common attributes
    model_type = "UNKNOWN"
    
    try:
        # Check for Flux models
        if hasattr(model, 'model') and hasattr(model.model, 'diffusion_model'):
            diff_model = model.model.diffusion_model
            
            # Flux uses dual_stream or has specific attributes
            if hasattr(diff_model, 'double_blocks') or hasattr(diff_model, 'single_blocks'):
                model_type = "FLUX"
            elif hasattr(diff_model, 'transformer_blocks'):
                # Check if it's a transformer-based model (SD3, Qwen, Z-Image)
                model_type = "TRANSFORMER"
        
        # Check for SDXL
        if hasattr(model, 'model') and hasattr(model.model, 'model_config'):
            config = model.model.model_config
            if hasattr(config, 'unet_config'):
                unet_config = config.unet_config
                if hasattr(unet_config, 'kwargs'):
                    # SDXL typically has specific channel counts
                    if unet_config.kwargs.get('use_linear_projection', False):
                        model_type = "SDXL"
                    else:
                        model_type = "SD15"
        
        # Fallback: Check model name/path if available
        if model_type == "UNKNOWN" and hasattr(model, 'model'):
            model_str = str(type(model.model)).lower()
            if 'flux' in model_str:
                model_type = "FLUX"
            elif 'sd3' in model_str or 'qwen' in model_str or 'z_image' in model_str:
                model_type = "TRANSFORMER"
            elif 'sdxl' in model_str:
                model_type = "SDXL"
            elif 'sd15' in model_str or 'sd_15' in model_str:
                model_type = "SD15"
    
    except Exception as e:
        print(f"[itssatria-universalFace] Warning: Could not detect model architecture: {e}")
        model_type = "UNKNOWN"
    
    return model_type


def load_pulid_model(model_type):
    """
    Load PuLID adapter model based on architecture
    
    Args:
        model_type: str, architecture type
    
    Returns:
        Loaded PuLID model or None
    """
    cache_key = f"pulid_{model_type.lower()}"
    
    if cache_key in _adapter_cache:
        return _adapter_cache[cache_key]
    
    models_dir = Path(__file__).parent / "models" / "pulid"
    
    # Determine which model file to load
    if model_type == "FLUX":
        model_file = models_dir / "pulid_flux_v0.9.0.safetensors"
    elif model_type in ["TRANSFORMER", "SDXL", "SD15"]:
        model_file = models_dir / "pulid_sdxl_v0.9.0.safetensors"
    else:
        print(f"[itssatria-universalFace] Warning: No PuLID model available for {model_type}")
        return None
    
    if not model_file.exists():
        print(f"[itssatria-universalFace] Warning: PuLID model not found at {model_file}")
        print(f"[itssatria-universalFace] Please download the model manually")
        return None
    
    try:
        # Load the model using safetensors
        from safetensors.torch import load_file
        pulid_model = load_file(str(model_file))
        
        # Cache the model
        _adapter_cache[cache_key] = pulid_model
        
        return pulid_model
    
    except Exception as e:
        print(f"[itssatria-universalFace] Error loading PuLID model: {e}")
        return None


def apply_pulid_flux(model, clip, face_embedding, identity_weight):
    """
    Prototype adapter for Flux models
    
    This placeholder stores the scaled face embedding on the model as
    `_face_embedding`. It does not inject anything into attention layers.
    
    Args:
        model: ComfyUI MODEL object
        clip: ComfyUI CLIP object
        face_embedding: numpy array, 512-dimensional face embedding
        identity_weight: float, scaling applied to the face embedding
    
    Returns:
        tuple: (modified_model, modified_conditioning)
    """
    import copy
    
    # Load PuLID model
    pulid_model = load_pulid_model("FLUX")
    
    if pulid_model is None:
        print("[itssatria-universalFace] Warning: PuLID-Flux not available, returning unmodified model")
        # Return original model and encode prompt normally
        conditioning = [[clip.encode(prompt), {}]] if hasattr(clip, 'encode') else None
        return model, conditioning
    
    # Create a copy of the model to avoid modifying the original
    modified_model = copy.deepcopy(model)
    
    # Convert face embedding to tensor
    face_embedding_tensor = torch.from_numpy(face_embedding).float()
    
    # Scale by identity weight
    face_embedding_tensor = face_embedding_tensor * identity_weight
    
    # Move to correct device and dtype
    device = model.model.diffusion_model.device if hasattr(model.model, 'diffusion_model') else 'cpu'
    dtype = model.model.diffusion_model.dtype if hasattr(model.model, 'diffusion_model') else torch.float16
    
    face_embedding_tensor = face_embedding_tensor.to(device=device, dtype=dtype)
    
    # Prototype only: store the embedding on the model for inspection
    # Attention injection is not implemented yet
    if not hasattr(modified_model, '_face_embedding'):
        modified_model._face_embedding = face_embedding_tensor
    
    # Encode prompt
    conditioning = None
    if hasattr(clip, 'encode'):
        # This is a simplified encoding - actual implementation would be more complex
        conditioning = [[clip.encode(""), {}]]
    
    return modified_model, conditioning


def apply_pulid_transformer(model, clip, face_embedding, identity_weight):
    """
    Prototype adapter for Transformer models (SD3, Qwen, Z-Image)
    """
    # Delegates to the same prototype path as Flux
    return apply_pulid_flux(model, clip, face_embedding, identity_weight)


def apply_instantid_or_pulid_sdxl(model, clip, face_embedding, identity_weight):
    """
    Prototype adapter for SDXL/SD15 models
    """
    # Delegates to the same prototype path as Flux
    return apply_pulid_flux(model, clip, face_embedding, identity_weight)


def route_and_inject(model, clip, face_embedding, identity_weight, prompt=""):
    """
    Main routing function - detects architecture and runs the prototype adapter
    
    Args:
        model: ComfyUI MODEL object
        clip: ComfyUI CLIP object
        face_embedding: numpy array, 512-dimensional face embedding
        identity_weight: float, scaling applied to the face embedding
        prompt: str, text prompt (currently unused by the prototype adapter)
    
    Returns:
        tuple: (modified_model, modified_conditioning)
    """
    # Detect model architecture
    model_type = detect_model_architecture(model)
    
    print(f"[itssatria-universalFace] Detected model architecture: {model_type}")
    
    # Route to the matching prototype adapter
    if model_type == "FLUX":
        return apply_pulid_flux(model, clip, face_embedding, identity_weight)
    
    elif model_type in ["TRANSFORMER", "SD3", "QWEN", "Z_IMAGE"]:
        return apply_pulid_transformer(model, clip, face_embedding, identity_weight)
    
    elif model_type in ["SDXL", "SD15"]:
        return apply_instantid_or_pulid_sdxl(model, clip, face_embedding, identity_weight)
    
    else:
        print(f"[itssatria-universalFace] Warning: Unknown model type '{model_type}', using default prototype adapter")
        return apply_pulid_flux(model, clip, face_embedding, identity_weight)