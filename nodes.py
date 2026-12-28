"""
Main Node Module - itssatria-universalFace
Defines the UniversalFacePromptNode prototype for ComfyUI
"""

import torch
import numpy as np

from .face_reader import extract_face_embedding
from .router import route_and_inject


class UniversalFacePromptNode:
    """
    Main ComfyUI node for the face embedding prototype
    
    This node extracts a face embedding from a reference image and attaches it
    to the model through the current prototype adapter. Attention-layer
    identity injection is not implemented yet.
    
    Extension: itssatria-universalFace
    Author: itssatria
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        """Define input types for the node"""
        return {
            "required": {
                "reference_image": ("IMAGE", {
                    "tooltip": "Upload a clear photo of the face you want to preserve"
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A portrait photo, highly detailed, professional photography",
                    "tooltip": "Text prompt describing the image you want to generate"
                }),
                "model": ("MODEL", {
                    "tooltip": "The loaded diffusion model (Flux, SDXL, etc.)"
                }),
                "clip": ("CLIP", {
                    "tooltip": "The text encoder model"
                }),
                "identity_weight": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.0,
                    "max": 1.5,
                    "step": 0.05,
                    "tooltip": "Scaling applied to the extracted face embedding (prototype: attention injection is not implemented yet)"
                }),
            },
            "optional": {
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "blurry, low quality, distorted",
                    "tooltip": "Negative prompt to avoid unwanted features"
                }),
            }
        }
    
    # Define output types
    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "conditioning")
    
    # Define function name
    FUNCTION = "inject_face"
    
    # Define category for node menu
    CATEGORY = "itssatria/Face"
    
    # Define output node (False = not an output node)
    OUTPUT_NODE = False
    
    def inject_face(self, reference_image, prompt, model, clip, identity_weight, negative_prompt=""):
        """
        Main function that processes the face and injects identity
        
        Args:
            reference_image: PyTorch tensor [B, H, W, C], the reference face image
            prompt: str, the text prompt for generation
            model: ComfyUI MODEL object
            clip: ComfyUI CLIP object
            identity_weight: float, scaling applied to the face embedding
            negative_prompt: str, negative prompt (optional)
        
        Returns:
            tuple: (modified_model, modified_conditioning)
        """
        try:
            print("[itssatria-universalFace] Starting prototype face embedding pass...")
            
            # Step 1: Extract face embedding from reference image
            print("[itssatria-universalFace] Extracting face embedding...")
            face_embedding = extract_face_embedding(reference_image)
            print(f"[itssatria-universalFace] Face embedding shape: {face_embedding.shape}")
            
            # Step 2: Route to the prototype adapter
            print("[itssatria-universalFace] Attaching face embedding through prototype adapter...")
            modified_model, modified_conditioning = route_and_inject(
                model=model,
                clip=clip,
                face_embedding=face_embedding,
                identity_weight=identity_weight,
                prompt=prompt
            )
            
            print("[itssatria-universalFace] Prototype pass complete (attention injection is not implemented yet).")
            
            # If conditioning is None, create a basic conditioning
            if modified_conditioning is None:
                # Encode the prompt using CLIP
                if hasattr(clip, 'encode'):
                    try:
                        # Try to use CLIP's encode method
                        tokens = clip.tokenize(prompt)
                        modified_conditioning = clip.encode_from_tokens(tokens)
                    except:
                        # Fallback: create empty conditioning
                        modified_conditioning = [[torch.zeros(1, 77, 768), {}]]
                else:
                    # Create empty conditioning as fallback
                    modified_conditioning = [[torch.zeros(1, 77, 768), {}]]
            
            return (modified_model, modified_conditioning)
        
        except ValueError as e:
            # Handle face detection errors
            print(f"[itssatria-universalFace] Error: {e}")
            raise
        
        except Exception as e:
            # Handle other errors
            print(f"[itssatria-universalFace] Unexpected error: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"[itssatria-universalFace] Face embedding pass failed: {e}")


# Node class mappings (also defined in __init__.py for clarity)
NODE_CLASS_MAPPINGS = {
    "UniversalFacePromptNode": UniversalFacePromptNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalFacePromptNode": "itssatria - Universal Face (Prototype)"
}