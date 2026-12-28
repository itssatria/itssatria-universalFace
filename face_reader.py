"""
Face Reader Module - itssatria-universalFace
Handles local face detection and embedding extraction using InsightFace
"""

import os
import numpy as np
import torch
from pathlib import Path

# Global cache for InsightFace model
_face_app = None

def get_face_app():
    """Get or create InsightFace FaceAnalysis instance (singleton pattern)"""
    global _face_app
    
    if _face_app is None:
        try:
            import insightface
            
            # Path to InsightFace models
            models_dir = Path(__file__).parent / "models" / "insightface"
            
            # Initialize FaceAnalysis
            _face_app = insightface.app.FaceAnalysis(
                name='buffalo_l',
                root=str(models_dir),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            
            # Prepare the model
            _face_app.prepare(ctx_id=0, det_size=(640, 640))
            
        except Exception as e:
            raise RuntimeError(f"[itssatria-universalFace] Failed to initialize InsightFace: {e}")
    
    return _face_app


def prepare_image_for_insightface(image_tensor):
    """
    Convert ComfyUI IMAGE tensor to numpy array for InsightFace
    
    Args:
        image_tensor: PyTorch tensor [B, H, W, C] in range [0.0, 1.0]
    
    Returns:
        numpy array in BGR format, uint8, [H, W, 3]
    """
    # Remove batch dimension if present
    if image_tensor.dim() == 4:
        image_tensor = image_tensor[0]
    
    # Convert from [0,1] float to [0,255] uint8
    image_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)
    
    # Convert from RGB to BGR (InsightFace expects BGR)
    image_bgr = image_np[:, :, ::-1].copy()
    
    return image_bgr


def extract_face_embedding(image_tensor):
    """
    Extract face embedding from image tensor
    
    Args:
        image_tensor: PyTorch tensor [B, H, W, C] in range [0.0, 1.0]
    
    Returns:
        numpy array: 512-dimensional face embedding vector
    
    Raises:
        ValueError: If no face is detected in the image
    """
    # Convert tensor to numpy array
    image_np = prepare_image_for_insightface(image_tensor)
    
    # Get FaceAnalysis instance
    face_app = get_face_app()
    
    # Detect faces
    faces = face_app.get(image_np)
    
    if not faces or len(faces) == 0:
        raise ValueError("[itssatria-universalFace] No face detected in reference image. Please upload a clear photo with a visible face.")
    
    # Return embedding of the largest face (first face is typically the largest)
    embedding = faces[0].embedding
    
    return embedding


def extract_face_embedding_batch(image_tensors):
    """
    Extract face embeddings from multiple images
    
    Args:
        image_tensors: List of PyTorch tensors [B, H, W, C]
    
    Returns:
        List of numpy arrays: 512-dimensional face embedding vectors
    """
    embeddings = []
    
    for image_tensor in image_tensors:
        embedding = extract_face_embedding(image_tensor)
        embeddings.append(embedding)
    
    return embeddings