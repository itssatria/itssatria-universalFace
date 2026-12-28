"""
Face Reader Module - itssatria-universalFace
Handles local face detection, reference cropping, and embedding extraction using InsightFace
"""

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

            # Standard InsightFace layout: <root>/models/<name>/
            models_root = Path(__file__).parent / "models" / "insightface"

            _face_app = insightface.app.FaceAnalysis(
                name='buffalo_l',
                root=str(models_root),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )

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
    if image_tensor.dim() == 4:
        image_tensor = image_tensor[0]

    image_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)
    image_bgr = image_np[:, :, ::-1].copy()

    return image_bgr


def _face_area(face):
    x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _largest_face(faces):
    return max(faces, key=_face_area)


def _square_crop(image, center_x, center_y, side):
    """Crop a square region from a [H, W, C] tensor, clamped to image bounds."""
    height, width = image.shape[0], image.shape[1]
    side = int(round(side))
    side = max(1, min(side, height, width))

    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    left = max(0, min(left, width - side))
    top = max(0, min(top, height - side))

    return image[top:top + side, left:left + side, :]


def _resize_square(image_crop, reference_size):
    resized = image_crop.unsqueeze(0).permute(0, 3, 1, 2).float()
    resized = torch.nn.functional.interpolate(
        resized,
        size=(reference_size, reference_size),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    return resized.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


def prepare_reference_image(image_tensor, use_face_crop=True, crop_margin=0.6, reference_size=1024):
    """
    Prepare a single reference image for VAE conditioning.

    Args:
        image_tensor: PyTorch tensor [B, H, W, C] in range [0.0, 1.0]
        use_face_crop: detect the largest face and crop around it
        crop_margin: extra margin around the face box, as a fraction of its size
        reference_size: output square size in pixels, must be divisible by 16

    Returns:
        PyTorch tensor [1, reference_size, reference_size, 3] on CPU
    """
    if reference_size < 256 or reference_size > 2048 or reference_size % 16 != 0:
        raise ValueError("[itssatria-universalFace] reference_size must be between 256 and 2048 and divisible by 16")

    image = image_tensor.detach().float().cpu()
    if image.dim() == 4:
        if image.shape[0] < 1:
            raise ValueError("[itssatria-universalFace] reference_image batch is empty")
        image = image[0]
    elif image.dim() != 3:
        raise ValueError("[itssatria-universalFace] reference_image must be [B, H, W, C] or [H, W, C]")

    if image.shape[-1] == 1:
        image = image.repeat(1, 1, 3)
    elif image.shape[-1] > 3:
        image = image[..., :3]

    height, width = image.shape[0], image.shape[1]

    if use_face_crop:
        image_bgr = prepare_image_for_insightface(image.unsqueeze(0))
        faces = get_face_app().get(image_bgr)
        if not faces:
            raise ValueError(
                "[itssatria-universalFace] No face detected in reference image. "
                "Use a clear photo with a visible face or disable use_face_crop."
            )

        face = _largest_face(faces)
        x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        side = max(x2 - x1, y2 - y1) * (1.0 + max(0.0, float(crop_margin)))
        crop = _square_crop(image, center_x, center_y, side)
    else:
        crop = _square_crop(image, width / 2.0, height / 2.0, float(min(height, width)))

    return _resize_square(crop, reference_size)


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
    image_np = prepare_image_for_insightface(image_tensor)

    face_app = get_face_app()

    faces = face_app.get(image_np)

    if not faces or len(faces) == 0:
        raise ValueError(
            "[itssatria-universalFace] No face detected in reference image. "
            "Please upload a clear photo with a visible face."
        )

    face = _largest_face(faces)
    embedding = face.embedding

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
