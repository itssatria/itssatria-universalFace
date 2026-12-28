# itssatria-universalFace

Face identity reference conditioning for ComfyUI.

**Status: Flux2 Klein path implemented, Z-Image planned next.** The node crops the reference face and attaches it to Flux2 Klein conditioning as a native `reference_latents` entry. It does not train or inject a separate face embedding adapter. Identity quality depends on Flux2 Klein's reference conditioning. The Flux2 path has been written against the ComfyUI Flux2 implementation but has not been run end to end in this repository yet.

[Status](#status) | [Installation](#installation) | [Usage](#usage) | [Architecture](#architecture) | [Troubleshooting](#troubleshooting)

## Status

Implemented for Flux2 Klein:

- Detects the largest face in `reference_image` with InsightFace and crops a square around it.
- Resizes the crop to `reference_size` (1024 pixels by default).
- Encodes the crop with the supplied `vae`.
- Tokenizes and encodes `prompt` with the supplied `clip`.
- Appends the encoded crop to the conditioning as `reference_latents`.
- Returns the original `model` and the updated `conditioning`.

Not implemented yet:

- Z-Image reference conditioning. The router detects Z-Image models and raises a clear `NotImplementedError`.
- Attention-layer face embedding injection. The old PuLID placeholder path has been removed.
- Model auto-download. Place InsightFace files manually as described below.

## Installation

1. Copy or clone this folder into `ComfyUI/custom_nodes/`.
2. Install the Python dependencies:

   ```bash
   cd ComfyUI/custom_nodes/
   pip install -r itssatria-universalFace/requirements.txt
   ```

3. Place the InsightFace `buffalo_l` files manually. Auto-download is not implemented.

   ```text
   itssatria-universalFace/models/insightface/models/buffalo_l/
   ```

   Required files in that folder:

   ```text
   det_10g.onnx
   w600k_r50.onnx
   ```

   Get them from the upstream InsightFace project.

4. Restart ComfyUI.

## Usage

Add the node `itssatria - Universal Face (Flux2 Klein Reference)` from the `itssatria/Face` category.

Required inputs:

| Input | Type | Notes |
| --- | --- | --- |
| `reference_image` | `IMAGE` | Reference photo containing one face. The first image in the batch is used. |
| `prompt` | `STRING` | Generation prompt. |
| `model` | `MODEL` | Flux2 Klein model. Used for architecture detection and passed through unchanged. |
| `clip` | `CLIP` | Flux2 Klein text encoder. |
| `vae` | `VAE` | Flux2 VAE used to encode the face crop. |

Optional inputs:

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `use_face_crop` | `BOOLEAN` | `True` | Detect and crop the largest face. Disable for a pre-cropped reference image. |
| `crop_margin` | `FLOAT` | `0.6` | Extra margin around the face box as a fraction of its size. |
| `reference_size` | `INT` | `1024` | Square reference size in pixels. Must be divisible by 16. |

Outputs:

- `model`: the input model, unchanged. It is passed through so the node can sit inline between the model loader and the sampler.
- `conditioning`: the encoded prompt with `reference_latents` appended.

Wire the `conditioning` output to the positive conditioning input of the sampler. Use a separate `CLIPTextEncode` node for any negative conditioning.

## Architecture

| File | Responsibility |
| --- | --- |
| `__init__.py` | Registers the node and creates the local InsightFace model folder. |
| `nodes.py` | Defines `UniversalFacePromptNode` and its inputs and outputs. |
| `face_reader.py` | Loads InsightFace `buffalo_l`, detects faces, crops the reference image, and keeps the embedding helpers. |
| `router.py` | Detects the model architecture and builds Flux2 Klein reference conditioning. |

Architecture detection reads `model.model.model_config.unet_config["image_model"]`. Flux2 Klein reports `flux2`. Z-Image reports `lumina2`, `zimage_pixel`, or `ming_image`.

## Troubleshooting

- `No face detected in reference image. Use a clear photo with a visible face or disable use_face_crop.`

  Use a clear photo with a visible face, or enable a pre-cropped input with `use_face_crop` turned off.

- `Failed to initialize InsightFace`

  Check that `insightface` and its dependencies installed, and that `models/insightface/models/buffalo_l/` contains `det_10g.onnx` and `w600k_r50.onnx`.

- `Z-Image reference conditioning is planned next but is not implemented in this build.`

  Only Flux2 Klein is supported in this build.

- `Unsupported model architecture '...'`

  Load a Flux2 Klein checkpoint. Flux1 and other architectures are not supported by this build.
