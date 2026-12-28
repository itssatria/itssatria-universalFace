# itssatria-universalFace

Single-subject face embedding prototype for ComfyUI.

**Status: prototype, not feature complete.** The node extracts a face embedding and attaches it to the model, but identity injection into attention layers is not implemented yet. Generated images do not yet preserve the reference identity. Model auto-download is also not implemented.

[Status](#status) | [Installation](#installation) | [Usage](#usage) | [Architecture](#architecture) | [Troubleshooting](#troubleshooting)

## Status

What works today:

- Extracts a 512-dimensional face embedding from a reference image with InsightFace.
- Detects a rough model architecture label (`FLUX`, `TRANSFORMER`, `SDXL`, `SD15`, or `UNKNOWN`).
- Routes the embedding through a prototype adapter that stores it on `model._face_embedding`.
- Returns a `MODEL` and `CONDITIONING` output so the node can be wired into a workflow for testing.

What is not implemented yet:

- Attention-layer identity injection. The adapters in `router.py` are placeholders.
- Working model auto-download. Place model files manually as described below.
- Verified identity preservation across Flux, SDXL, SD15, or transformer models.

## Installation

1. Copy or clone this folder into `ComfyUI/custom_nodes/`.
2. Install the Python dependencies:

   ```bash
   cd ComfyUI/custom_nodes/
   pip install -r itssatria-universalFace/requirements.txt
   ```

3. Place the model files manually. Auto-download is not implemented.

   InsightFace `buffalo_l` files go in:

   ```text
   itssatria-universalFace/models/insightface/buffalo_l/
   ```

   The face reader expects `det_10g.onnx` and `w600k_r50.onnx` in that folder. Get them from the upstream InsightFace project.

   PuLID files go in:

   ```text
   itssatria-universalFace/models/pulid/
   ```

   Expected file names:

   ```text
   itssatria-universalFace/models/pulid/pulid_flux_v0.9.0.safetensors
   itssatria-universalFace/models/pulid/pulid_sdxl_v0.9.0.safetensors
   ```

   Get them from the upstream PuLID project.

4. Restart ComfyUI.

## Usage

Add the node `itssatria - Universal Face (Prototype)` from the `itssatria/Face` category.

Inputs:

| Input | Type | Notes |
| --- | --- | --- |
| `reference_image` | `IMAGE` | Reference photo used for face embedding extraction. |
| `prompt` | `STRING` | Text prompt for generation. Currently unused by the prototype adapters. |
| `model` | `MODEL` | Loaded diffusion model. |
| `clip` | `CLIP` | Text encoder. |
| `identity_weight` | `FLOAT` | Scales the stored embedding passed to the prototype adapter. |
| `negative_prompt` | `STRING` | Optional negative prompt. Not yet used downstream. |

Outputs:

- `model`: the model object with `_face_embedding` attached in the prototype path.
- `conditioning`: the conditioning returned by the adapter, or a basic fallback when the adapter returns `None`.

Because attention injection is not implemented, this node does not yet change generated faces. Treat it as a wiring and embedding-extraction prototype.

## Architecture

| File | Responsibility |
| --- | --- |
| `__init__.py` | Registers the node and creates local model folders. No network downloads are attempted. |
| `nodes.py` | Defines `UniversalFacePromptNode`, its inputs, and its outputs. |
| `face_reader.py` | Loads InsightFace `buffalo_l` and extracts the face embedding. |
| `router.py` | Detects an architecture label and runs the prototype adapter. |

Architecture detection returns a label such as `FLUX`, `TRANSFORMER`, `SDXL`, `SD15`, or `UNKNOWN`. All routes currently call the same prototype adapter family. The `TRANSFORMER`, `SDXL`, and `SD15` adapters delegate to the Flux prototype path.

## Troubleshooting

- `No face detected in reference image. Please upload a clear photo with a visible face.`

  Use a clear, front-facing photo with a visible face.

- `Failed to initialize InsightFace`

  Check that `insightface` and its dependencies installed, and that `models/insightface/buffalo_l/` contains `det_10g.onnx` and `w600k_r50.onnx`.

- `PuLID model not found at ...`

  Model auto-download is not implemented. Place the expected `.safetensors` file at the path printed in the warning.

- Architecture shows `UNKNOWN`

  Detection could not identify the model family. The router falls back to the default prototype adapter and logs a warning.
