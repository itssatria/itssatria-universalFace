# itssatria-universalFace

Face identity reference conditioning for ComfyUI.

**Status: Flux2 Klein and Z-Image reference paths implemented.** The node crops the reference face and attaches it to conditioning using the model's native reference mechanism. It does not train or inject a separate face embedding adapter. Identity quality depends on the target model's reference conditioning. These paths were written against the ComfyUI Flux2 and Z-Image implementations but have not been run end to end in this repository yet.

[Status](#status) | [Installation](#installation) | [Usage](#usage) | [Architecture](#architecture) | [Tests](#tests) | [Troubleshooting](#troubleshooting)

## Status

Shared behavior:

- Detects the largest face in `reference_image` with InsightFace and crops a square around it.
- Resizes the crop to `reference_size` (1024 pixels by default).
- Encodes the crop with the supplied `vae`.
- Tokenizes and encodes `prompt` with the supplied `clip`.
- Returns the original `model` and the updated `conditioning`.

Flux2 Klein path:

- Appends the encoded crop as `reference_latents`.
- Uses the standard `clip.tokenize(prompt)` flow for the Flux2 Klein text encoder.

Z-Image path:

- Mirrors ComfyUI's `TextEncodeZImageOmni` flow for one reference image.
- Appends `reference_latents` and `reference_latents_text_embeds`.
- Appends `clip_vision_outputs` when a `clip_vision` encoder is connected.
- Uses the Z-Image reference prompt template and extra vision prompt tokens.
- Best results are expected with a Z-Image Omni checkpoint and a matching SigLIP `clip_vision` encoder. The path has not been validated in this repository.

Not implemented:

- Attention-layer face embedding injection. The old PuLID placeholder path has been removed.
- Pixel-space Z-Image variants (`image_model` value `zimage_pixel`) because they have no VAE latent path.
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

Add the node `itssatria - Universal Face (Flux2 / Z-Image Reference)` from the `itssatria/Face` category.

Required inputs:

| Input | Type | Notes |
| --- | --- | --- |
| `reference_image` | `IMAGE` | Reference photo containing one face. The first image in the batch is used. |
| `prompt` | `STRING` | Generation prompt. |
| `model` | `MODEL` | Flux2 Klein or Z-Image model. Used for architecture detection and passed through unchanged. |
| `clip` | `CLIP` | Text encoder matching the selected model. |
| `vae` | `VAE` | VAE matching the selected model: Flux2 VAE for Flux2 Klein, Flux VAE for Z-Image. |

Optional inputs:

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `clip_vision` | `CLIP_VISION` | None | Optional SigLIP vision encoder for Z-Image Omni reference features. Ignored for Flux2 Klein. |
| `use_face_crop` | `BOOLEAN` | `True` | Detect and crop the largest face. Disable for a pre-cropped reference image. |
| `crop_margin` | `FLOAT` | `0.6` | Extra margin around the face box as a fraction of its size. |
| `reference_size` | `INT` | `1024` | Square reference size in pixels. Must be divisible by 16. |

Outputs:

- `model`: the input model, unchanged. It is passed through so the node can sit inline between the model loader and the sampler.
- `conditioning`: the encoded prompt with model-specific reference entries appended.

Wire the `conditioning` output to the positive conditioning input of the sampler. Use a separate `CLIPTextEncode` node for any negative conditioning.

## Architecture

| File | Responsibility |
| --- | --- |
| `__init__.py` | Registers the node and creates the local InsightFace model folder. |
| `nodes.py` | Defines `UniversalFacePromptNode` and its inputs and outputs. |
| `face_reader.py` | Loads InsightFace `buffalo_l`, detects faces, crops the reference image, and keeps the embedding helpers. |
| `router.py` | Detects the model architecture and builds Flux2 Klein or Z-Image reference conditioning. |

Architecture detection reads `model.model.model_config.unet_config["image_model"]`:

- `flux2`: Flux2 Klein path.
- `lumina2` with `z_image_modulation` or `dim` set to 3840: Z-Image path.
- `lumina2` without those Z-Image fields: original Lumina 2, detected and rejected because it uses a different text encoder and model config.
- `zimage_pixel`: detected and rejected because it has no VAE latent path.
- `ming_image`: detected and rejected because it uses `ref_frames` instead of `reference_latents`.

## Tests

Run the unit tests from the repository root:

```bash
python -m unittest discover -v
```

The tests use mocked ComfyUI objects, so most of them run without a ComfyUI runtime or model weights. One resize test runs only when `torch` is installed. These tests cover architecture detection, conditioning construction, node wiring, and face crop helpers. They do not replace an end-to-end test inside ComfyUI.

## Troubleshooting

- `No face detected in reference image. Use a clear photo with a visible face or disable use_face_crop.`

  Use a clear photo with a visible face, or use a pre-cropped image with `use_face_crop` turned off.

- `Failed to initialize InsightFace`

  Check that `insightface` and its dependencies installed, and that `models/insightface/models/buffalo_l/` contains `det_10g.onnx` and `w600k_r50.onnx`.

- `Pixel-space Z-Image variants have no VAE latent path and are not supported.`

  Use the latent Z-Image model with `image_model` value `lumina2`.

- `Original Lumina 2 models are not Z-Image and are not supported.`

  Use a Z-Image checkpoint, which reports `image_model` `lumina2` with Z-Image config fields.

- `Ming-Image models are not supported.`

  Use Flux2 Klein or Z-Image.

- `Unsupported model architecture '...'`

  Load a Flux2 Klein or Z-Image model. Flux1, Lumina 2, Ming-Image, and other architectures are not supported by this build.
