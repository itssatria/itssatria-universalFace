"""Tests for the ComfyUI node wrapper."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests._support import nodes


class FakeBase:
    def __init__(self, unet_config):
        self.model_config = SimpleNamespace(unet_config=unet_config)
        self.diffusion_model = object()


class FakeModel:
    def __init__(self, unet_config):
        self.model = FakeBase(unet_config)


class FakeClip:
    def tokenize(self, prompt, **kwargs):
        return {"prompt": prompt, "kwargs": kwargs}

    def encode_from_tokens_scheduled(self, tokens):
        return [[f"EMB:{tokens['prompt']}", {}]]


class FakeVae:
    def __init__(self):
        self.calls = []

    def encode(self, image):
        self.calls.append(image)
        return {"samples": "LATENT"}


class FakeClipVision:
    def encode_image(self, image):
        return f"VISION:{image}"


class NodeDefinitionTests(unittest.TestCase):
    def test_input_contract(self):
        schema = nodes.UniversalFacePromptNode.INPUT_TYPES()
        required = schema["required"]
        optional = schema["optional"]
        self.assertEqual(
            list(required),
            ["reference_image", "prompt", "model", "clip", "vae"],
        )
        self.assertEqual(required["reference_image"][0], "IMAGE")
        self.assertEqual(required["prompt"][0], "STRING")
        self.assertEqual(required["model"][0], "MODEL")
        self.assertEqual(required["clip"][0], "CLIP")
        self.assertEqual(required["vae"][0], "VAE")
        self.assertEqual(
            list(optional),
            ["clip_vision", "use_face_crop", "crop_margin", "reference_size"],
        )
        self.assertEqual(optional["clip_vision"][0], "CLIP_VISION")
        self.assertEqual(optional["use_face_crop"][1]["default"], True)
        self.assertEqual(optional["crop_margin"][1]["default"], 0.6)
        self.assertEqual(optional["reference_size"][1]["default"], 1024)

    def test_output_contract_and_mapping(self):
        cls = nodes.UniversalFacePromptNode
        self.assertEqual(cls.RETURN_TYPES, ("MODEL", "CONDITIONING"))
        self.assertEqual(cls.RETURN_NAMES, ("model", "conditioning"))
        self.assertEqual(cls.FUNCTION, "apply_face_reference")
        self.assertEqual(cls.CATEGORY, "itssatria/Face")
        self.assertIn("UniversalFacePromptNode", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("UniversalFacePromptNode", nodes.NODE_DISPLAY_NAME_MAPPINGS)


class NodeExecutionTests(unittest.TestCase):
    def test_flux2_flow(self):
        model = FakeModel({"image_model": "flux2"})
        clip = FakeClip()
        vae = FakeVae()
        reference_image = object()
        prepared = "PREPARED_FACE_CROP"

        with patch.object(nodes, "prepare_reference_image", return_value=prepared) as prepare:
            out_model, conditioning = nodes.UniversalFacePromptNode().apply_face_reference(
                reference_image=reference_image,
                prompt="portrait",
                model=model,
                clip=clip,
                vae=vae,
                clip_vision=None,
                use_face_crop=True,
                crop_margin=0.4,
                reference_size=512,
            )

        prepare.assert_called_once_with(
            reference_image,
            use_face_crop=True,
            crop_margin=0.4,
            reference_size=512,
        )
        self.assertIs(out_model, model)
        self.assertEqual(vae.calls, [prepared])
        self.assertEqual(conditioning[0][0], "EMB:portrait")
        self.assertEqual(conditioning[0][1]["reference_latents"], ["LATENT"])
        self.assertNotIn("reference_latents_text_embeds", conditioning[0][1])

    def test_z_image_flow_with_clip_vision(self):
        model = FakeModel({"image_model": "lumina2", "z_image_modulation": True})
        clip = FakeClip()
        vae = FakeVae()
        clip_vision = FakeClipVision()
        prepared = "PREPARED_FACE_CROP"

        with patch.object(nodes, "prepare_reference_image", return_value=prepared):
            out_model, conditioning = nodes.UniversalFacePromptNode().apply_face_reference(
                reference_image=object(),
                prompt="portrait",
                model=model,
                clip=clip,
                vae=vae,
                clip_vision=clip_vision,
                use_face_crop=False,
            )

        self.assertIs(out_model, model)
        self.assertEqual(vae.calls, [prepared])
        data = conditioning[0][1]
        self.assertEqual(data["reference_latents"], ["LATENT"])
        self.assertEqual(data["clip_vision_outputs"], ["VISION:PREPARED_FACE_CROP"])
        self.assertEqual(len(data["reference_latents_text_embeds"]), 2)


if __name__ == "__main__":
    unittest.main()
