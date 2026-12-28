"""Tests for architecture detection and conditioning builders."""

import unittest

from tests._support import router


class FakeModelConfig:
    def __init__(self, unet_config):
        self.unet_config = unet_config


class FakeBase:
    def __init__(self, unet_config, diffusion_model=None):
        self.model_config = FakeModelConfig(unet_config)
        self.diffusion_model = diffusion_model


class FakePatcher:
    def __init__(self, unet_config, diffusion_model=None):
        self.model = FakeBase(unet_config, diffusion_model)


class FakeClip:
    def __init__(self, empty=False):
        self.empty = empty
        self.tokenize_calls = []
        self.encode_count = 0

    def tokenize(self, prompt, **kwargs):
        self.tokenize_calls.append((prompt, kwargs))
        return {"prompt": prompt, "kwargs": kwargs}

    def encode_from_tokens_scheduled(self, tokens):
        self.encode_count += 1
        if self.empty:
            return []
        return [[f"EMB{self.encode_count}:{tokens['prompt']}", {"pooled_output": None}]]


class FakeVae:
    def __init__(self, result="LATENT"):
        self.result = result
        self.calls = []

    def encode(self, image):
        self.calls.append(image)
        if self.result is None:
            return None
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClipVision:
    def __init__(self):
        self.calls = []

    def encode_image(self, image):
        self.calls.append(image)
        return f"VISION:{image}"


class FakeLuminaNextDiT:
    pass


FakeLuminaNextDiT.__module__ = "comfy.ldm.lumina.model"


class FakeFlux:
    pass


FakeFlux.__module__ = "comfy.ldm.flux.model"


class FakeZImagePixelSpace:
    pass


FakeZImagePixelSpace.__module__ = "comfy.ldm.lumina.model"


class FakeMingImage:
    pass


FakeMingImage.__module__ = "comfy.ldm.lumina.model"


class DetectArchitectureTests(unittest.TestCase):
    def test_flux2_by_image_model(self):
        model = FakePatcher({"image_model": "flux2"})
        self.assertEqual(router.detect_model_architecture(model), "FLUX2")

    def test_z_image_by_modulation_flag(self):
        model = FakePatcher({"image_model": "lumina2", "z_image_modulation": True})
        self.assertEqual(router.detect_model_architecture(model), "Z_IMAGE")

    def test_z_image_by_dimension(self):
        model = FakePatcher({"image_model": "lumina2", "dim": 3840})
        self.assertEqual(router.detect_model_architecture(model), "Z_IMAGE")

    def test_original_lumina2_is_not_routed_to_z_image(self):
        model = FakePatcher({"image_model": "lumina2", "dim": 2304})
        self.assertEqual(router.detect_model_architecture(model), "LUMINA2")

    def test_pixel_space_z_image(self):
        model = FakePatcher({"image_model": "zimage_pixel"})
        self.assertEqual(router.detect_model_architecture(model), "ZIMAGE_PIXEL")

    def test_ming_image(self):
        model = FakePatcher({"image_model": "ming_image"})
        self.assertEqual(router.detect_model_architecture(model), "MING_IMAGE")

    def test_direct_base_model_without_patcher(self):
        model = FakeBase({"image_model": "flux2"})
        self.assertEqual(router.detect_model_architecture(model), "FLUX2")

    def test_fallback_by_diffusion_class(self):
        flux = FakePatcher({}, FakeFlux())
        lumina = FakePatcher({}, FakeLuminaNextDiT())
        pixel = FakePatcher({}, FakeZImagePixelSpace())
        ming = FakePatcher({}, FakeMingImage())
        self.assertEqual(router.detect_model_architecture(flux), "FLUX_UNKNOWN")
        self.assertEqual(router.detect_model_architecture(lumina), "LUMINA2")
        self.assertEqual(router.detect_model_architecture(pixel), "ZIMAGE_PIXEL")
        self.assertEqual(router.detect_model_architecture(ming), "MING_IMAGE")

    def test_fallback_detects_omni_features(self):
        diffusion = FakeLuminaNextDiT()
        diffusion.siglip_embedder = object()
        diffusion.pad_tokens_multiple = 32
        model = FakePatcher({}, diffusion)
        self.assertEqual(router.detect_model_architecture(model), "Z_IMAGE")

    def test_unknown(self):
        self.assertEqual(router.detect_model_architecture(object()), "UNKNOWN")


class ConditioningHelperTests(unittest.TestCase):
    def test_append_conditioning_values_is_non_mutating(self):
        original = [["TEXT", {"pooled_output": None, "reference_latents": ["A"]}]]
        updated = router._append_conditioning_values(
            original,
            {"reference_latents": ["B"], "extra": [1]},
        )
        self.assertEqual(updated[0][0], "TEXT")
        self.assertEqual(updated[0][1]["reference_latents"], ["A", "B"])
        self.assertEqual(updated[0][1]["extra"], [1])
        self.assertEqual(original[0][1]["reference_latents"], ["A"])
        self.assertNotIn("extra", original[0][1])

    def test_encode_reference_latent_accepts_tensor_and_dict(self):
        self.assertEqual(router._encode_reference_latent(FakeVae("TENSOR"), "IMG"), "TENSOR")
        self.assertEqual(
            router._encode_reference_latent(FakeVae({"samples": "DICT_LATENT"}), "IMG"),
            "DICT_LATENT",
        )

    def test_encode_reference_latent_rejects_missing_samples(self):
        with self.assertRaises(RuntimeError):
            router._encode_reference_latent(FakeVae(None), "IMG")
        with self.assertRaises(RuntimeError):
            router._encode_reference_latent(FakeVae({}), "IMG")


class Flux2ConditioningTests(unittest.TestCase):
    def test_builds_reference_conditioning(self):
        clip = FakeClip()
        vae = FakeVae("LATENT")
        conditioning = router.build_flux2_klein_conditioning(clip, vae, "hello", "REF")
        self.assertEqual(vae.calls, ["REF"])
        self.assertEqual(clip.tokenize_calls, [("hello", {})])
        self.assertEqual(conditioning[0][0], "EMB1:hello")
        self.assertEqual(conditioning[0][1]["reference_latents"], ["LATENT"])

    def test_appends_to_existing_reference_conditioning(self):
        clip = FakeClip()
        existing = [["EMB", {"reference_latents": ["OLD"]}]]
        conditioning = router._append_conditioning_values(
            existing,
            {"reference_latents": [router._encode_reference_latent(FakeVae("NEW"), "REF")]},
        )
        self.assertEqual(conditioning[0][1]["reference_latents"], ["OLD", "NEW"])

    def test_empty_clip_output_raises(self):
        with self.assertRaises(RuntimeError):
            router.build_flux2_klein_conditioning(FakeClip(empty=True), FakeVae("LATENT"), "hello", "REF")


class ZImageConditioningTests(unittest.TestCase):
    def test_builds_reference_conditioning_with_clip_vision(self):
        clip = FakeClip()
        vae = FakeVae("LATENT")
        clip_vision = FakeClipVision()
        conditioning = router.build_zimage_conditioning(
            clip,
            vae,
            "portrait",
            "REF",
            clip_vision=clip_vision,
        )
        data = conditioning[0][1]
        self.assertEqual(vae.calls, ["REF"])
        self.assertEqual(clip_vision.calls, ["REF"])
        self.assertEqual(data["reference_latents"], ["LATENT"])
        self.assertEqual(data["clip_vision_outputs"], ["VISION:REF"])
        self.assertEqual(
            data["reference_latents_text_embeds"],
            [
                "EMB2:<|im_start|>user\n<|vision_start|>",
                "EMB3:<|vision_end|><|im_end|>",
            ],
        )
        self.assertEqual(
            clip.tokenize_calls,
            [
                ("portrait", {"llama_template": router.ZIMAGE_REFERENCE_PROMPT_TEMPLATE}),
                ("<|im_start|>user\n<|vision_start|>", {"llama_template": "{}"}),
                ("<|vision_end|><|im_end|>", {"llama_template": "{}"}),
            ],
        )

    def test_clip_vision_is_optional(self):
        clip = FakeClip()
        conditioning = router.build_zimage_conditioning(clip, FakeVae("LATENT"), "portrait", "REF")
        self.assertNotIn("clip_vision_outputs", conditioning[0][1])
        self.assertEqual(len(conditioning[0][1]["reference_latents_text_embeds"]), 2)

    def test_empty_clip_output_raises(self):
        with self.assertRaises(RuntimeError):
            router.build_zimage_conditioning(FakeClip(empty=True), FakeVae("LATENT"), "portrait", "REF")


class RoutingTests(unittest.TestCase):
    def test_routes_flux2(self):
        model = FakePatcher({"image_model": "flux2"})
        conditioning = router.build_reference_conditioning(
            model,
            FakeClip(),
            FakeVae("LATENT"),
            "portrait",
            "REF",
        )
        self.assertEqual(conditioning[0][1]["reference_latents"], ["LATENT"])
        self.assertNotIn("reference_latents_text_embeds", conditioning[0][1])

    def test_routes_z_image(self):
        model = FakePatcher({"image_model": "lumina2", "z_image_modulation": True})
        conditioning = router.build_reference_conditioning(
            model,
            FakeClip(),
            FakeVae("LATENT"),
            "portrait",
            "REF",
        )
        self.assertEqual(conditioning[0][1]["reference_latents"], ["LATENT"])
        self.assertIn("reference_latents_text_embeds", conditioning[0][1])

    def test_rejects_unsupported_architectures(self):
        cases = {
            "zimage_pixel": "Pixel-space",
            "ming_image": "Ming-Image",
        }
        for image_model, message in cases.items():
            with self.subTest(image_model=image_model):
                with self.assertRaises(ValueError) as ctx:
                    router.build_reference_conditioning(
                        FakePatcher({"image_model": image_model}),
                        FakeClip(),
                        FakeVae("LATENT"),
                        "portrait",
                        "REF",
                    )
                self.assertIn(message, str(ctx.exception))

    def test_rejects_original_lumina2(self):
        with self.assertRaises(ValueError) as ctx:
            router.build_reference_conditioning(
                FakePatcher({"image_model": "lumina2", "dim": 2304}),
                FakeClip(),
                FakeVae("LATENT"),
                "portrait",
                "REF",
            )
        self.assertIn("Original Lumina 2", str(ctx.exception))

    def test_rejects_flux_unknown(self):
        with self.assertRaises(ValueError) as ctx:
            router.build_reference_conditioning(
                FakePatcher({}, FakeFlux()),
                FakeClip(),
                FakeVae("LATENT"),
                "portrait",
                "REF",
            )
        self.assertIn("FLUX_UNKNOWN", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
