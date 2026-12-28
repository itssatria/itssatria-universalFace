"""Tests for face cropping and reference image preparation helpers."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests._support import HAS_TORCH, face_reader


class FakeTensor:
    def __init__(self, data):
        self.data = np.asarray(data)

    @property
    def shape(self):
        return self.data.shape

    def dim(self):
        return self.data.ndim

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def unsqueeze(self, axis):
        return FakeTensor(np.expand_dims(self.data, axis))

    def __getitem__(self, item):
        return FakeTensor(self.data[item])


def make_face(bbox):
    return SimpleNamespace(bbox=bbox)


class FaceGeometryTests(unittest.TestCase):
    def test_face_area_ignores_negative_size(self):
        self.assertEqual(face_reader._face_area(make_face([0, 0, 10, 20])), 200.0)
        self.assertEqual(face_reader._face_area(make_face([10, 10, 5, 5])), 0.0)

    def test_largest_face(self):
        small = make_face([0, 0, 10, 10])
        large = make_face([0, 0, 40, 20])
        self.assertIs(face_reader._largest_face([small, large]), large)

    def test_square_crop_moves_inside_bounds(self):
        image = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
        crop = face_reader._square_crop(image, center_x=1, center_y=1, side=10)
        self.assertEqual(crop.shape, (10, 10, 3))
        self.assertTrue(np.array_equal(crop, image[0:10, 0:10, :]))

    def test_square_crop_clamps_to_edge(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        crop = face_reader._square_crop(image, center_x=29, center_y=19, side=12)
        self.assertEqual(crop.shape, (12, 12, 3))

    def test_square_crop_clamps_oversized_side(self):
        image = np.zeros((10, 12, 3), dtype=np.uint8)
        crop = face_reader._square_crop(image, center_x=6, center_y=5, side=100)
        self.assertEqual(crop.shape, (10, 10, 3))


class InsightFaceInputTests(unittest.TestCase):
    def test_converts_rgb_float_to_bgr_uint8(self):
        image = np.array([[[1.0, 0.5, 0.0], [0.25, 0.75, 1.0]]], dtype=np.float32)
        result = face_reader.prepare_image_for_insightface(FakeTensor(image))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (1, 2, 3))
        self.assertEqual(tuple(result[0, 0]), (0, 127, 255))
        self.assertEqual(tuple(result[0, 1]), (255, 191, 63))

    def test_unbatched_image(self):
        image = np.zeros((4, 5, 3), dtype=np.float32)
        result = face_reader.prepare_image_for_insightface(FakeTensor(image))
        self.assertEqual(result.shape, (4, 5, 3))


class PrepareReferenceImageTests(unittest.TestCase):
    def test_rejects_invalid_reference_size(self):
        for size in (128, 4096, 1000):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    face_reader.prepare_reference_image(FakeTensor(np.zeros((64, 64, 3))), reference_size=size)

    def test_uses_center_crop_when_face_crop_disabled(self):
        image = np.zeros((32, 48, 3), dtype=np.float32)
        sentinel = object()
        with patch.object(face_reader, "_resize_square", return_value=sentinel) as resize:
            result = face_reader.prepare_reference_image(
                FakeTensor(image),
                use_face_crop=False,
                reference_size=256,
            )
        self.assertIs(result, sentinel)
        crop = resize.call_args[0][0]
        self.assertEqual(crop.shape, (32, 32, 3))
        self.assertEqual(resize.call_args[0][1], 256)

    def test_crops_largest_face_with_margin(self):
        image = np.zeros((100, 100, 3), dtype=np.float32)
        faces = [make_face([10, 10, 20, 20]), make_face([30, 40, 50, 60])]
        fake_app = SimpleNamespace(get=lambda _image: faces)
        sentinel = object()
        with patch.object(face_reader, "get_face_app", return_value=fake_app):
            with patch.object(face_reader, "_resize_square", return_value=sentinel) as resize:
                result = face_reader.prepare_reference_image(
                    FakeTensor(image),
                    use_face_crop=True,
                    crop_margin=0.5,
                    reference_size=512,
                )
        self.assertIs(result, sentinel)
        crop = resize.call_args[0][0]
        self.assertEqual(crop.shape, (30, 30, 3))
        self.assertEqual(resize.call_args[0][1], 512)

    def test_missing_face_with_face_crop_enabled_raises(self):
        image = np.zeros((32, 32, 3), dtype=np.float32)
        fake_app = SimpleNamespace(get=lambda _image: [])
        with patch.object(face_reader, "get_face_app", return_value=fake_app):
            with self.assertRaises(ValueError):
                face_reader.prepare_reference_image(FakeTensor(image), use_face_crop=True)

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_resize_with_real_torch(self):
        image = np.full((40, 60, 3), 0.5, dtype=np.float32)
        import torch

        result = face_reader.prepare_reference_image(
            torch.from_numpy(image).unsqueeze(0),
            use_face_crop=False,
            reference_size=256,
        )
        self.assertEqual(tuple(result.shape), (1, 256, 256, 3))
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
