"""CPU regression tests for Lab conversion and saliency export."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import inference
from model.DarkSalNet import DarkSalNet
from model.uvi import RGB_UVI
from utils1.color import rgb_to_lab


class LabTests(unittest.TestCase):
    def test_gray_ramp_has_zero_chroma(self):
        gray = torch.linspace(0, 1, 256).reshape(1, 1, 16, 16).expand(-1, 3, -1, -1)
        hue, saturation, a, b = RGB_UVI().lab_to_uvi(rgb_to_lab(gray))
        self.assertTrue(torch.isfinite(hue).all())
        for channel in (saturation, a, b):
            torch.testing.assert_close(channel, torch.zeros_like(channel))

    def test_signed_lab_axes_span_one_turn(self):
        lab = torch.tensor([[[[100, 168, 128], [100, 128, 168],
                              [100, 88, 128], [100, 128, 88]]]]) / 255
        hue, saturation, a, b = RGB_UVI().lab_to_uvi(lab)
        torch.testing.assert_close(a.flatten(), torch.tensor([40., 0., -40., 0.]))
        torch.testing.assert_close(b.flatten(), torch.tensor([0., 40., 0., -40.]))
        torch.testing.assert_close(hue.flatten(), torch.tensor([0., 0.25, 0.5, 0.75]))
        torch.testing.assert_close(saturation, torch.ones_like(saturation))

    def test_chroma_and_contrast_do_not_depend_on_batch_neighbors(self):
        converter = RGB_UVI()
        rgb = torch.zeros(2, 3, 4, 8)
        rgb[0, 0, :, 2:5] = 0.1
        rgb[1, 2, :, 1:6] = 1.0
        lab = rgb_to_lab(rgb)
        alone = converter(rgb[:1], lab[:1])
        together = converter(rgb, lab)
        torch.testing.assert_close(alone, together[:1])


class InferenceTests(unittest.TestCase):
    def test_cpu_checkpoint_and_forward(self):
        model = DarkSalNet(cidnet_ckpt_path=None, pretrained_backbone=False)
        state = {"module." + k: v for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"state_dict": state}, checkpoint)
            loaded = inference.load_model(checkpoint, "cpu")
        self.assertFalse(loaded.training)
        rgb = torch.full((1, 3, 64, 64), 0.1)
        result = inference.predict_saliency(loaded, rgb, (31, 47))
        self.assertEqual(result.shape, (31, 47))
        self.assertEqual(result.dtype, np.uint8)

    def test_cli_saves_main_saliency_at_original_size(self):
        def predict(rgb, lab):
            self.assertEqual(rgb.shape, (1, 3, 64, 64))
            self.assertEqual(lab.shape, (1, 64, 64, 3))
            logits = torch.tensor([[[[-1., 1.], [-1., 1.]]]])
            return (logits,) + (None,) * 9 + (torch.ones_like(rgb),)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            Image.new("RGB", (4, 2)).save(images / "sample.jpg")
            checkpoint = root / "model.pt"
            checkpoint.touch()
            with patch("inference.load_model", return_value=predict):
                inference.main(["--checkpoint", str(checkpoint), "--input-dir", str(images),
                                "--output-dir", str(root / "maps"), "--testsize", "64",
                                "--device", "cpu"])
            with Image.open(root / "maps" / "sample.png") as result:
                self.assertEqual((result.format, result.mode, result.size), ("PNG", "L", (4, 2)))
                # Bilinear logits [-1, -0.5, 0.5, 1], then sigmoid and per-image scaling.
                np.testing.assert_array_equal(np.array(result), [[0, 60, 195, 255]] * 2)


if __name__ == "__main__":
    unittest.main()
