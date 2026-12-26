"""CPU regression tests for DarkSalNet preprocessing."""

import random
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from utils1.color import rgb_to_lab
from utils1.data import SalObjDataset


class PreprocessingTests(unittest.TestCase):
    def test_paired_augmentation_uses_one_geometry(self):
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[4:18, 6:30] = 255
        dark = np.repeat((mask // 5)[..., None], 3, axis=2)
        reference = np.repeat(mask[..., None], 3, axis=2)

        with patch('os.listdir', side_effect=[['x.jpg'], ['x.jpg'], ['x.png']]):
            dataset = SalObjDataset('low/', 'normal/', 'mask/', trainsize=64)

        # A paired pass must agree with applying the same random choices
        # to each image separately, including blur, rotation and both flips.
        self.addCleanup(random.setstate, random.getstate())
        for seed in range(16):
            with self.subTest(seed=seed):
                random.seed(seed)
                expected_dark, expected_mask = dataset.img_transforms(dark, mask)
                random.seed(seed)
                expected_reference, _ = dataset.img_transforms(reference, mask)
                random.seed(seed)
                with patch.object(dataset, 'rgb_loader', side_effect=[
                    Image.fromarray(dark), Image.fromarray(reference)
                ]), patch.object(dataset, 'binary_loader', return_value=Image.fromarray(mask)):
                    low, normal, label = dataset[0]
                torch.testing.assert_close(low, expected_dark)
                torch.testing.assert_close(normal, expected_reference)
                torch.testing.assert_close(label, expected_mask)
                self.assertEqual(label.shape, (1, 64, 64))
                self.assertEqual(label.unique().tolist(), [0.0, 1.0])

    def test_lab_matches_opencv_on_original_bytes(self):
        pixels = np.array([
            [[24, 12, 6], [6, 12, 24], [18, 30, 12]],
            [[0, 0, 0], [255, 255, 255], [73, 127, 213]],
        ], dtype=np.uint8)
        batch = np.stack([pixels, pixels[::-1]])
        rgb = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255
        expected = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2LAB) for im in batch])
        torch.testing.assert_close(rgb_to_lab(rgb), torch.from_numpy(expected).float() / 255)

    def test_lab_clips_and_rounds_without_changing_predictions(self):
        rgb = torch.tensor([[[[-0.1]], [[0.5]], [[1.2]]]], requires_grad=True)
        original = rgb.detach().clone()
        lab = rgb_to_lab(rgb)
        expected = cv2.cvtColor(np.array([[[0, 128, 255]]], np.uint8), cv2.COLOR_RGB2LAB)
        torch.testing.assert_close(lab[0], torch.from_numpy(expected).float() / 255)
        torch.testing.assert_close(rgb.detach(), original)
        self.assertFalse(lab.requires_grad)


if __name__ == '__main__':
    unittest.main()
