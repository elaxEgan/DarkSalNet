"""RGB preprocessing shared by training and inference."""

import cv2
import numpy as np
import torch


def rgb_to_lab(rgb_img):
    """Convert BCHW RGB in [0, 1] to OpenCV-encoded BHWC Lab / 255 on CPU."""
    # Restore the full byte range before casting, including for predicted RGB.
    rgb = rgb_img.detach().float().clamp(0, 1).mul(255).round().to(torch.uint8)
    rgb = rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    lab = np.stack([cv2.cvtColor(image, cv2.COLOR_RGB2LAB) for image in rgb])
    return torch.from_numpy(lab).float().div_(255)
