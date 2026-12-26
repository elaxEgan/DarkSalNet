"""Export a single-channel saliency PNG for each low-light image."""

import argparse
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torchvision import transforms

from model.DarkSalNet import DarkSalNet
from utils1.color import rgb_to_lab


def load_model(checkpoint, device):
    # A full DarkSalNet checkpoint already includes MobileNet and CIDNet.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    consume_prefix_in_state_dict_if_present(state, "module.")
    model = DarkSalNet(cidnet_ckpt_path=None, pretrained_backbone=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_saliency(model, rgb, output_size):
    """Return one uint8 saliency map at the source (height, width)."""
    # The first output is Pre (saliency logits). The last is enhanced RGB.
    logits = model(rgb, rgb_to_lab(rgb))[0]
    if logits.ndim != 4 or logits.shape[:2] != (1, 1):
        raise ValueError(f"Expected one single-channel prediction, got {logits.shape}")
    resized = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
    if not torch.isfinite(resized).all():
        raise ValueError("The saliency prediction contains non-finite values.")
    scores = resized[0, 0].sigmoid()
    low, high = scores.aminmax()
    scores = (scores - low) / (high - low + 1e-8)
    return scores.mul(255).round().to(torch.uint8).cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Full DarkSalNet state dict")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder of low-light images")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for grayscale PNGs")
    parser.add_argument("--testsize", type=int, default=256, help="Square input size (multiple of 32)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use a separate output directory to protect input images.")
    if args.testsize <= 0 or args.testsize % 32:
        parser.error("--testsize must be a positive multiple of 32")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted(p for p in args.input_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in extensions)
    if not images:
        parser.error(f"No supported images found in {args.input_dir}")
    if len({p.stem.casefold() for p in images}) != len(images):
        parser.error("Input filenames must have unique stems to avoid overwriting maps.")

    model = load_model(args.checkpoint, device)
    preprocess = transforms.Compose([
        transforms.Resize((args.testsize, args.testsize)),
        transforms.ToTensor(),
    ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in images:
        with Image.open(path) as image:
            size = (image.height, image.width)
            rgb = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        saliency = predict_saliency(model, rgb, size)
        Image.fromarray(saliency).save(args.output_dir / f"{path.stem}.png")
    print(f"Saved {len(images)} saliency maps to {args.output_dir}")


if __name__ == "__main__":
    main()
