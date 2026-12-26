<div align="center">

<h1>DarkSalNet: Cross-Modal Fusion with UVI Enhancement for Salient Object Detection in Low-Light ORSI Images</h1>

<h3>✨under review by TGRS✨</h3>

<img src="https://github.com/elaxEgan/DarkSalNet/blob/main/assets/Visualization.png" width="100%"/>

</div>

## Abstract
> Salient object detection (SOD) in optical remote sensing images (ORSIs) remains challenging under low-light conditions, where reduced illumination impairs object visibility, contrast, and boundary clarity. Existing methods, primarily designed for well-lit scenes, suffer significant performance degradation in such scenarios. To address this, we propose DarkSalNet, a dual-branch framework tailored for low-light ORSISOD. It jointly exploits raw low-light inputs and UVI-enhanced features—derived from a perceptually guided color space transformation—to capture complementary global and structural cues. Two cross-modal integration modules are introduced: (1) a CrossModal Fusion (CMF) module that applies bidirectional gating for adaptive spatial calibration, and (2) a Semantic CrossAggregation (SCA) module that employs cross-attention and dual-path refinement to enhance semantic consistency. Extensive experiments on six synthetic low-light ORSI-SOD datasets and one real low-light NSI-SOD dataset demonstrate that DarkSalNet consistently outperforms state-of-the-art methods across varying illumination levels.

## Datasets
The synthetic dataset will be made available after the publication.

## Resources

🔗 **Pretrained Weights**  
- [Download DarkSalNet Weights (Baidu)](https://pan.baidu.com/s/1FcqegbFOtavmv4FZLpipEg&pwd=)  

🔗 **Saliency Maps**  
- [Download Saliency Maps (Baidu)](https://pan.baidu.com/s/1E5RBCvGUhaOTOUmxoOVFKA&pwd=)  


---
## Model train

Download the pre-trained model weights and dataset.
Modify the dataset path in the config file or training script.
Run training:
```bash
python train.py

```

## Saliency inference

Use a full DarkSalNet checkpoint saved by `train.py` and a directory of low-light images with unique filename stems. The checkpoint includes both the backbone and CIDNet. No separate initialization weights, reference images or masks are needed.

The CPU example was tested with PyTorch 2.7.1 and torchvision 0.22.1. Inference also uses NumPy, Pillow, OpenCV, einops and huggingface-hub. Replace the paths with your own.

```bash
python inference.py --checkpoint models/DarkSalNet/DarkSalNet_ORSSD_m.pth.49 \
  --input-dir /path/to/low-light-images --output-dir results/Dark-ORSSD
```

The script selects CUDA when available. Use `--device cpu` to run on CPU. The default input size is 256 × 256. Set `--testsize` to a positive multiple of 32 to change it.

Each output is an 8-bit grayscale PNG at the original image size. The script resizes the main saliency logits (`Pre`), applies sigmoid and scales each map to the range 0–255. These values represent relative saliency within each image.

**Reproducibility note.** Training and inference now center the OpenCV Lab color channels at 128 and normalize the hue angle once. Saturation and color contrast are computed per image. Re-evaluate checkpoints trained with the previous preprocessing before comparing metrics.

## Results

<div>
<img src="https://github.com/elaxEgan/DarkSalNet/blob/main/assets/result.jpeg" width="100%"/>
<div>
