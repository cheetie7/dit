"""Frozen DINOv3 CLS features, independent of the policy vision encoder."""

from PIL import Image, ImageOps
import torch


MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
FEATURE_DIM = 384


def letterbox(image, size):
    content = ImageOps.contain(image.convert("RGB"), (size, size), Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (size, size), (0, 0, 0))
    padded.paste(content, ((size - content.width) // 2, (size - content.height) // 2))
    return padded


class DINOv3Encoder:
    def __init__(self, model_name=MODEL_NAME, image_size=224, device="cpu", revision=None):
        try:
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as error:
            raise ImportError('DINOv3 extraction requires pip install -e ".[dinov3]"') from error

        self.image_size = image_size
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_name, revision=revision)
        self.model = AutoModel.from_pretrained(model_name, revision=revision).to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, images):
        padded = [letterbox(image, self.image_size) for image in images]
        inputs = self.processor(images=padded, do_resize=False, do_center_crop=False, return_tensors="pt")
        outputs = self.model(pixel_values=inputs["pixel_values"].to(self.device))
        features = outputs.last_hidden_state[:, 0].float()
        features = features / (features.norm(dim=-1, keepdim=True) + 1e-8)
        if features.shape != (len(images), FEATURE_DIM) or not torch.isfinite(features).all():
            raise ValueError("DINOv3 must return finite 384-dimensional CLS features")
        return features.cpu()
