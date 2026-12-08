"""CLIP category descriptors and mask-pooled DINOv2 descriptors."""

import logging

import numpy as np
from PIL import Image

from ..detection2d.detection import padded_box

logger = logging.getLogger(__name__)


class Descriptors:
    def __init__(
        self,
        torch,
        device,
        clip,
        dino_repo,
        dino_arch,
        dino_checkpoint,
        dino_batch_size,
        clip_batch_size,
        local_files_only,
    ):
        self.torch = torch
        self.device = device
        self.clip_path = clip
        self.dino_repo = dino_repo
        self.dino_arch = dino_arch
        self.dino_checkpoint = dino_checkpoint
        self.dino_batch_size = dino_batch_size
        self.clip_batch_size = clip_batch_size
        self.local_files_only = local_files_only
        self._dino = self._clip = None
        self._labels = {}

    def _text(self, labels):
        from transformers import AutoTokenizer, CLIPModel

        if self._clip is None:
            logger.info("Loading CLIP on %s", self.device)
            args = {"local_files_only": self.local_files_only}
            self._clip = (
                CLIPModel.from_pretrained(self.clip_path, use_safetensors=True, **args)
                .eval()
                .to(self.device)
            )
            self._tokenizer = AutoTokenizer.from_pretrained(self.clip_path, **args)
        missing = sorted(set(labels) - self._labels.keys())
        for start in range(0, len(missing), self.clip_batch_size):
            batch = missing[start : start + self.clip_batch_size]
            inputs = self._tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
            with self.torch.inference_mode():
                output = self._clip.get_text_features(**inputs.to(self.device))
                features = output.pooler_output if hasattr(output, "pooler_output") else output
            self._labels.update(zip(batch, features.float().cpu().numpy()))
        return [self._labels[name] for name in labels]

    @staticmethod
    def _crop(rgb, mask):
        x0, y0, x1, y1 = padded_box(mask, 0.1)
        support = mask[y0:y1, x0:x1]
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~support] = (124, 116, 104)
        crop = (
            np.asarray(
                Image.fromarray(crop).resize((224, 224), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255
        )
        support = np.asarray(
            Image.fromarray(support.astype(np.float32)).resize((224, 224), Image.Resampling.BOX)
        )
        crop = (crop - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        return crop.transpose(2, 0, 1), support

    def _appearance(self, rgb, detections):
        torch = self.torch
        if self._dino is None:
            logger.info("Loading DINOv2 on %s", self.device)
            model = torch.hub.load(
                str(self.dino_repo), self.dino_arch, source="local", pretrained=False
            )
            weights = torch.load(self.dino_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(weights, strict=True)
            self._dino = model.eval().to(self.device)
        features = []
        for start in range(0, len(detections), self.dino_batch_size):
            batch = detections[start : start + self.dino_batch_size]
            crops, supports = zip(*(self._crop(rgb, item.mask) for item in batch))
            pixels = torch.from_numpy(np.stack(crops)).to(self.device)
            masks = torch.from_numpy(np.stack(supports)).to(self.device)
            with torch.inference_mode():
                patches = self._dino.forward_features(pixels)["x_norm_patchtokens"]
                weights = torch.nn.functional.avg_pool2d(masks[:, None], 14, 14).flatten(1)
                vectors = (patches * weights[:, :, None]).sum(1) / weights.sum(1).clamp_min(1e-8)[
                    :, None
                ]
            features.extend(vectors.float().cpu().numpy())
        return features

    def describe(self, rgb, detections):
        return self._text([item.category for item in detections]), self._appearance(rgb, detections)
