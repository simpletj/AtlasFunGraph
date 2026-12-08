"""SAM 3 text-conditioned segmentation for full images and host crops."""

import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class Sam3:
    def __init__(self, torch, device, model, local_files_only, detection_score):
        self.torch = torch
        self.device = device
        self.sam3_path = model
        self.local_files_only = local_files_only
        self.detection_score = detection_score
        self._sam3 = None

    def segment(self, rgb, queries):
        from transformers import Sam3Model, Sam3Processor

        if self._sam3 is None:
            logger.info("Loading SAM 3 on %s", self.device)
            args = {"local_files_only": self.local_files_only}
            self._sam_processor = Sam3Processor.from_pretrained(self.sam3_path, **args)
            self._sam3 = (
                Sam3Model.from_pretrained(self.sam3_path, use_safetensors=True, **args)
                .eval()
                .to(self.device)
            )
        processor = self._sam_processor
        # The processor uses a strict comparison. Keep equality for Eq. (4).
        threshold = float(np.nextafter(np.float32(self.detection_score), -np.float32(np.inf)))
        with self.torch.inference_mode():
            image = processor(images=Image.fromarray(rgb), return_tensors="pt")
            vision = self._sam3.get_vision_features(pixel_values=image.pixel_values.to(self.device))
            for query in queries:
                text = processor(text=query, return_tensors="pt").to(self.device)
                outputs = self._sam3(vision_embeds=vision, **text)
                result = processor.post_process_instance_segmentation(
                    outputs, threshold=threshold, mask_threshold=0.5, target_sizes=[rgb.shape[:2]]
                )[0]
                scores = result["scores"].float().cpu().numpy()
                masks = result["masks"].bool().cpu().numpy()
                yield from ((query, score, mask) for score, mask in zip(scores, masks))
