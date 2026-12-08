"""RAM++ frame-level tags for the Semantic Atlas."""

import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


class RamPlus:
    def __init__(self, torch, device, checkpoint, tokenizer, local_files_only):
        self.torch = torch
        self.device = device
        self.checkpoint = checkpoint
        self.tokenizer = tokenizer
        self.local_files_only = local_files_only
        self._rampp = None

    def tag(self, rgb):
        from ram import get_transform, inference_ram
        from ram.models import ram_plus

        if self._rampp is None:
            logger.info("Loading RAM++ on %s", self.device)
            tokenizer = self.tokenizer
            if self.local_files_only and not Path(tokenizer).is_dir():
                from huggingface_hub import snapshot_download

                tokenizer = snapshot_download(tokenizer, local_files_only=True)
            self._rampp = (
                ram_plus(
                    pretrained=str(self.checkpoint),
                    image_size=384,
                    vit="swin_l",
                    text_encoder_type=tokenizer,
                )
                .eval()
                .to(self.device)
            )
            self._ram_transform = get_transform(image_size=384)
        image = self._ram_transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            english, _ = inference_ram(image, self._rampp)
        return [tag.strip() for tag in english.split("|") if tag.strip()]
