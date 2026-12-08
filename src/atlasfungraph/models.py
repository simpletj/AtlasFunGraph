"""Compose the three perception adapters for a configured run."""

from pathlib import Path

from .config import positive_int
from .detection2d.sam3 import Sam3
from .fusion3d.descriptors import Descriptors
from .semantic_atlas.rampp import RamPlus


class Models:
    def __init__(
        self,
        *,
        sam3,
        rampp_checkpoint,
        dino_repo,
        dino_checkpoint,
        clip,
        rampp_tokenizer="bert-base-uncased",
        device="cuda:0",
        rampp_device=None,
        dino_arch="dinov2_vits14_reg",
        dino_batch_size=16,
        clip_batch_size=64,
        local_files_only=True,
        detection_score=0.5,
    ):
        import torch

        device = torch.device(device)
        rampp_device = torch.device(rampp_device or device)
        for selected in {device, rampp_device}:
            if selected.type not in {"cpu", "cuda"}:
                raise ValueError(f"Unsupported device {selected}; use cpu or cuda")
            if selected.type == "cuda":
                if not torch.cuda.is_available():
                    raise ValueError(f"Requested {selected}, but CUDA is unavailable")
                if selected.index is not None and selected.index >= torch.cuda.device_count():
                    raise ValueError(f"Requested CUDA device does not exist: {selected}")
        dino_repo = Path(dino_repo).resolve()
        if dino_arch not in {
            "dinov2_vits14",
            "dinov2_vits14_reg",
            "dinov2_vitb14",
            "dinov2_vitb14_reg",
        }:
            raise ValueError("Unsupported DINOv2 architecture")
        rampp_checkpoint = Path(rampp_checkpoint).resolve()
        dino_checkpoint = Path(dino_checkpoint).resolve()
        for required in (
            rampp_checkpoint,
            dino_checkpoint,
            dino_repo / "hubconf.py",
        ):
            if not required.is_file():
                raise FileNotFoundError(required)
        dino_batch_size = positive_int(dino_batch_size, "dino_batch_size")
        clip_batch_size = positive_int(clip_batch_size, "clip_batch_size")
        if type(local_files_only) is not bool:
            raise ValueError("local_files_only must be boolean")
        self.tagger = RamPlus(
            torch, rampp_device, rampp_checkpoint, rampp_tokenizer, local_files_only
        )
        self.segmenter = Sam3(torch, device, sam3, local_files_only, detection_score)
        self.descriptors = Descriptors(
            torch,
            device,
            clip,
            dino_repo,
            dino_arch,
            dino_checkpoint,
            dino_batch_size,
            clip_batch_size,
            local_files_only,
        )

    def tag(self, rgb):
        return self.tagger.tag(rgb)

    def segment(self, rgb, queries):
        return self.segmenter.segment(rgb, queries)

    def describe(self, rgb, detections):
        return self.descriptors.describe(rgb, detections)
