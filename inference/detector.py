"""Load the frozen seed-43 detector once and reuse it for single-image inputs."""

import json
from pathlib import Path

import torch

from .frozen_forward import Forward
from .frozen_ops import Handoff, PrecisionHead, QwenMaskHead, SemanticHead, WindowSegmenter, load_vision


class Detector(Forward):
    """Frozen CUDA inference, with the class order and thresholds in config.json."""

    def __init__(self, folder: Path):
        super().__init__()
        folder = Path(folder)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("SHiFT-PCB needs an NVIDIA CUDA GPU with native bfloat16 support.")

        release = json.loads((folder / "config.json").read_bytes())
        processor, tower = load_vision(folder / "vision")

        def load_head(name):
            checkpoint = torch.load(folder / name, map_location="cpu", weights_only=True)
            return checkpoint["model"]

        self.frozen = torch.nn.Module()
        base = load_head("base.pt")
        decoder = SemanticHead(base["prototypes"], foreground=QwenMaskHead())
        decoder.load_state_dict(base, strict=True)
        decoder.to(device="cuda", memory_format=torch.channels_last).eval()
        self.frozen.pipeline = WindowSegmenter(tower, processor, decoder).eval()

        dense = load_head("dense.pt")
        fine = Handoff(SemanticHead(dense["base.prototypes"], foreground=QwenMaskHead()), "dense")
        fine.to(device="cuda", memory_format=torch.channels_last)
        fine.load_state_dict(dense, strict=True)
        fine.base.foreground = decoder.foreground
        self.frozen.fine = fine.eval()

        boundary = load_head("boundary.pt")
        self.head = PrecisionHead(boundary["prototypes"], routed=True)
        self.head.load_state_dict(boundary, strict=True)
        self.head.to(device="cuda", memory_format=torch.channels_last).eval()
        self.settings = {"text3": {"threshold": release["gate"]}}
        self.alarm = release["alarm"]
        self.names = release["classes"]
        self.eval().requires_grad_(False)

    def predict(self, image):
        """Return alarm-thresholded instance dictionaries and zero-based window indices."""
        ranked, windows = self(image, "text3")
        return [item for item in ranked if item["score"] >= self.alarm], windows
