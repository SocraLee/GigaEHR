"""Multimodal feature acquisition."""

from harness.method.multimodal.contracts import (
    ModalityJob,
    ModalityResult,
    MultimodalQuery,
    VisionQuery,
)
from harness.method.multimodal.manager import MultimodalManager

__all__ = [
    "ModalityJob",
    "ModalityResult",
    "MultimodalManager",
    "MultimodalQuery",
    "VisionQuery",
]
