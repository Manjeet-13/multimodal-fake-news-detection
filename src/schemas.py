"""Shared data structures and dataset helpers for fake news detection."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PredictionResult:
    """Unified prediction output returned by all model backends."""

    label: int  # 0 = FAKE, 1 = REAL
    verdict: str  # "FAKE" or "REAL"
    confidence: float  # probability of the predicted class in [0, 1]
    prob_fake: float
    prob_real: float
    explanation: str
    backend_name: str
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


def build_image_path(sample_id: str, images_dir: str = "data/images") -> str:
    """Build a reliable image path from a Fakeddit sample id.

    The CSV `image_path` column contains Windows-style paths (e.g. `data/images\\abc.jpg`)
    that are unreliable across environments, so always resolve via `<id>.jpg`.
    """
    return os.path.join(images_dir, f"{sample_id}.jpg")
