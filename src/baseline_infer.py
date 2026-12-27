"""Local inference module for Model 1 (CLIP ViT-B/16 + RoBERTa-base + Fusion MLP).

Loads `baseline_best.pt` without modifying any existing training scripts or weights.
Designed to run comfortably on an RTX 3050 (4 GB VRAM) or CPU, and extracts
lightweight linguistic + image forensics signals for demo explainability.
"""
from __future__ import annotations

import os
import re
import time
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

from src.schemas import PredictionResult

SENSATIONAL_KEYWORDS = (
    "breaking",
    "shocking",
    "exposed",
    "viral",
    "unbelievable",
    "secret",
    "banned",
    "miracle",
    "leaked",
    "proof",
    "hoax",
    "urgent",
    "alert",
    "rumor",
    "you won't believe",
)


class Fusion(nn.Module):
    """Exact MLP architecture from `src/train_baseline.py`."""

    def __init__(self, d_in: int, n_cls: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_cls),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def analyze_headline_signals(text: str) -> dict:
    """Compute lightweight linguistic heuristics for a news/post headline."""
    clean = (text or "").strip()
    words = clean.split()
    alpha_chars = [c for c in clean if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    upper_ratio = (len(upper_chars) / len(alpha_chars)) if alpha_chars else 0.0
    lower_text = clean.lower()
    hits = [
        kw for kw in SENSATIONAL_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", lower_text)
    ]
    return {
        "word_count": len(words),
        "char_count": len(clean),
        "uppercase_ratio": round(upper_ratio, 3),
        "exclamation_count": clean.count("!"),
        "question_count": clean.count("?"),
        "clickbait_hits": hits,
        "very_short_caption": len(words) < 4,
    }


def analyze_image_metadata(image: Image.Image) -> dict:
    """Extract basic resolution, aspect ratio, format, and EXIF presence."""
    width, height = image.size
    exif = image.getexif() if hasattr(image, "getexif") else None
    has_exif = bool(exif and len(exif) > 0)
    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / max(height, 1), 2),
        "format": image.format or "Unknown/In-memory",
        "mode": image.mode,
        "has_exif": has_exif,
    }


class BaselinePredictor:
    """Local multimodal baseline predictor (CLIP + RoBERTa + Fusion MLP)."""

    CLIP_MODEL_ID = "openai/clip-vit-base-patch16"
    ROBERTA_MODEL_ID = "roberta-base"
    ROBERTA_MAX_LEN = 64
    CLIP_MAX_LEN = 77

    def __init__(
        self,
        checkpoint_path: str = "baseline_best.pt",
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        self._clip: Optional[CLIPModel] = None
        self._clip_proc: Optional[CLIPProcessor] = None
        self._roberta: Optional[AutoModel] = None
        self._roberta_tok: Optional[AutoTokenizer] = None
        self._fusion: Optional[Fusion] = None

    def is_loaded(self) -> bool:
        return self._fusion is not None

    def load(self) -> None:
        """Lazy-load CLIP, RoBERTa, and the trained Fusion MLP checkpoint."""
        if self._fusion is not None:
            return
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Baseline checkpoint not found at '{self.checkpoint_path}'."
            )

        self._clip = (
            CLIPModel.from_pretrained(self.CLIP_MODEL_ID, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self._clip_proc = CLIPProcessor.from_pretrained(self.CLIP_MODEL_ID)

        self._roberta_tok = AutoTokenizer.from_pretrained(self.ROBERTA_MODEL_ID)
        self._roberta = (
            AutoModel.from_pretrained(self.ROBERTA_MODEL_ID, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )

        state_dict = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        d_in = state_dict["net.0.weight"].shape[1]
        fusion = Fusion(d_in=d_in, n_cls=2)
        fusion.load_state_dict(state_dict)
        self._fusion = fusion.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image: Image.Image, text: str) -> PredictionResult:
        """Predict REAL vs FAKE for an image + headline pair."""
        t0 = time.perf_counter()
        self.load()
        assert (
            self._clip is not None
            and self._clip_proc is not None
            and self._roberta is not None
            and self._roberta_tok is not None
            and self._fusion is not None
        )

        clean_text = (text or "").strip() or "(empty headline)"
        rgb_image = image.convert("RGB")
        text_signals = analyze_headline_signals(clean_text)
        img_meta = analyze_image_metadata(image)

        # 1. CLIP image features (L2-normalized, matching src/extract_features.py)
        px = self._clip_proc(images=[rgb_image], return_tensors="pt")[
            "pixel_values"
        ].to(self.device, self.dtype)
        img_feat = self._clip.get_image_features(pixel_values=px).float()
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        # 2. CLIP text features for image-headline semantic alignment score
        clip_txt_inputs = self._clip_proc(
            text=[clean_text],
            padding=True,
            truncation=True,
            max_length=self.CLIP_MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        clip_txt_feat = self._clip.get_text_features(**clip_txt_inputs).float()
        clip_txt_feat = clip_txt_feat / clip_txt_feat.norm(dim=-1, keepdim=True)
        clip_similarity = float((img_feat @ clip_txt_feat.T).squeeze().item())

        # 3. RoBERTa [CLS] text features (matching src/extract_features.py)
        rob_inputs = self._roberta_tok(
            [clean_text],
            padding=True,
            truncation=True,
            max_length=self.ROBERTA_MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        txt_feat = self._roberta(**rob_inputs).last_hidden_state[:, 0].float()

        # 4. Fusion MLP forward + modality ablation for grounded explanation
        x_full = torch.cat([img_feat, txt_feat], dim=1)
        x_img_only = torch.cat([img_feat, torch.zeros_like(txt_feat)], dim=1)
        x_txt_only = torch.cat([torch.zeros_like(img_feat), txt_feat], dim=1)

        logits = self._fusion(torch.cat([x_full, x_img_only, x_txt_only], dim=0))
        probs = torch.softmax(logits, dim=-1).cpu()

        prob_fake = float(probs[0, 0].item())
        prob_real = float(probs[0, 1].item())
        pred_label = 0 if prob_fake >= prob_real else 1
        verdict = "FAKE" if pred_label == 0 else "REAL"
        confidence = prob_fake if pred_label == 0 else prob_real

        prob_pred_img_only = float(probs[1, pred_label].item())
        prob_pred_txt_only = float(probs[2, pred_label].item())
        img_contribution = confidence - prob_pred_txt_only
        txt_contribution = confidence - prob_pred_img_only

        explanation = _format_baseline_explanation(
            verdict=verdict,
            confidence=confidence,
            clip_similarity=clip_similarity,
            img_contribution=img_contribution,
            txt_contribution=txt_contribution,
            prob_pred_img_only=prob_pred_img_only,
            prob_pred_txt_only=prob_pred_txt_only,
            text_signals=text_signals,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            label=pred_label,
            verdict=verdict,
            confidence=confidence,
            prob_fake=prob_fake,
            prob_real=prob_real,
            explanation=explanation,
            backend_name=f"Baseline CLIP+RoBERTa ({self.device.upper()})",
            latency_ms=latency_ms,
            details={
                "clip_similarity": round(clip_similarity, 4),
                "image_only_prob": round(prob_pred_img_only, 4),
                "text_only_prob": round(prob_pred_txt_only, 4),
                "text_signals": text_signals,
                "image_metadata": img_meta,
                "device": self.device,
            },
        )


def _format_baseline_explanation(
    verdict: str,
    confidence: float,
    clip_similarity: float,
    img_contribution: float,
    txt_contribution: float,
    prob_pred_img_only: float,
    prob_pred_txt_only: float,
    text_signals: dict,
) -> str:
    """Create a concise, signal-grounded explanation from CLIP alignment and ablation."""
    if clip_similarity < 0.18:
        align_desc = f"Low image-headline semantic alignment (CLIP cosine {clip_similarity:.2f}), suggesting a mismatch between visual content and title."
    elif clip_similarity < 0.25:
        align_desc = f"Moderate image-headline semantic alignment (CLIP cosine {clip_similarity:.2f})."
    else:
        align_desc = f"Strong image-headline semantic alignment (CLIP cosine {clip_similarity:.2f}), meaning the caption closely matches the image."

    if abs(txt_contribution - img_contribution) < 0.08:
        driver_desc = (
            f"Both modalities contributed similarly to the {verdict} prediction "
            f"({confidence:.1%} combined vs. {prob_pred_txt_only:.1%} text-only, {prob_pred_img_only:.1%} image-only)."
        )
    elif txt_contribution > img_contribution:
        driver_desc = (
            f"Headline wording was the stronger driver toward {verdict} "
            f"({prob_pred_txt_only:.1%} text-only vs. {prob_pred_img_only:.1%} image-only)."
        )
    else:
        driver_desc = (
            f"Visual features were the stronger driver toward {verdict} "
            f"({prob_pred_img_only:.1%} image-only vs. {prob_pred_txt_only:.1%} text-only)."
        )

    cues = []
    if text_signals.get("clickbait_hits"):
        cues.append(f"sensational keyword(s): {', '.join(text_signals['clickbait_hits'][:3])}")
    if text_signals.get("very_short_caption"):
        cues.append("very short/vague caption (<4 words)")
    if text_signals.get("uppercase_ratio", 0.0) > 0.35:
        cues.append("high uppercase ratio")
    if text_signals.get("exclamation_count", 0) >= 2:
        cues.append("multiple exclamation marks")

    cue_desc = f" Notable headline cues: {'; '.join(cues)}." if cues else ""
    return f"{align_desc} {driver_desc}{cue_desc}"
