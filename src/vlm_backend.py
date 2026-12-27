"""Swappable Vision-Language Model (VLM) backend for Qwen2.5-VL-3B-Instruct + QLoRA.

Supports three interchangeable modes:
1. LocalQwenVLMBackend: Runs Qwen2.5-VL-3B (+ optional LoRA adapter or .zip) on a GPU
   with >= 6 GB VRAM (e.g. Kaggle/Colab T4 or Hugging Face Spaces).
2. RemoteVLMBackend: Calls a remote Gradio Space / Colab / Kaggle share URL or HTTP JSON
   endpoint from a low-VRAM laptop (such as an RTX 3050 4 GB).
3. UnavailableVLMBackend: Safe fallback so the app runs cleanly in baseline-only mode.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
import time
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import requests
import torch
from PIL import Image

from src.schemas import PredictionResult

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_ADAPTER_CANDIDATES = (
    "qwen_vl_lora",
    "adapters/qwen_vl_lora",
    "qwen_vl_lora.zip",
    "adapters/qwen_vl_lora.zip",
)
VLM_MAX_PIXELS = 256 * 28 * 28
VLM_IMAGE_THUMBNAIL = (448, 448)


def format_vlm_prompt(text: str) -> str:
    """Exact prompt format used during Qwen2.5-VL-3B zero-shot and QLoRA training."""
    clean_text = (text or "").strip() or "(empty headline)"
    return (
        f"Post title: {clean_text}\n"
        "Is this post real or fake? Answer with one word: real or fake."
    )


def prepare_vlm_image(image: Image.Image) -> Image.Image:
    """Resize image using thumbnail(448, 448) matching training/eval preprocessing."""
    img = image.convert("RGB").copy()
    img.thumbnail(VLM_IMAGE_THUMBNAIL)
    return img


def resolve_adapter_dir(adapter_path: Optional[str]) -> Optional[str]:
    """Resolve an adapter directory, extracting from .zip into .cache if needed."""
    if not adapter_path:
        return None
    if os.path.isdir(adapter_path):
        return _find_adapter_config_dir(adapter_path)
    if os.path.isfile(adapter_path) and adapter_path.lower().endswith(".zip"):
        cache_dir = os.path.join(".cache", Path(adapter_path).stem)
        marker = os.path.join(cache_dir, ".extracted_ok")
        if not os.path.exists(marker):
            os.makedirs(cache_dir, exist_ok=True)
            with zipfile.ZipFile(adapter_path, "r") as zf:
                zf.extractall(cache_dir)
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write("ok")
        return _find_adapter_config_dir(cache_dir)
    return None


def _find_adapter_config_dir(root_dir: str) -> Optional[str]:
    """Handle zips that extract either directly or inside one nested subfolder."""
    if os.path.exists(os.path.join(root_dir, "adapter_config.json")):
        return root_dir
    for entry in os.listdir(root_dir):
        sub = os.path.join(root_dir, entry)
        if os.path.isdir(sub) and os.path.exists(os.path.join(sub, "adapter_config.json")):
            return sub
    return root_dir


def find_default_adapter_path() -> Optional[str]:
    """Return the first existing default LoRA adapter directory or zip, if any."""
    env_path = os.environ.get("VLM_ADAPTER_PATH", "").strip()
    if env_path and os.path.exists(env_path):
        return env_path
    for candidate in DEFAULT_ADAPTER_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


class VLMBackend(ABC):
    """Abstract interface for any VLM inference backend."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend identifier."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (available, status_message)."""

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        text: str,
        generate_explanation: bool = True,
    ) -> PredictionResult:
        """Run fake-news prediction on an image + post headline."""


class UnavailableVLMBackend(VLMBackend):
    """Fallback backend when VLM cannot run locally and no remote URL is configured."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def name(self) -> str:
        return "VLM Unavailable (Baseline-only mode)"

    def is_available(self) -> tuple[bool, str]:
        return False, self._reason

    def predict(
        self,
        image: Image.Image,
        text: str,
        generate_explanation: bool = True,
    ) -> PredictionResult:
        raise RuntimeError(self._reason)


class LocalQwenVLMBackend(VLMBackend):
    """Local Qwen2.5-VL-3B-Instruct (+ optional QLoRA adapter) backend."""

    def __init__(
        self,
        base_model_id: str = DEFAULT_BASE_MODEL,
        adapter_path: Optional[str] = None,
        use_4bit: bool = True,
        min_vram_gb: float = 5.5,
    ) -> None:
        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.use_4bit = use_4bit
        self.min_vram_gb = min_vram_gb
        self._model = None
        self._processor = None
        self._fake_token_id: Optional[int] = None
        self._real_token_id: Optional[int] = None

    @property
    def name(self) -> str:
        mode = "QLoRA" if self.adapter_path else "Zero-Shot"
        return f"Qwen2.5-VL-3B ({mode}, Local)"

    def is_available(self) -> tuple[bool, str]:
        if not torch.cuda.is_available():
            return False, "No CUDA GPU detected locally for 3B VLM."
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb < self.min_vram_gb:
            return (
                False,
                f"Local GPU has {vram_gb:.1f} GB VRAM (< {self.min_vram_gb:.1f} GB needed for 3B VLM). "
                "Use Baseline-only or connect a Remote VLM Space URL.",
            )
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401
        except ImportError:
            return (
                False,
                "Installed `transformers` does not include `Qwen2_5_VLForConditionalGeneration` (upgrade transformers >= 4.49 on GPU host).",
            )
        if self.adapter_path and not os.path.exists(self.adapter_path):
            return False, f"LoRA adapter path not found: '{self.adapter_path}'."
        if self.adapter_path:
            try:
                import peft  # noqa: F401
            except ImportError:
                return False, "`peft` is required to load the QLoRA adapter."
        return True, f"Ready on {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)."

    def load(self) -> None:
        if self._model is not None:
            return
        ok, msg = self.is_available()
        if not ok:
            raise RuntimeError(msg)

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(
            self.base_model_id,
            max_pixels=VLM_MAX_PIXELS,
        )

        load_kwargs: dict = {"device_map": "auto"}
        if self.use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            except ImportError:
                load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = torch.float16

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.base_model_id,
            **load_kwargs,
        )

        if self.adapter_path:
            from peft import PeftModel

            resolved_dir = resolve_adapter_dir(self.adapter_path)
            if not resolved_dir or not os.path.isdir(resolved_dir):
                raise FileNotFoundError(
                    f"Could not resolve LoRA adapter directory from '{self.adapter_path}'."
                )
            model = PeftModel.from_pretrained(model, resolved_dir)

        model.eval()
        self._model = model

        tok = self._processor.tokenizer
        self._fake_token_id = tok.encode("fake", add_special_tokens=False)[0]
        self._real_token_id = tok.encode("real", add_special_tokens=False)[0]

    def _build_inputs(self, image: Image.Image, prompt_text: str) -> dict:
        assert self._processor is not None and self._model is not None
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[chat_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self._model.device)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        text: str,
        generate_explanation: bool = True,
    ) -> PredictionResult:
        t0 = time.perf_counter()
        self.load()
        assert (
            self._model is not None
            and self._processor is not None
            and self._fake_token_id is not None
            and self._real_token_id is not None
        )

        resized_img = prepare_vlm_image(image)
        cls_prompt = format_vlm_prompt(text)
        inputs = self._build_inputs(resized_img, cls_prompt)

        outputs = self._model(**inputs)
        next_logits = outputs.logits[0, -1, :].float()
        pair_logits = torch.stack(
            [next_logits[self._fake_token_id], next_logits[self._real_token_id]]
        )
        probs = torch.softmax(pair_logits, dim=0).cpu()

        prob_fake = float(probs[0].item())
        prob_real = float(probs[1].item())
        pred_label = 0 if prob_fake >= prob_real else 1
        verdict = "FAKE" if pred_label == 0 else "REAL"
        confidence = prob_fake if pred_label == 0 else prob_real

        if generate_explanation:
            explanation = self._generate_short_explanation(
                resized_img, text, verdict, confidence
            )
        else:
            explanation = (
                f"Qwen2.5-VL assigned {confidence:.1%} probability to '{verdict.lower()}' "
                f"over '{'real' if verdict == 'FAKE' else 'fake'}'."
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            label=pred_label,
            verdict=verdict,
            confidence=confidence,
            prob_fake=prob_fake,
            prob_real=prob_real,
            explanation=explanation,
            backend_name=self.name,
            latency_ms=latency_ms,
            details={
                "logit_fake": round(float(pair_logits[0].item()), 4),
                "logit_real": round(float(pair_logits[1].item()), 4),
                "adapter_path": self.adapter_path or "none (zero-shot)",
            },
        )

    @torch.no_grad()
    def _generate_short_explanation(
        self,
        resized_img: Image.Image,
        text: str,
        verdict: str,
        confidence: float,
    ) -> str:
        assert self._model is not None and self._processor is not None
        clean_text = (text or "").strip() or "(empty headline)"
        exp_prompt = (
            f"Post title: {clean_text}\n"
            f"Model verdict: {verdict.lower()} ({confidence:.0%} confidence).\n"
            "In 1-2 short sentences, explain what visual cues in the image and wording "
            "in the headline support or conflict with each other."
        )
        inputs = self._build_inputs(resized_img, exp_prompt)
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = self._model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
        )
        new_tokens = gen_ids[0, prompt_len:]
        explanation = self._processor.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()
        return explanation or f"VLM classified the post as {verdict} ({confidence:.1%})."


class RemoteVLMBackend(VLMBackend):
    """Remote VLM client supporting a Gradio Space / share URL or JSON HTTP endpoint."""

    def __init__(self, endpoint_url: str, timeout: float = 60.0) -> None:
        self.endpoint_url = endpoint_url.strip().rstrip("/")
        self.timeout = timeout
        self._gradio_client = None

    @property
    def name(self) -> str:
        return "Qwen2.5-VL-3B (Remote GPU)"

    def is_available(self) -> tuple[bool, str]:
        if not self.endpoint_url:
            return False, "No Remote VLM URL provided."
        if not (
            self.endpoint_url.startswith("http://")
            or self.endpoint_url.startswith("https://")
            or "/" in self.endpoint_url
        ):
            return False, f"Invalid remote VLM URL: '{self.endpoint_url}'."
        return True, f"Configured remote endpoint: {self.endpoint_url}"

    def predict(
        self,
        image: Image.Image,
        text: str,
        generate_explanation: bool = True,
    ) -> PredictionResult:
        t0 = time.perf_counter()
        ok, msg = self.is_available()
        if not ok:
            raise RuntimeError(msg)

        resized = prepare_vlm_image(image)
        if self.endpoint_url.endswith("/predict") or self.endpoint_url.endswith("/api/vlm_predict"):
            payload = self._call_json_endpoint(resized, text, generate_explanation)
        else:
            payload = self._call_gradio_space(resized, text, generate_explanation)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob_fake = float(payload["prob_fake"])
        prob_real = float(payload["prob_real"])
        pred_label = int(payload.get("label", 0 if prob_fake >= prob_real else 1))
        verdict = str(payload.get("verdict", "FAKE" if pred_label == 0 else "REAL")).upper()
        confidence = float(payload.get("confidence", max(prob_fake, prob_real)))
        explanation = str(payload.get("explanation", "")).strip()

        return PredictionResult(
            label=pred_label,
            verdict=verdict,
            confidence=confidence,
            prob_fake=prob_fake,
            prob_real=prob_real,
            explanation=explanation,
            backend_name=str(payload.get("backend_name", self.name)),
            latency_ms=latency_ms,
            details={"remote_url": self.endpoint_url},
        )

    def _call_json_endpoint(
        self, image: Image.Image, text: str, generate_explanation: bool
    ) -> dict:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        resp = requests.post(
            self.endpoint_url,
            json={
                "image_b64": img_b64,
                "text": text,
                "generate_explanation": generate_explanation,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _call_gradio_space(
        self, image: Image.Image, text: str, generate_explanation: bool
    ) -> dict:
        from gradio_client import Client, handle_file

        if self._gradio_client is None:
            self._gradio_client = Client(self.endpoint_url)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name
            image.save(tmp_path, format="JPEG", quality=90)
            result = self._gradio_client.predict(
                handle_file(tmp_path),
                text,
                generate_explanation,
                api_name="/predict",
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        if isinstance(result, dict):
            return result
        if isinstance(result, (list, tuple)) and len(result) >= 4:
            # Expected tuple from space_app.py API: (verdict, confidence, explanation, json_dict)
            if isinstance(result[3], dict):
                return result[3]
            verdict = str(result[0]).upper()
            conf = float(result[1])
            return {
                "label": 0 if verdict == "FAKE" else 1,
                "verdict": verdict,
                "confidence": conf,
                "prob_fake": conf if verdict == "FAKE" else 1.0 - conf,
                "prob_real": conf if verdict == "REAL" else 1.0 - conf,
                "explanation": str(result[2]),
            }
        raise ValueError(f"Unexpected response format from remote Gradio Space: {result!r}")


def create_vlm_backend(
    mode: Optional[str] = None,
    remote_url: Optional[str] = None,
    adapter_path: Optional[str] = None,
    base_model_id: str = DEFAULT_BASE_MODEL,
) -> VLMBackend:
    """Factory that builds the active VLM backend without crashing on 4 GB laptops."""
    resolved_mode = (mode or os.environ.get("VLM_BACKEND", "auto")).strip().lower()
    resolved_url = (remote_url or os.environ.get("VLM_REMOTE_URL", "")).strip()
    resolved_adapter = adapter_path or find_default_adapter_path()

    if resolved_mode == "none":
        return UnavailableVLMBackend("VLM disabled (running local Baseline only).")

    if resolved_mode == "remote":
        if not resolved_url:
            return UnavailableVLMBackend("Remote mode selected, but no Remote VLM URL was set.")
        return RemoteVLMBackend(resolved_url)

    if resolved_mode == "local":
        backend = LocalQwenVLMBackend(
            base_model_id=base_model_id,
            adapter_path=resolved_adapter,
        )
        ok, reason = backend.is_available()
        return backend if ok else UnavailableVLMBackend(reason)

    # Auto mode: prefer remote URL if configured, otherwise local GPU if sufficient VRAM.
    if resolved_url:
        return RemoteVLMBackend(resolved_url)

    local_backend = LocalQwenVLMBackend(
        base_model_id=base_model_id,
        adapter_path=resolved_adapter,
    )
    ok, reason = local_backend.is_available()
    if ok:
        return local_backend
    return UnavailableVLMBackend(reason)
