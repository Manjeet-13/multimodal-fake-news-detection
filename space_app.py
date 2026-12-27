"""Remote VLM server for Hugging Face Spaces, Kaggle, or Google Colab.

Deploy this file (along with `src/schemas.py`, `src/vlm_backend.py`, and your
`qwen_vl_lora.zip` or `qwen_vl_lora/` folder) on a T4 GPU / HF Space.
Your local laptop's `app.py` can then connect to its URL via `RemoteVLMBackend`.
"""
from __future__ import annotations

import os

import gradio as gr
from PIL import Image

from src.vlm_backend import LocalQwenVLMBackend, find_default_adapter_path

ADAPTER_PATH = find_default_adapter_path()
BASE_MODEL = os.environ.get("VLM_BASE_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")

_vlm = LocalQwenVLMBackend(
    base_model_id=BASE_MODEL,
    adapter_path=ADAPTER_PATH,
    use_4bit=True,
    min_vram_gb=5.5,
)


def predict_vlm_api(
    image: Image.Image | None,
    headline: str,
    generate_explanation: bool = True,
):
    """Predict REAL/FAKE with Qwen2.5-VL-3B and return UI outputs + JSON payload."""
    if image is None:
        raise gr.Error("Please upload an image.")
    res = _vlm.predict(image=image, text=headline, generate_explanation=generate_explanation)
    payload = {
        "label": res.label,
        "verdict": res.verdict,
        "confidence": round(res.confidence, 4),
        "prob_fake": round(res.prob_fake, 4),
        "prob_real": round(res.prob_real, 4),
        "explanation": res.explanation,
        "backend_name": res.backend_name,
        "latency_ms": round(res.latency_ms, 1),
    }
    return (
        res.verdict,
        round(res.confidence, 4),
        res.explanation,
        payload,
    )


def build_space_demo() -> gr.Blocks:
    ok, status_msg = _vlm.is_available()
    with gr.Blocks(title="Qwen2.5-VL Fake News Detector API") as demo:
        gr.Markdown(
            f"## Qwen2.5-VL-3B Fake News Detection Backend\n"
            f"**Status:** {status_msg} | **Adapter:** `{ADAPTER_PATH or 'Zero-Shot'}`"
        )
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Post Image")
                txt_in = gr.Textbox(label="Post Headline / Caption", lines=2)
                exp_chk = gr.Checkbox(value=True, label="Generate short explanation")
                btn = gr.Button("Check", variant="primary")
            with gr.Column():
                verdict_out = gr.Textbox(label="Verdict")
                conf_out = gr.Number(label="Confidence")
                exp_out = gr.Textbox(label="Explanation", lines=3)
                raw_out = gr.JSON(label="API Payload")

        btn.click(
            fn=predict_vlm_api,
            inputs=[img_in, txt_in, exp_chk],
            outputs=[verdict_out, conf_out, exp_out, raw_out],
            api_name="predict",
        )
    return demo


if __name__ == "__main__":
    demo = build_space_demo()
    # In Kaggle/Colab, set GRADIO_SHARE=1 to get a public *.gradio.live URL for your laptop.
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(share=share)
