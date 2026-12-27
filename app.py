"""Multimodal Fake News Detection Demo & Analytics Suite (Gradio).

Works 100% locally in VS Code on a 4 GB RTX 3050 / CPU:
- Tab 1: Live Fake News Detector (Image + Headline -> Verdict, Confidence, Explanation,
         CLIP Alignment, Modality Attribution, Linguistic & Image Forensics, History Log)
- Tab 2: Baseline vs. VLM Benchmark Dashboard (KPIs, Tables, Charts, Confusion Matrices)
- Tab 3: Test-Set Case Explorer (3-way Baseline vs. Zero-Shot VLM vs. QLoRA VLM on Fakeddit)
- Tab 4: Batch Evaluation Export & B.Tech Project Architecture Summary

Run:
    .\\venv\\Scripts\\python.exe app.py
"""
from __future__ import annotations

import html
import os
import tempfile
from typing import Optional

import gradio as gr
import pandas as pd
from PIL import Image

from src.analytics import (
    build_benchmark_tables,
    generate_comparison_chart,
    generate_confidence_figure,
    generate_confusion_matrices_figure,
    load_aligned_test_results,
)
from src.baseline_infer import BaselinePredictor
from src.schemas import PredictionResult, build_image_path
from src.vlm_backend import (
    VLMBackend,
    create_vlm_backend,
    find_default_adapter_path,
)

TEST_CSV_PATH = os.path.join("data", "processed", "test.csv")
IMAGES_DIR = os.path.join("data", "images")
BASELINE_CKPT = "baseline_best.pt"

_baseline = BaselinePredictor(checkpoint_path=BASELINE_CKPT)
_vlm_cache: dict[tuple[str, str, str], VLMBackend] = {}


def _get_vlm_backend(
    backend_mode: str,
    remote_url: str,
    adapter_path: str,
) -> VLMBackend:
    mode_key = (backend_mode or "auto").strip().lower()
    url_key = (remote_url or "").strip()
    adapter_key = (adapter_path or "").strip()
    key = (mode_key, url_key, adapter_key)
    if key not in _vlm_cache:
        _vlm_cache[key] = create_vlm_backend(
            mode=mode_key,
            remote_url=url_key or None,
            adapter_path=adapter_key or None,
        )
    return _vlm_cache[key]


def _render_verdict_card(res: PredictionResult, title: str = "Prediction") -> str:
    is_real = res.label == 1
    accent = "#16a34a" if is_real else "#dc2626"
    bg = "#f0fdf4" if is_real else "#fef2f2"
    border = "#86efac" if is_real else "#fca5a5"
    icon = "REAL" if is_real else "FAKE"
    safe_title = html.escape(title)
    safe_backend = html.escape(res.backend_name)
    safe_exp = html.escape(res.explanation)
    return f"""
    <div style="border: 1.5px solid {border}; background: {bg}; color: #0f172a; border-radius: 12px; padding: 16px; margin-bottom: 10px;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <span style="font-size:0.85rem; color:#475569; font-weight:600;">{safe_title} · {safe_backend}</span>
        <span style="font-size:0.8rem; color:#64748b;">{res.latency_ms:.0f} ms</span>
      </div>
      <div style="display:flex; align-items:baseline; gap:12px; margin: 8px 0;">
        <span style="font-size:1.75rem; font-weight:800; color:{accent}; letter-spacing:0.03em;">{icon}</span>
        <span style="font-size:1.1rem; font-weight:600; color:#1e293b;">Confidence: {res.confidence:.1%}</span>
      </div>
      <div style="font-size:0.85rem; color:#334155; margin-bottom:10px;">
        <span style="color:#334155;">P(FAKE) =</span> <strong style="color:#0f172a;">{res.prob_fake:.1%}</strong>
        &nbsp;|&nbsp;
        <span style="color:#334155;">P(REAL) =</span> <strong style="color:#0f172a;">{res.prob_real:.1%}</strong>
      </div>
      <div style="font-size:0.95rem; color:#0f172a; background:#ffffff; padding:10px 12px; border-radius:8px; border:1px solid #cbd5e1;">
        <strong style="color:#0f172a;">Explanation:</strong> <span style="color:#0f172a;">{safe_exp}</span>
      </div>
    </div>
    """


def _render_notice_card(title: str, message: str) -> str:
    safe_title = html.escape(title)
    safe_msg = html.escape(message)
    return f"""
    <div style="border: 1.5px dashed #94a3b8; background: #f1f5f9; border-radius: 12px; padding: 14px; color: #0f172a; margin-bottom: 10px;">
      <div style="font-weight:700; color:#0f172a; margin-bottom:4px;">{safe_title}</div>
      <div style="font-size:0.9rem; color:#334155;">{safe_msg}</div>
    </div>
    """


def _render_forensics_card(res: PredictionResult) -> str:
    d = res.details or {}
    clip_sim = float(d.get("clip_similarity", 0.0))
    img_prob = float(d.get("image_only_prob", 0.0))
    txt_prob = float(d.get("text_only_prob", 0.0))
    sig = d.get("text_signals", {})
    meta = d.get("image_metadata", {})

    if clip_sim < 0.18:
        align_badge, align_color = "Low Alignment", "#dc2626"
    elif clip_sim < 0.25:
        align_badge, align_color = "Moderate Alignment", "#d97706"
    else:
        align_badge, align_color = "Strong Alignment", "#16a34a"

    align_pct = max(0, min(100, int((clip_sim / 0.40) * 100)))
    hits = ", ".join(sig.get("clickbait_hits", [])) or "None detected"
    exif_label = "Present" if meta.get("has_exif") else "Stripped / None"
    short_flag = "Yes (<4 words)" if sig.get("very_short_caption") else "No"

    return f"""
    <div style="border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; border-radius: 12px; padding: 14px; margin-top: 8px;">
      <div style="font-weight:700; color:#0f172a; margin-bottom:10px; font-size:0.95rem;">
        Multimodal Signal &amp; Forensics Breakdown
      </div>
      <div style="margin-bottom:10px;">
        <div style="display:flex; justify-content:space-between; font-size:0.85rem; color:#334155; margin-bottom:4px;">
          <span>CLIP Image-Headline Alignment</span>
          <strong style="color:{align_color};">{clip_sim:.3f} ({align_badge})</strong>
        </div>
        <div style="background:#e2e8f0; border-radius:999px; height:8px; overflow:hidden;">
          <div style="background:{align_color}; width:{align_pct}%; height:100%;"></div>
        </div>
      </div>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:10px; font-size:0.84rem; color:#334155;">
        <div style="background:#f8fafc; padding:10px; border-radius:8px; border:1px solid #e2e8f0;">
          <div style="font-weight:700; color:#0f172a; margin-bottom:4px;">Modality Attribution ({res.verdict})</div>
          <div>Image-only MLP prob: <strong style="color:#0f172a;">{img_prob:.1%}</strong></div>
          <div>Text-only MLP prob: <strong style="color:#0f172a;">{txt_prob:.1%}</strong></div>
          <div>Combined Fusion prob: <strong style="color:#0f172a;">{res.confidence:.1%}</strong></div>
        </div>
        <div style="background:#f8fafc; padding:10px; border-radius:8px; border:1px solid #e2e8f0;">
          <div style="font-weight:700; color:#0f172a; margin-bottom:4px;">Headline Linguistic Signals</div>
          <div>Length: <strong style="color:#0f172a;">{sig.get('word_count', 0)} words</strong> · Short/vague: <strong style="color:#0f172a;">{short_flag}</strong></div>
          <div>Uppercase: <strong style="color:#0f172a;">{sig.get('uppercase_ratio', 0.0):.0%}</strong> · Exclamations: <strong style="color:#0f172a;">{sig.get('exclamation_count', 0)}</strong></div>
          <div>Clickbait cues: <strong style="color:#0f172a;">{html.escape(hits)}</strong></div>
        </div>
        <div style="background:#f8fafc; padding:10px; border-radius:8px; border:1px solid #e2e8f0;">
          <div style="font-weight:700; color:#0f172a; margin-bottom:4px;">Image Forensics / Metadata</div>
          <div>Resolution: <strong style="color:#0f172a;">{meta.get('width', '?')} × {meta.get('height', '?')} px</strong></div>
          <div>Aspect Ratio: <strong style="color:#0f172a;">{meta.get('aspect_ratio', '?')}</strong> · Format: <strong style="color:#0f172a;">{html.escape(str(meta.get('format', '?')))}</strong></div>
          <div>EXIF Metadata: <strong style="color:#0f172a;">{exif_label}</strong></div>
        </div>
      </div>
    </div>
    """


def check_post(
    image: Optional[Image.Image],
    headline: str,
    model_mode: str,
    vlm_backend_mode: str,
    remote_url: str,
    adapter_path: str,
    generate_vlm_explanation: bool,
    history: Optional[list[list]] = None,
):
    """Run live prediction for the uploaded image and headline."""
    if image is None:
        raise gr.Error("Please upload an image (or select a sample post below).")
    if not (headline or "").strip():
        raise gr.Error("Please enter a post headline / caption.")

    history = list(history or [])
    vlm_mode_map = {
        "Auto": "auto",
        "Remote URL": "remote",
        "Local GPU": "local",
        "Disabled (Baseline Only)": "none",
    }
    resolved_vlm_mode = vlm_mode_map.get(vlm_backend_mode, "auto")

    base_res = _baseline.predict(image=image, text=headline)
    forensics_html = _render_forensics_card(base_res)

    if model_mode == "Baseline (Local CLIP+RoBERTa)":
        conf_dict = {"REAL": base_res.prob_real, "FAKE": base_res.prob_fake}
        cards_html = _render_verdict_card(base_res, title="Model 1") + forensics_html
        history.insert(
            0,
            [
                (headline or "").strip()[:70],
                "Baseline (Local)",
                base_res.verdict,
                f"{base_res.confidence:.1%}",
                f"{base_res.details.get('clip_similarity', 0.0):.2f}",
            ],
        )
        return cards_html, conf_dict, base_res.explanation, history, history

    vlm = _get_vlm_backend(resolved_vlm_mode, remote_url, adapter_path)
    vlm_ok, vlm_status = vlm.is_available()

    if model_mode == "VLM (Qwen2.5-VL-3B)":
        if not vlm_ok:
            notice = _render_notice_card(
                "Remote VLM Not Connected — Showing Local Baseline Fallback",
                f"{vlm_status} See the 'Model Comparison & Analytics' or 'Test-Set Explorer' tabs to inspect the Kaggle Qwen2.5-VL-3B results directly in VS Code.",
            )
            html_out = notice + _render_verdict_card(base_res, title="Fallback · Model 1") + forensics_html
            conf_dict = {"REAL": base_res.prob_real, "FAKE": base_res.prob_fake}
            history.insert(
                0,
                [
                    (headline or "").strip()[:70],
                    "Baseline (Fallback)",
                    base_res.verdict,
                    f"{base_res.confidence:.1%}",
                    f"{base_res.details.get('clip_similarity', 0.0):.2f}",
                ],
            )
            return html_out, conf_dict, base_res.explanation, history, history

        try:
            vlm_res = vlm.predict(
                image=image,
                text=headline,
                generate_explanation=generate_vlm_explanation,
            )
            conf_dict = {"REAL": vlm_res.prob_real, "FAKE": vlm_res.prob_fake}
            cards_html = _render_verdict_card(vlm_res, title="Model 2") + forensics_html
            history.insert(
                0,
                [
                    (headline or "").strip()[:70],
                    "Qwen2.5-VL-3B",
                    vlm_res.verdict,
                    f"{vlm_res.confidence:.1%}",
                    f"{base_res.details.get('clip_similarity', 0.0):.2f}",
                ],
            )
            return cards_html, conf_dict, vlm_res.explanation, history, history
        except Exception as exc:
            notice = _render_notice_card(
                "VLM Request Failed — Showing Local Baseline Fallback",
                str(exc),
            )
            html_out = notice + _render_verdict_card(base_res, title="Fallback · Model 1") + forensics_html
            conf_dict = {"REAL": base_res.prob_real, "FAKE": base_res.prob_fake}
            return html_out, conf_dict, base_res.explanation, history, history

    # Compare Both mode
    cards = [_render_verdict_card(base_res, title="Model 1 (Baseline)")]
    primary_conf = {"REAL": base_res.prob_real, "FAKE": base_res.prob_fake}
    summary_exp = f"[Baseline] {base_res.explanation}"
    logged_model = "Baseline (Local)"
    logged_verdict = base_res.verdict
    logged_conf = base_res.confidence

    if vlm_ok:
        try:
            vlm_res = vlm.predict(
                image=image,
                text=headline,
                generate_explanation=generate_vlm_explanation,
            )
            cards.append(_render_verdict_card(vlm_res, title="Model 2 (VLM)"))
            primary_conf = {"REAL": vlm_res.prob_real, "FAKE": vlm_res.prob_fake}
            summary_exp = f"[VLM] {vlm_res.explanation}\n\n[Baseline] {base_res.explanation}"
            logged_model = "Compare (VLM + Base)"
            logged_verdict = f"{vlm_res.verdict} / {base_res.verdict}"
            logged_conf = vlm_res.confidence
        except Exception as exc:
            cards.append(_render_notice_card("Model 2 (VLM) Error", str(exc)))
    else:
        cards.append(
            _render_notice_card(
                "Model 2 (Remote VLM) Not Connected",
                f"{vlm_status} Use the 'Test-Set Explorer' tab to inspect pre-computed Kaggle QLoRA vs. Baseline predictions offline.",
            )
        )

    cards.append(forensics_html)
    history.insert(
        0,
        [
            (headline or "").strip()[:70],
            logged_model,
            logged_verdict,
            f"{logged_conf:.1%}",
            f"{base_res.details.get('clip_similarity', 0.0):.2f}",
        ],
    )
    return "\n".join(cards), primary_conf, summary_exp, history, history


def clear_history():
    return [], []


def update_vlm_status(vlm_backend_mode: str, remote_url: str, adapter_path: str) -> str:
    """Return a status string for the current VLM backend configuration."""
    vlm_mode_map = {
        "Auto": "auto",
        "Remote URL": "remote",
        "Local GPU": "local",
        "Disabled (Baseline Only)": "none",
    }
    vlm = _get_vlm_backend(
        vlm_mode_map.get(vlm_backend_mode, "auto"),
        remote_url,
        adapter_path,
    )
    ok, msg = vlm.is_available()
    badge = "Connected / Ready" if ok else "Baseline-Only Local Mode"
    return f"**VLM Status ({badge}):** {msg}"


def load_sample_examples(limit_per_class: int = 3) -> list[list]:
    """Load real and fake sample posts from `data/processed/test.csv` using `<id>.jpg`."""
    if not os.path.exists(TEST_CSV_PATH):
        return []
    df = pd.read_csv(TEST_CSV_PATH)
    examples: list[list] = []
    for target_label in (0, 1):
        sub = df[df["label"] == target_label]
        count = 0
        for _, row in sub.iterrows():
            img_path = build_image_path(str(row["id"]), IMAGES_DIR)
            if os.path.exists(img_path):
                examples.append([img_path, str(row["text"])])
                count += 1
                if count >= limit_per_class:
                    break
    return examples


def _build_kpi_banner_html() -> str:
    data = load_aligned_test_results()
    m = data["metrics"]
    ag = data["agreement"]
    base_acc = m["baseline"]["accuracy"]
    base_f1 = m["baseline"]["macro_f1"]
    zs_acc = m["zeroshot"]["accuracy"] if "zeroshot" in m else 0.6841
    ft_acc = m["finetuned"]["accuracy"] if "finetuned" in m else 0.0
    ft_f1 = m["finetuned"]["macro_f1"] if "finetuned" in m else 0.0
    delta_acc = (ft_acc - base_acc) * 100
    rescued = ag.get("vlm_rescued", 0)
    both_ok = ag.get("both_correct", 0)

    return f"""
    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin-bottom:14px;">
      <div style="background:#eff6ff; border:1.5px solid #93c5fd; border-radius:12px; padding:14px; color:#0f172a;">
        <div style="font-size:0.8rem; font-weight:700; color:#1d4ed8;">MODEL 1 · LOCAL BASELINE</div>
        <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin:4px 0;">{base_acc:.2%}</div>
        <div style="font-size:0.85rem; color:#334155;">Macro-F1: <strong style="color:#0f172a;">{base_f1:.2%}</strong> · CLIP+RoBERTa</div>
      </div>
      <div style="background:#fffbeb; border:1.5px solid #fcd34d; border-radius:12px; padding:14px; color:#0f172a;">
        <div style="font-size:0.8rem; font-weight:700; color:#b45309;">MODEL 2a · VLM ZERO-SHOT</div>
        <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin:4px 0;">{zs_acc:.2%}</div>
        <div style="font-size:0.85rem; color:#334155;">Qwen2.5-VL-3B without fine-tuning</div>
      </div>
      <div style="background:#f0fdf4; border:1.5px solid #86efac; border-radius:12px; padding:14px; color:#0f172a;">
        <div style="font-size:0.8rem; font-weight:700; color:#15803d;">MODEL 2b · VLM QLORA (FULL)</div>
        <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin:4px 0;">{ft_acc:.2%} <span style="font-size:0.95rem; color:#16a34a;">(+{delta_acc:.2f}%)</span></div>
        <div style="font-size:0.85rem; color:#334155;">Macro-F1: <strong style="color:#0f172a;">{ft_f1:.2%}</strong> · 7,810 QLoRA</div>
      </div>
      <div style="background:#faf5ff; border:1.5px solid #d8b4fe; border-radius:12px; padding:14px; color:#0f172a;">
        <div style="font-size:0.8rem; font-weight:700; color:#7e22ce;">VLM RESCUE CASES (n=994)</div>
        <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin:4px 0;">{rescued} posts</div>
        <div style="font-size:0.85rem; color:#334155;">VLM right where Baseline failed ({both_ok} both right)</div>
      </div>
    </div>
    """


def _filter_test_cases(filter_mode: str) -> pd.DataFrame:
    df = load_aligned_test_results()["df"].copy()
    if filter_mode == "VLM Fixed Baseline Error" and "ft_pred" in df.columns:
        sub = df[(df["base_pred"] != df["label"]) & (df["ft_pred"] == df["label"])]
    elif filter_mode == "Baseline Fixed VLM Error" and "ft_pred" in df.columns:
        sub = df[(df["base_pred"] == df["label"]) & (df["ft_pred"] != df["label"])]
    elif filter_mode == "Both Correct" and "ft_pred" in df.columns:
        sub = df[(df["base_pred"] == df["label"]) & (df["ft_pred"] == df["label"])]
    elif filter_mode == "Both Wrong" and "ft_pred" in df.columns:
        sub = df[(df["base_pred"] != df["label"]) & (df["ft_pred"] != df["label"])]
    elif filter_mode == "Ground Truth: FAKE (0)":
        sub = df[df["label"] == 0]
    elif filter_mode == "Ground Truth: REAL (1)":
        sub = df[df["label"] == 1]
    else:
        sub = df
    return sub.reset_index(drop=True)


def inspect_test_case(filter_mode: str, index: int):
    """Display one test sample with Ground Truth + Baseline vs. Zero-Shot vs. QLoRA VLM."""
    sub = _filter_test_cases(filter_mode)
    if len(sub) == 0:
        return (
            None,
            "No samples match this filter.",
            _render_notice_card("No Matching Samples", "Try another filter category."),
            f"0 matching samples for '{filter_mode}'",
        )

    safe_idx = max(0, min(int(index), len(sub) - 1))
    row = sub.iloc[safe_idx]
    sample_id = str(row["id"])
    text = str(row["text"])
    true_lbl = int(row["label"])
    true_str = "REAL (1)" if true_lbl == 1 else "FAKE (0)"
    img_path = build_image_path(sample_id, IMAGES_DIR)
    img = Image.open(img_path).convert("RGB") if os.path.exists(img_path) else None

    # Live baseline explanation if image exists
    if img is not None:
        base_res = _baseline.predict(img, text)
        base_pred = base_res.label
        base_conf = base_res.confidence
        base_note = base_res.explanation
    else:
        base_pred = int(row["base_pred"])
        base_conf = float(row["base_conf"])
        base_note = "Pre-computed from test features."

    def _model_box(name: str, subtitle: str, pred: Optional[int], conf: Optional[float], note: str) -> str:
        if pred is None or conf is None or pd.isna(pred):
            return _render_notice_card(name, "Prediction CSV not found.")
        pred_int = int(pred)
        correct = pred_int == true_lbl
        verdict = "REAL" if pred_int == 1 else "FAKE"
        v_color = "#16a34a" if pred_int == 1 else "#dc2626"
        status_bg = "#dcfce7" if correct else "#fee2e2"
        status_fg = "#166534" if correct else "#991b1b"
        status_txt = "CORRECT" if correct else "WRONG"
        return f"""
        <div style="border:1.5px solid #cbd5e1; background:#ffffff; color:#0f172a; border-radius:12px; padding:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
            <strong style="color:#0f172a; font-size:0.95rem;">{html.escape(name)}</strong>
            <span style="background:{status_bg}; color:{status_fg}; font-size:0.75rem; font-weight:800; padding:2px 8px; border-radius:999px;">{status_txt}</span>
          </div>
          <div style="font-size:0.8rem; color:#64748b; margin-bottom:8px;">{html.escape(subtitle)}</div>
          <div style="font-size:1.35rem; font-weight:800; color:{v_color}; margin-bottom:4px;">
            {verdict} <span style="font-size:0.95rem; font-weight:600; color:#1e293b;">({float(conf):.1%})</span>
          </div>
          <div style="font-size:0.82rem; color:#334155;">{html.escape(note)}</div>
        </div>
        """

    zs_pred = row["zs_pred"] if "zs_pred" in row else None
    zs_conf = row["zs_conf"] if "zs_conf" in row else None
    ft_pred = row["ft_pred"] if "ft_pred" in row else None
    ft_conf = row["ft_conf"] if "ft_conf" in row else None

    gt_bg = "#dcfce7" if true_lbl == 1 else "#fee2e2"
    gt_fg = "#166534" if true_lbl == 1 else "#991b1b"
    comparison_html = f"""
    <div style="margin-bottom:10px; padding:10px 14px; border-radius:10px; background:#f8fafc; border:1px solid #cbd5e1; color:#0f172a;">
      <strong style="color:#0f172a;">Sample ID:</strong> <code>{html.escape(sample_id)}</code> &nbsp;|&nbsp;
      <strong style="color:#0f172a;">Ground Truth:</strong>
      <span style="background:{gt_bg}; color:{gt_fg}; font-weight:800; padding:2px 10px; border-radius:999px;">{true_str}</span>
    </div>
    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:10px;">
      {_model_box("Model 1: Local Baseline", "CLIP + RoBERTa + MLP (live)", base_pred, base_conf, base_note)}
      {_model_box("Model 2a: VLM Zero-Shot", "Qwen2.5-VL-3B (preds_zeroshot.csv)", zs_pred, zs_conf, "Pre-trained VLM before fine-tuning.")}
      {_model_box("Model 2b: VLM QLoRA (Full)", "Qwen2.5-VL-3B + LoRA (preds_finetuned_test.csv)", ft_pred, ft_conf, "Fine-tuned on 7,810 Fakeddit posts.")}
    </div>
    """
    info = f"Showing case **{safe_idx + 1} of {len(sub)}** in filter `{filter_mode}`"
    return img, text, comparison_html, info


def next_test_case(filter_mode: str, current_index: int):
    sub = _filter_test_cases(filter_mode)
    nxt = (int(current_index) + 1) % max(len(sub), 1)
    img, text, comp_html, info = inspect_test_case(filter_mode, nxt)
    return nxt, img, text, comp_html, info


def run_batch_test(n_samples: int, seed: int):
    """Run local BaselinePredictor live on N random Fakeddit test samples and export CSV."""
    df = pd.read_csv(TEST_CSV_PATH)
    n = max(1, min(int(n_samples), min(100, len(df))))
    sampled = df.sample(n=n, random_state=int(seed)).reset_index(drop=True)

    rows = []
    correct = 0
    total_ms = 0.0
    for _, row in sampled.iterrows():
        sid = str(row["id"])
        img_path = build_image_path(sid, IMAGES_DIR)
        if not os.path.exists(img_path):
            continue
        img = Image.open(img_path).convert("RGB")
        res = _baseline.predict(img, str(row["text"]))
        true_lbl = int(row["label"])
        is_ok = int(res.label == true_lbl)
        correct += is_ok
        total_ms += res.latency_ms
        rows.append(
            {
                "id": sid,
                "headline": str(row["text"])[:80],
                "ground_truth": "REAL" if true_lbl == 1 else "FAKE",
                "baseline_pred": res.verdict,
                "confidence": round(res.confidence, 4),
                "clip_cosine": res.details.get("clip_similarity", 0.0),
                "correct": "Yes" if is_ok else "No",
            }
        )

    out_df = pd.DataFrame(rows)
    eval_n = max(len(out_df), 1)
    acc = correct / eval_n
    avg_ms = total_ms / eval_n

    tmp_csv = os.path.join(tempfile.gettempdir(), "fakenews_batch_baseline_report.csv")
    out_df.to_csv(tmp_csv, index=False)
    summary = (
        f"**Batch Complete:** Evaluated **{len(out_df)}** posts locally on `{_baseline.device.upper()}` · "
        f"**Accuracy: {acc:.2%}** ({correct}/{len(out_df)}) · **Avg latency: {avg_ms:.1f} ms/post**"
    )
    return summary, out_df, tmp_csv


def build_app() -> gr.Blocks:
    default_adapter = find_default_adapter_path() or ""
    default_remote = os.environ.get("VLM_REMOTE_URL", "")
    initial_status = update_vlm_status("Auto", default_remote, default_adapter)
    sample_examples = load_sample_examples(limit_per_class=3)

    summary_df, per_class_df = build_benchmark_tables()
    kpi_html = _build_kpi_banner_html()
    fig_comp = generate_comparison_chart()
    fig_cm = generate_confusion_matrices_figure()
    fig_conf = generate_confidence_figure()

    init_img, init_txt, init_comp_html, init_info = inspect_test_case(
        "VLM Fixed Baseline Error", 0
    )

    with gr.Blocks(title="Multimodal Fake News Detection (CLIP+RoBERTa & Qwen2.5-VL)") as demo:
        gr.Markdown(
            "# Multimodal Fake News Detection System\n"
            "**Fakeddit 2-Way Benchmark** · Local `CLIP ViT-B/16 + RoBERTa-base` Baseline (`84.51%`) & "
            "`Qwen2.5-VL-3B-Instruct` QLoRA (`88.43%`)"
        )

        with gr.Tabs():
            # ---------------- TAB 1: LIVE CHECK ----------------
            with gr.Tab("1. Live Fake News Detector"):
                history_state = gr.State([])
                with gr.Row():
                    with gr.Column(scale=5):
                        image_input = gr.Image(type="pil", label="Post Image", height=310)
                        text_input = gr.Textbox(
                            label="Post Headline / Caption",
                            placeholder="Type or paste the post title / news headline...",
                            lines=3,
                        )
                        model_mode = gr.Radio(
                            choices=[
                                "Baseline (Local CLIP+RoBERTa)",
                                "VLM (Qwen2.5-VL-3B)",
                                "Compare Both",
                            ],
                            value="Baseline (Local CLIP+RoBERTa)",
                            label="Inference Mode",
                        )
                        check_btn = gr.Button("Check", variant="primary", size="lg")

                        with gr.Accordion("Swappable Remote VLM Settings (Optional)", open=False):
                            vlm_status_md = gr.Markdown(initial_status)
                            vlm_backend_mode = gr.Dropdown(
                                choices=["Auto", "Remote URL", "Local GPU", "Disabled (Baseline Only)"],
                                value="Auto",
                                label="VLM Backend Mode",
                            )
                            remote_url_input = gr.Textbox(
                                value=default_remote,
                                label="Remote VLM URL (Hugging Face Space / Colab / Kaggle share URL)",
                                placeholder="https://your-space.hf.space or https://xxxx.gradio.live",
                            )
                            adapter_path_input = gr.Textbox(
                                value=default_adapter,
                                label="Local LoRA Adapter Path or .zip (for >=6 GB GPU)",
                                placeholder="qwen_vl_lora",
                            )
                            gen_exp_chk = gr.Checkbox(
                                value=True,
                                label="Generate natural-language VLM explanation (when VLM is connected)",
                            )

                    with gr.Column(scale=6):
                        verdict_html = gr.HTML(
                            value=_render_notice_card(
                                "Ready to Check",
                                "Upload an image and enter a headline on the left (or click a sample post below), then press Check.",
                            )
                        )
                        confidence_label = gr.Label(
                            num_top_classes=2,
                            label="Class Confidence Distribution",
                        )
                        explanation_box = gr.Textbox(
                            label="Short Explanation",
                            lines=3,
                            interactive=False,
                        )

                if sample_examples:
                    gr.Markdown("### Quick Sample Posts from Fakeddit Test Set (3 Fake + 3 Real)")
                    gr.Examples(
                        examples=sample_examples,
                        inputs=[image_input, text_input],
                        label="Click any sample to load it",
                    )

                with gr.Accordion("Session Check History Log", open=True):
                    history_table = gr.Dataframe(
                        headers=["Headline", "Model", "Verdict", "Confidence", "CLIP Cosine"],
                        datatype=["str", "str", "str", "str", "str"],
                        interactive=False,
                    )
                    clear_hist_btn = gr.Button("Clear History", size="sm")

                check_btn.click(
                    fn=check_post,
                    inputs=[
                        image_input,
                        text_input,
                        model_mode,
                        vlm_backend_mode,
                        remote_url_input,
                        adapter_path_input,
                        gen_exp_chk,
                        history_state,
                    ],
                    outputs=[
                        verdict_html,
                        confidence_label,
                        explanation_box,
                        history_state,
                        history_table,
                    ],
                )
                clear_hist_btn.click(
                    fn=clear_history,
                    inputs=[],
                    outputs=[history_state, history_table],
                )
                for cfg_input in (vlm_backend_mode, remote_url_input, adapter_path_input):
                    cfg_input.change(
                        fn=update_vlm_status,
                        inputs=[vlm_backend_mode, remote_url_input, adapter_path_input],
                        outputs=[vlm_status_md],
                    )

            # ---------------- TAB 2: BENCHMARK & ANALYTICS ----------------
            with gr.Tab("2. Baseline vs. VLM Comparison"):
                gr.Markdown(
                    "### Quantitative Evaluation on Fakeddit Test Set (`n = 994`)\n"
                    "Directly computed from `baseline_best.pt`, `preds_zeroshot.csv`, and `preds_finetuned_test.csv`."
                )
                gr.HTML(kpi_html)
                gr.Markdown("#### Overall Model Comparison")
                gr.Dataframe(value=summary_df, interactive=False)
                gr.Markdown("#### Per-Class Precision, Recall & F1")
                gr.Dataframe(value=per_class_df, interactive=False)
                gr.Markdown("#### Accuracy, Macro-F1 & Per-Class F1 Visualization")
                gr.Plot(value=fig_comp)
                gr.Markdown("#### Confusion Matrices (Baseline vs. Zero-Shot VLM vs. QLoRA VLM)")
                gr.Plot(value=fig_cm)
                gr.Markdown("#### Prediction Confidence Calibration")
                gr.Plot(value=fig_conf)

            # ---------------- TAB 3: TEST-SET CASE EXPLORER ----------------
            with gr.Tab("3. Test-Set Explorer (VLM vs. Baseline)"):
                gr.Markdown(
                    "### Inspect Real Test Posts: Where Fine-Tuned Qwen2.5-VL-3B Beats the Baseline\n"
                    "Browse the 994 Fakeddit test posts with **live local Baseline inference** alongside "
                    "**Kaggle Zero-Shot & QLoRA VLM predictions** from `preds_zeroshot.csv` and `preds_finetuned_test.csv`."
                )
                with gr.Row():
                    case_filter = gr.Dropdown(
                        choices=[
                            "VLM Fixed Baseline Error",
                            "All Test Samples",
                            "Baseline Fixed VLM Error",
                            "Both Correct",
                            "Both Wrong",
                            "Ground Truth: FAKE (0)",
                            "Ground Truth: REAL (1)",
                        ],
                        value="VLM Fixed Baseline Error",
                        label="Filter Cases",
                    )
                    case_index = gr.Number(value=0, precision=0, label="Sample Index (0-based)")
                    load_case_btn = gr.Button("Load Case", variant="primary")
                    next_case_btn = gr.Button("Next Case ->")

                case_info_md = gr.Markdown(init_info)
                with gr.Row():
                    with gr.Column(scale=4):
                        case_image = gr.Image(value=init_img, type="pil", label="Test Image", height=280)
                    with gr.Column(scale=7):
                        case_text = gr.Textbox(value=init_txt, label="Post Headline", lines=3, interactive=False)
                        case_comp_html = gr.HTML(value=init_comp_html)

                case_filter.change(
                    fn=lambda f: (0, *inspect_test_case(f, 0)),
                    inputs=[case_filter],
                    outputs=[case_index, case_image, case_text, case_comp_html, case_info_md],
                )
                load_case_btn.click(
                    fn=inspect_test_case,
                    inputs=[case_filter, case_index],
                    outputs=[case_image, case_text, case_comp_html, case_info_md],
                )
                next_case_btn.click(
                    fn=next_test_case,
                    inputs=[case_filter, case_index],
                    outputs=[case_index, case_image, case_text, case_comp_html, case_info_md],
                )

            # ---------------- TAB 4: BATCH TEST & ARCHITECTURE ----------------
            with gr.Tab("4. Batch Evaluation & Architecture"):
                gr.Markdown(
                    "### Batch Evaluation Runner (Local Baseline on Test Subset)\n"
                    "Run live local CLIP + RoBERTa inference across a random sample of test posts and export a CSV report."
                )
                with gr.Row():
                    batch_n = gr.Slider(minimum=5, maximum=50, step=5, value=15, label="Number of Test Samples")
                    batch_seed = gr.Number(value=42, precision=0, label="Random Seed")
                    batch_btn = gr.Button("Run Batch Evaluation", variant="primary")

                batch_summary_md = gr.Markdown("Click **Run Batch Evaluation** to start.")
                batch_table = gr.Dataframe(interactive=False)
                batch_csv_file = gr.File(label="Download Batch Report (CSV)")

                batch_btn.click(
                    fn=run_batch_test,
                    inputs=[batch_n, batch_seed],
                    outputs=[batch_summary_md, batch_table, batch_csv_file],
                )

                gr.Markdown(
                    """
### System Architecture & Engineering Design (B.Tech CSE Project)

- **Dataset (`Fakeddit 2-Way Subset`)**: `7,810` train / `961` validation / `994` test image-headline pairs (`0 = FAKE`, `1 = REAL`).
- **Model 1 — Feature-Fusion Baseline (Local, RTX 3050 4 GB VRAM)**:
  - Frozen `openai/clip-vit-base-patch16` image encoder (512-d L2-normalized) + frozen `roberta-base` `[CLS]` text encoder (768-d, `max_length=64`).
  - Concatenated 1280-d vector fed into a 3-layer Fusion MLP (`1280 -> 512 -> 128 -> 2`), achieving **84.51% accuracy** (`0.8429` macro-F1).
  - Augmented with live **CLIP image-headline cosine alignment**, **modality ablation**, **clickbait heuristics**, and **EXIF/resolution inspection**.
- **Model 2 — Vision-Language Model (`Qwen2.5-VL-3B-Instruct + QLoRA`, Kaggle T4 GPU)**:
  - 4-bit NF4 quantization with LoRA (`r=16`, `alpha=32`, `dropout=0.05`) on language-model attention + MLP layers; `thumbnail(448)` + `max_pixels = 256*28*28`.
  - Next-token logit scoring over `"fake"` vs `"real"` improves zero-shot accuracy from **68.41%** -> **81.49%** (1k smoke test) -> **88.43%** (`0.8828` macro-F1) on full fine-tune.
- **Why Hybrid / Swappable Backend?**
  - A 3B VLM exceeds 4 GB local VRAM, so `src/vlm_backend.py` abstracts inference behind `VLMBackend`: local demo runs Model 1 immediately on laptop hardware, surfaces full Model 2 test analytics offline, and seamlessly connects to a remote T4 GPU (`space_app.py`) when available.
"""
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    app.launch(server_name="127.0.0.1", server_port=server_port)
