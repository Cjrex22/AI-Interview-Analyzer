"""
AI Interview Analyzer - Combined Video + Audio Interview Session
Pure black editorial UI; in-browser MediaRecorder + PyAV decode; local Whisper & MediaPipe.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import base64
import datetime
import html as _html
import logging
import tempfile
import time

if os.environ.get("DEBUG_SESSION") == "1":
    logging.basicConfig(level=logging.DEBUG, format="[%(asctime)s %(name)s %(levelname)s] %(message)s")
    for _lg in ("vision", "session_store", "app"):
        logging.getLogger(_lg).setLevel(logging.DEBUG)

logger = logging.getLogger("app")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s %(name)s %(levelname)s] %(message)s")

import streamlit as st

import scoring
import session_store
import ui
import vision
from recorder_component import session_recorder

# ---------------------------------------------------------------------------
# Page config - must be first Streamlit call (no emoji icon)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Interview Analyzer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ui.load_css("styles.css")


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _default_state() -> dict:
    return {
        "models_warmed": False,
        "recorder_reset_nonce": 0,
        "session_live": False,
        "live_event_ids": set(),
        "processed_ids": set(),
        "pending_snapshot": None,
        "session_notice": None,       # (message, tone)
        "report_data": None,
        "transcript_editor": "",
        "transcript": None,           # kept synced for legacy helpers if referenced
    }


for _k, _v in _default_state().items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def reset_interview_state(clear_notice: bool = True, bump_recorder: bool = False) -> None:
    """Clear current session results and optionally reset the browser recorder UI."""
    st.session_state.session_live = False
    st.session_state.pending_snapshot = None
    st.session_state.report_data = None
    st.session_state.transcript_editor = ""
    st.session_state.transcript = None
    if clear_notice:
        st.session_state.session_notice = None
    if bump_recorder:
        st.session_state.recorder_reset_nonce += 1


# ---------------------------------------------------------------------------
# Whisper model (cached - uses "small" int8 on CPU if available, else "base")
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_whisper():
    try:
        from faster_whisper import WhisperModel

        for model_name in ("small", "base"):
            try:
                model = WhisperModel(model_name, device="cpu", compute_type="int8")
                return model, f"faster-whisper {model_name} (cpu, int8)"
            except Exception:
                continue
    except ImportError:
        pass

    try:
        import whisper

        return whisper.load_model("base"), "openai-whisper base"
    except ImportError:
        return None, "unavailable"


@st.cache_resource(show_spinner=False)
def warmup_models() -> dict:
    """Preload MediaPipe, Whisper, and MiniLM on app start so post-stop scoring never stalls."""
    det = vision.warm_detector_assets()
    w_model, w_lbl = load_whisper()
    emb = scoring._load_embedder()
    return {"detectors": det, "whisper": w_lbl if w_model else "unavailable", "embedder": emb is not None}


# ---------------------------------------------------------------------------
# Helpers preserved for backwards compatibility with unit tests
# ---------------------------------------------------------------------------
def format_wpm_display(word_count: int, speech_duration_s: float | None) -> tuple[str, float | None]:
    """Enforce Voice gate for WPM display ('n/a' below gate, 'short sample' for 6-10s)."""
    if not speech_duration_s or word_count < scoring.MIN_VOICE_WORDS or speech_duration_s < scoring.MIN_VOICE_SPEECH_SECONDS:
        return "n/a", None
    wpm_val = round((word_count / speech_duration_s) * 60.0, 1)
    if speech_duration_s < scoring.VOICE_SHORT_SAMPLE_SECONDS:
        return f"{wpm_val:.0f} (short sample)", wpm_val
    return f"{wpm_val:.0f}", wpm_val


# ---------------------------------------------------------------------------
# PDF report generator (white background, black text, grayscale matplotlib timeline)
# ---------------------------------------------------------------------------
def _render_pdf_timeline_png(timeline: dict | None) -> str | None:
    """Render monochrome grayscale timeline image for PDF embedding."""
    if not timeline or timeline.get("n_bins", 0) <= 0:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_bins = int(timeline["n_bins"])
    speech = timeline.get("speech_activity") or [0] * n_bins
    eye_rates = timeline.get("eye_contact_rate") or [None] * n_bins
    fillers = timeline.get("filler_markers") or []
    sw = timeline.get("speech_window")

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 2.1), sharex=True, dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    xs = [b + 0.5 for b in range(n_bins)]

    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_color("#CCCCCC")
        ax.tick_params(colors="#555555", labelsize=7)
        if sw and len(sw) == 2 and sw[0] is not None:
            ax.axvspan(float(sw[0]), float(sw[1]), color="#F0F0F0", zorder=0)
            ax.axvline(float(sw[0]), color="#777777", linestyle="--", linewidth=0.7, zorder=1)
            ax.axvline(float(sw[1]), color="#777777", linestyle="--", linewidth=0.7, zorder=1)

    # Row 1: Speech activity
    axes[0].bar(xs, speech, width=0.82, color="#111111", zorder=2)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_yticks([])
    axes[0].set_ylabel("Speech", fontsize=7.5, color="#333333", rotation=0, labelpad=34, va="center")

    # Row 2: Eye contact per second
    eye_vals = [float(r) if r is not None else 0.0 for r in eye_rates]
    eye_cols = ["#222222" if (r is not None and r >= 0.60) else "#888888" for r in eye_rates]
    axes[1].bar(xs, eye_vals, width=0.82, color=eye_cols, zorder=2)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_yticks([])
    axes[1].set_ylabel("Eye", fontsize=7.5, color="#333333", rotation=0, labelpad=34, va="center")

    # Row 3: Filler ticks (grayscale)
    if fillers:
        ft = [float(f["t"]) for f in fillers]
        axes[2].vlines(ft, 0.15, 0.85, colors="#000000", linewidth=1.4, zorder=3)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_yticks([])
    axes[2].set_ylabel("Fillers", fontsize=7.5, color="#333333", rotation=0, labelpad=34, va="center")
    axes[2].set_xlim(0, n_bins)
    axes[2].set_xlabel("Session time (s)", fontsize=7.5, color="#555555")

    plt.tight_layout(h_pad=0.35)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        png_path = tf.name
    fig.savefig(png_path, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)
    return png_path


def generate_pdf(report_data: dict) -> str:
    """Generate clean white/black editorial PDF report with grayscale timeline and exclusions."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        path = f.name

    tl_png = _render_pdf_timeline_png(report_data.get("timeline"))
    try:
        doc = SimpleDocTemplate(
            path,
            pagesize=A4,
            leftMargin=22 * mm,
            rightMargin=22 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
        )

        style_title = ParagraphStyle(
            "TitleMono", fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.black, spaceAfter=4
        )
        style_meta = ParagraphStyle(
            "MetaMono", fontName="Helvetica", fontSize=9, leading=13, textColor=colors.HexColor("#555555"), spaceAfter=2
        )
        style_h2 = ParagraphStyle(
            "HeadingMono", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=colors.HexColor("#555555"),
            spaceBefore=12, spaceAfter=5
        )
        style_score = ParagraphStyle(
            "ScoreMono", fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=colors.black, spaceAfter=2
        )
        style_body = ParagraphStyle(
            "BodyMono", fontName="Helvetica", fontSize=9.5, leading=14, textColor=colors.black, spaceAfter=4
        )

        story = [
            Paragraph("AI Interview Analyzer - Performance Report", style_title),
            Paragraph(f"Generated: {_html.escape(report_data['timestamp'])}", style_meta),
            Paragraph(f"Question: {_html.escape(report_data['question'])}", style_meta),
            Spacer(1, 6),
            HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CCCCCC")),
            Spacer(1, 8),
        ]

        overall = report_data.get("overall_score")
        gate_reason = report_data.get("gate_reason")
        if gate_reason or overall is None:
            score_txt = f"Not Scored - {gate_reason or 'Insufficient data'}"
        else:
            score_txt = f"{overall:.1f} / 100"

        story.append(Paragraph("OVERALL SCORE", style_h2))
        story.append(Paragraph(_html.escape(score_txt), style_score))

        comps = report_data.get("components", [])
        excluded = report_data.get("excluded_components", [])
        weight_bits = []
        if comps and overall is not None:
            total_w = sum(w for _, _, w in comps) or 1.0
            weight_bits.extend(f"{lbl} ({round(w / total_w * 100)}%): {sc:.1f}/100" for lbl, sc, w in comps)
        if excluded:
            weight_bits.extend(f"{lbl} excluded" for lbl, _r in excluded)
        if weight_bits:
            story.append(Paragraph(_html.escape("  |  ".join(weight_bits)), style_meta))

        if excluded:
            story.append(Paragraph("EXCLUDED COMPONENTS", style_h2))
            ex_rows = [["Component", "Exclusion Reason"]] + [
                [str(lbl), Paragraph(_html.escape(str(rsn)), style_body)] for lbl, rsn in excluded
            ]
            etbl = Table(ex_rows, colWidths=[35 * mm, 131 * mm], hAlign="LEFT")
            etbl.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#555555")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.HexColor("#CCCCCC")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(etbl)

        if tl_png and os.path.exists(tl_png):
            story.append(Paragraph("SESSION TIMELINE", style_h2))
            story.append(Image(tl_png, width=166 * mm, height=48 * mm))
            sw = (report_data.get("timeline") or {}).get("speech_window")
            if sw and sw[0] is not None:
                story.append(Paragraph(f"Answer speech window: {sw[0]:.1f} s to {sw[1]:.1f} s", style_meta))

        combined = report_data.get("combined_insights") or []
        if combined:
            story.append(Paragraph("COMBINED AUDIO AND VIDEO INSIGHTS", style_h2))
            for ci in combined:
                story.append(Paragraph(f"- {_html.escape(ci)}", style_body))

        am = report_data.get("answer_metrics") or {}
        if am and am.get("relevance") is not None:
            story.append(Paragraph("ANSWER RUBRIC BREAKDOWN", style_h2))
            ev = am.get("evidence", {})
            rubric_rows = [
                ["Part", "Score", "Evidence"],
                ["Relevance", f"{am['relevance']:.1f} / 35", Paragraph(_html.escape(ev.get("relevance", "")), style_body)],
                ["Depth", f"{am['depth']:.1f} / 25", Paragraph(_html.escape(ev.get("depth", "")), style_body)],
                ["Structure", f"{am['structure']:.1f} / 20", Paragraph(_html.escape(ev.get("structure", "")), style_body)],
                ["Clarity", f"{am['clarity']:.1f} / 20", Paragraph(_html.escape(ev.get("clarity", "")), style_body)],
            ]
            rtbl = Table(rubric_rows, colWidths=[28 * mm, 24 * mm, 114 * mm], hAlign="LEFT")
            rtbl.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#555555")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.HexColor("#CCCCCC")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(rtbl)

        metrics = report_data.get("metrics", {})
        if metrics:
            story.append(Paragraph("HOW THIS WAS SCORED (RAW INPUTS)", style_h2))
            table_data = [["Input / Metric", "Value"]] + [
                [str(k), Paragraph(_html.escape(str(v)), style_body)] for k, v in metrics.items()
            ]
            tbl = Table(table_data, colWidths=[68 * mm, 98 * mm], hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#555555")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.HexColor("#CCCCCC")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(tbl)

        story.append(Paragraph("TRANSCRIPT", style_h2))
        transcript = report_data.get("active_transcript") or report_data.get("transcript") or "(no transcript)"
        story.append(Paragraph(_html.escape(transcript), style_body))
        if report_data.get("transcript_edited"):
            story.append(Paragraph("Transcript edited by user before scoring.", style_meta))

        for heading, items in [
            ("STRENGTHS", report_data.get("strengths", [])),
            ("AREAS TO IMPROVE", report_data.get("improvements", [])),
        ]:
            if items:
                story.append(Paragraph(heading, style_h2))
                for item in items:
                    story.append(Paragraph(f"- {_html.escape(item)}", style_body))

        doc.build(story)
        return path
    finally:
        if tl_png and os.path.exists(tl_png):
            try:
                os.unlink(tl_png)
            except OSError:
                pass


# ===========================================================================
# MAIN UI
# ===========================================================================
st.markdown(
    """
    <div class="app-header">
      <h1 class="app-title">AI Interview Analyzer</h1>
      <div class="app-subtitle">Combined video and audio interview evaluation</div>
    </div>
    """,
    unsafe_allow_html=True,
)

step_slot = st.empty()

# Preload detector, Whisper, and embedder models on initial load
if not st.session_state.models_warmed:
    _warm_slot = st.empty()
    _warm_slot.markdown(ui.preparing_models_banner("Preparing models"), unsafe_allow_html=True)
    warmup_models()
    st.session_state.models_warmed = True
    _warm_slot.empty()

# ---------------------------------------------------------------------------
# Single-session capture section: Question + In-Browser MediaRecorder
# ---------------------------------------------------------------------------
st.markdown('<div class="section-label">Interview Question</div>', unsafe_allow_html=True)
selected_question = st.selectbox(
    "Interview question",
    scoring.QUESTIONS,
    label_visibility="collapsed",
)

st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-label">Interview Session</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="body-muted">Camera and microphone record together, stop together, and are analyzed and scored after you stop.</div>',
    unsafe_allow_html=True,
)

recorder_event = session_recorder(
    key="interview_recorder",
    reset_nonce=int(st.session_state.recorder_reset_nonce),
    max_duration_s=180,
)

progress_slot = st.empty()


def _run_whisper_transcribe(wav_path: str, question: str, pcm_16k):
    return session_store.transcribe_wav_file(
        wav_path, question, model_tuple=load_whisper(), pcm_16k=pcm_16k
    )


if isinstance(recorder_event, dict):
    ev_id = str(recorder_event.get("id") or "")
    ev_type = str(recorder_event.get("event") or "")

    if ev_type == "live" and ev_id and ev_id not in st.session_state.live_event_ids:
        st.session_state.live_event_ids.add(ev_id)
        st.session_state.session_live = True
        st.session_state.report_data = None
        st.session_state.session_notice = None
        logger.info("[live] id=%s audio_only=%s", ev_id, bool(recorder_event.get("audio_only")))

    elif ev_type == "error" and session_store.should_process_event(recorder_event, st.session_state.processed_ids):
        st.session_state.processed_ids.add(ev_id)
        st.session_state.session_live = False
        headline, detail = session_store.map_recorder_error(recorder_event)
        part = str(recorder_event.get("part") or "").lower()
        tone = "warn" if part in ("cancelled", "empty_recording") else "bad"
        st.session_state.session_notice = (f"{headline} {detail}".strip(), tone)
        logger.warning("[recorder_error] id=%s part=%s name=%s msg=%s", ev_id, part, recorder_event.get("name"), headline)

    elif ev_type == "stopped" and session_store.should_process_event(recorder_event, st.session_state.processed_ids):
        st.session_state.processed_ids.add(ev_id)
        st.session_state.session_live = False

        mime = str(recorder_event.get("mime") or "video/webm")
        duration_ms = recorder_event.get("duration_ms")
        audio_only = bool(recorder_event.get("audio_only"))
        cam_note = str(recorder_event.get("cam_note") or "").strip()
        b64_str = recorder_event.get("b64") or ""

        step_order = ["Decoding recording", "Analyzing video", "Transcribing", "Scoring", "Building report"]

        def _on_progress(step_name: str) -> None:
            idx = step_order.index(step_name) if step_name in step_order else -1
            done = step_order[:idx] if idx > 0 else []
            progress_slot.markdown(ui.pipeline_progress_card(step_name, done), unsafe_allow_html=True)

        if not b64_str:
            logger.error("[stop] id=%s received empty base64 payload", ev_id)
            st.session_state.session_notice = (
                "No media data arrived from the browser. Check camera and microphone permissions and try again.",
                "bad",
            )
        else:
            raw_bytes = b""
            decode_b64_err: str | None = None
            try:
                raw_bytes = base64.b64decode(b64_str, validate=False)
            except Exception as exc:
                logger.exception("[stop] base64 decode failed for id=%s: %s", ev_id, exc)
                decode_b64_err = f"Could not read recorded upload: {exc}"

            if decode_b64_err:
                st.session_state.session_notice = (decode_b64_err, "bad")
            else:
                logger.info(
                    "[stop] id=%s size=%d bytes mime=%s client_duration_ms=%s audio_only=%s",
                    ev_id,
                    len(raw_bytes),
                    mime,
                    duration_ms,
                    audio_only,
                )
                suffix = session_store.mime_to_extension(mime)
                tmp_path = ""
                try:
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                        tf.write(raw_bytes)
                        tmp_path = tf.name

                    snap, dec_err = session_store.decode_recording_to_snapshot(
                        tmp_path,
                        mime=mime,
                        duration_ms=duration_ms,
                        audio_only=audio_only,
                        progress_cb=_on_progress,
                    )
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        if os.environ.get("DEBUG_SESSION") == "1":
                            logger.info("[debug_session] Keeping recorded file at %s", tmp_path)
                        else:
                            os.unlink(tmp_path)

                if dec_err or snap is None:
                    progress_slot.empty()
                    st.session_state.report_data = None
                    st.session_state.session_notice = (dec_err or "Could not decode recorded audio/video.", "bad")
                else:
                    st.session_state.pending_snapshot = snap
                    result = session_store.analyze_session(
                        snap,
                        question=selected_question,
                        transcribe_fn=_run_whisper_transcribe,
                        status_cb=_on_progress,
                    )
                    progress_slot.empty()
                    if result["status"] != "ok":
                        st.session_state.report_data = result
                        st.session_state.session_notice = (
                            result.get("error") or "No speech detected, so there is nothing to score.",
                            "warn",
                        )
                    else:
                        st.session_state.report_data = result
                        st.session_state.transcript = result["raw_transcript"]
                        st.session_state.transcript_editor = result["active_transcript"]
                        st.session_state.session_notice = (
                            (f"{cam_note} Visual excluded: no camera.".strip(), "warn")
                            if (audio_only and cam_note)
                            else None
                        )

active_report = st.session_state.report_data
has_report_done = bool(active_report and active_report.get("status") == "ok")
active_step = 3 if has_report_done else (2 if st.session_state.session_live else 1)
step_slot.markdown(ui.step_indicator(active_step), unsafe_allow_html=True)

if st.session_state.session_notice:
    msg_txt, msg_tone = st.session_state.session_notice
    st.markdown(ui.notice_banner(msg_txt, tone=msg_tone), unsafe_allow_html=True)

if active_report is not None or st.session_state.session_notice:
    if st.button("New session", key="new_session_btn", type="secondary"):
        reset_interview_state(clear_notice=True, bump_recorder=True)
        st.rerun()


# ---------------------------------------------------------------------------
# Combined Report (Exact Step 4 Order)
# ---------------------------------------------------------------------------
if active_report and active_report.get("status") == "ok":
    st.markdown('<hr class="hairline-rule">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Performance Report</div>', unsafe_allow_html=True)

    overall = active_report["overall_score"]
    components = active_report["components"]
    excluded = active_report["excluded_components"]
    gate_reason = active_report["gate_reason"]

    # 1. Overall score with weights used and excluded components with reasons
    st.markdown(
        ui.score_block(overall, components, excluded=excluded, gate_reason=gate_reason),
        unsafe_allow_html=True,
    )

    # 2. Component bars (Answer, Voice, Visual)
    st.markdown(
        ui.breakdown_bars_card([
            ("Answer", active_report.get("answer_score")),
            ("Voice", active_report.get("voice_score")),
            ("Visual", active_report.get("visual_score")),
        ]),
        unsafe_allow_html=True,
    )

    # 3. Session timeline
    tl_html = ui.session_timeline_card(active_report.get("timeline"))
    if tl_html:
        st.markdown(tl_html, unsafe_allow_html=True)

    # 4. Combined audio & video insights (>= 3 s per segment only)
    ci_html = ui.combined_insights_card(active_report.get("combined_insights") or [])
    if ci_html:
        st.markdown(ci_html, unsafe_allow_html=True)

    # 5. Answer rubric, voice metrics, windowed visual metrics, and editable transcript
    am = active_report.get("answer_metrics")
    if am and am.get("relevance") is not None:
        st.markdown(ui.rubric_breakdown_card(am), unsafe_allow_html=True)
        st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)

    r1, r2 = st.columns(2, gap="large")
    vd = active_report.get("visual_data")
    vm = active_report.get("voice_metrics")
    sw = active_report.get("speech_window")
    sw_label = f"{sw[0]:.1f} s to {sw[1]:.1f} s" if (sw and sw[0] is not None) else "n/a"

    with r1:
        if vd:
            vis_rows = [
                ("Answer Window", sw_label),
                ("Frames with Face", f"{vd.get('face_frames', 0)} / {vd.get('total_analyzed', 0)} ({scoring.fmt_pct(vd.get('face_pct_raw', vd.get('face_pct', 0)))})"),
                ("Eye Contact", scoring.fmt_pct(vd.get("contact_pct_raw", vd.get("contact_pct", 0)))),
                ("Looking Down", scoring.fmt_pct(vd.get("looking_down_pct_raw", vd.get("looking_down_pct", 0)))),
                ("Head Centered", scoring.fmt_pct(vd.get("head_pct_raw", vd.get("head_pct", 0)))),
                ("Low Light / Backlit", scoring.fmt_pct(vd.get("low_light_pct_raw", vd.get("low_light_pct", 0)))),
            ]
            st.markdown(ui.metric_card("Visual Metrics (during your answer)", vis_rows), unsafe_allow_html=True)
        else:
            st.markdown(
                ui.metric_card(
                    "Visual Metrics (during your answer)",
                    [],
                    empty_text=active_report.get("visual_error") or "Visual excluded: no camera",
                ),
                unsafe_allow_html=True,
            )

    with r2:
        av_rows = [
            ("Words Spoken", str(active_report.get("word_count", 0))),
            ("Speech Duration", f"{active_report.get('speech_duration_s') or 0:.1f} s (session {active_report.get('session_duration_s') or 0:.1f} s)"),
        ]
        if vm and not vm.get("gated"):
            pace_val = vm["pace"]["value"] + (" (short sample)" if vm.get("short_sample") else "")
            av_rows.append(("Pace (speech-only)", f"{pace_val} ({vm['pace']['points']:.1f}/{vm['pace']['max']:.0f})"))
            av_rows.append(("Fillers", f"{vm['fillers']['value']} ({vm['fillers']['points']:.1f}/{vm['fillers']['max']:.0f})"))
            av_rows.append(("Internal Pauses", f"{vm['pauses']['value']}, longest {active_report.get('longest_pause_s') or 0:.1f} s ({vm['pauses']['points']:.1f}/{vm['pauses']['max']:.0f})"))
            av_rows.append(("Voice Score", f"{active_report['voice_score']:.1f}/100"))
        elif vm and vm.get("gated"):
            av_rows.append(("Speaking Rate", "n/a"))
            av_rows.append(("Voice Score", vm.get("gate_reason") or "Not enough speech to score"))
        if active_report.get("answer_score") is not None:
            av_rows.append(("Answer Score", f"{active_report['answer_score']:.1f}/100"))

        st.markdown(ui.metric_card("Answer and Voice Metrics", av_rows), unsafe_allow_html=True)

    st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)
    wpm_disp, _ = format_wpm_display(
        active_report.get("word_count", 0),
        active_report.get("speech_duration_s"),
    )
    st.markdown(
        ui.transcript_card(
            active_report["active_transcript"],
            active_report["word_count"],
            wpm_disp,
            active_report.get("filler_counts") or {},
            show_metrics=True,
            word_items=active_report.get("word_items"),
            transcript_edited=bool(active_report.get("transcript_edited")),
            conf_threshold=scoring.WORD_LOW_CONFIDENCE_THRESHOLD,
        ),
        unsafe_allow_html=True,
    )

    st.markdown('<div style="height:0.85rem"></div>', unsafe_allow_html=True)
    st.text_area("Edit transcript before re-scoring", key="transcript_editor", height=100)
    if st.button("Re-score", key="rescore_btn", type="secondary"):
        snap_reuse = st.session_state.pending_snapshot
        if snap_reuse is not None:
            edited_txt = (st.session_state.get("transcript_editor") or "").strip()
            new_rep = session_store.analyze_session(
                snap_reuse,
                question=selected_question,
                override_transcript=edited_txt,
                cached_asr=active_report.get("cached_asr"),
            )
            st.session_state.report_data = new_rep
            st.rerun()

    st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)

    # 6. Strengths and areas to improve
    s_col, i_col = st.columns(2, gap="large")
    with s_col:
        st.markdown(
            ui.insight_list("Strengths", active_report.get("strengths") or [], tone="good"),
            unsafe_allow_html=True,
        )
    with i_col:
        st.markdown(
            ui.insight_list("Areas to Improve", active_report.get("improvements") or [], tone="warn"),
            unsafe_allow_html=True,
        )

    # 7. "How this was scored" (collapsed)
    whole_vd = active_report.get("whole_visual_data")
    whole_snap = active_report.get("whole_visual_snap")
    offset_s = active_report.get("clock_offset_s")
    offset_str = f"{offset_s:+.3f} s" if offset_s is not None else "n/a"

    with st.expander("How this was scored", expanded=False):
        raw_rows = [
            ("Nominal Weights", "Answer 45% / Visual 30% / Voice 25% (re-normalized across valid components)"),
            ("Answer Gate", f">= {scoring.MIN_ANSWER_WORDS} words AND >= {scoring.MIN_ANSWER_SPEECH_SECONDS:.0f} s speech"),
            ("Voice Gate", f">= {scoring.MIN_VOICE_WORDS} words AND >= {scoring.MIN_VOICE_SPEECH_SECONDS:.0f} s speech"),
            ("Visual Gate", f">= {scoring.MIN_VISUAL_FACE_FRAMES} frames with a detectable face inside answer window"),
            ("Transcript Model", str(active_report.get("model_label", "unknown"))),
            ("Transcript Edited", "Yes" if active_report.get("transcript_edited") else "No"),
            ("Raw Word Count (STT)", str(active_report.get("raw_word_count", 0))),
            ("Normalized Word Count", str(active_report.get("word_count", 0))),
            ("Unique Words / Sentences", f"{active_report.get('unique_words', 0)} unique / {active_report.get('sentence_count', 0)} sentences"),
            ("Session / Audio / Speech", f"{active_report.get('session_duration_s', 0):.2f} s session / {active_report.get('audio_duration_s', 0):.2f} s audio / {active_report.get('speech_duration_s', 0):.2f} s speech"),
            ("Answer Speech Window", sw_label),
            ("Audio vs Video Clock Offset", offset_str),
            ("Pause Ratio / Longest", f"{(active_report.get('pause_ratio') or 0.0)*100:.1f}% / {active_report.get('longest_pause_s') or 0.0:.2f} s"),
        ]
        if am and am.get("relevance") is not None:
            raw_rows.extend([
                ("Relevance (35 max)", f"{am['relevance']:.1f} | {am['evidence'].get('relevance', '')}"),
                ("Depth (25 max)", f"{am['depth']:.1f} | {am['evidence'].get('depth', '')}"),
                ("Structure (20 max)", f"{am['structure']:.1f} | {am['evidence'].get('structure', '')}"),
                ("Clarity (20 max)", f"{am['clarity']:.1f} | {am['evidence'].get('clarity', '')}"),
            ])
        if vm and not vm.get("gated"):
            raw_rows.extend([
                ("Voice Pace (45 max)", f"{vm['pace']['points']:.1f} ({vm['pace']['value']})"),
                ("Voice Fillers (35 max)", f"{vm['fillers']['points']:.1f} ({vm['fillers']['value']})"),
                ("Voice Pauses (20 max)", f"{vm['pauses']['points']:.1f} ({vm['pauses']['value']})"),
            ])
        if whole_snap:
            w_tot = whole_snap.get("total_analyzed", 0)
            w_face = whole_snap.get("face_frames", 0)
            w_ec = scoring.fmt_pct(whole_vd.get("contact_pct_raw", 0.0)) if whole_vd else "n/a"
            raw_rows.append((
                "Whole-Session Visual",
                f"{w_face} / {w_tot} face frames (eye contact {w_ec})",
            ))
            raw_rows.append(("Visual Detector", str(whole_snap.get("active_detector", "Unknown"))))
        for lbl, rsn in excluded:
            raw_rows.append((f"Excluded: {lbl}", rsn))

        st.markdown(ui.metric_card("Raw Inputs, Weights, and Exclusions", raw_rows), unsafe_allow_html=True)

    # 8. Download PDF
    st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)
    timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf_metrics = {
        "Transcript Model": str(active_report.get("model_label", "unknown")),
        "Transcript Edited": "Yes" if active_report.get("transcript_edited") else "No",
        "Raw Word Count (STT)": active_report.get("raw_word_count", 0),
        "Words Spoken": active_report.get("word_count", 0),
        "Session / Audio / Speech": f"{active_report.get('session_duration_s', 0):.2f} s / {active_report.get('audio_duration_s', 0):.2f} s / {active_report.get('speech_duration_s', 0):.2f} s",
        "Answer Speech Window": sw_label,
        "Audio vs Video Clock Offset": offset_str,
        "Pause Ratio / Longest": f"{(active_report.get('pause_ratio') or 0)*100:.1f}% / {active_report.get('longest_pause_s') or 0:.2f} s",
    }
    if vm and not vm.get("gated"):
        pace_lbl = vm["pace"]["value"] + (" (short sample)" if vm.get("short_sample") else "")
        pdf_metrics["Pace (speech-only)"] = f"{pace_lbl} ({vm['pace']['points']:.1f}/{vm['pace']['max']:.0f})"
        pdf_metrics["Voice Fillers"] = f"{vm['fillers']['value']} ({vm['fillers']['points']:.1f}/{vm['fillers']['max']:.0f})"
        pdf_metrics["Voice Pauses"] = f"{vm['pauses']['value']} ({vm['pauses']['points']:.1f}/{vm['pauses']['max']:.0f})"
    else:
        pdf_metrics["Speaking Rate"] = "n/a"

    if vd:
        pdf_metrics["Active Detector"] = vd.get("active_detector", "Unknown")
        pdf_metrics["Frames with Face (during answer)"] = (
            f"{vd.get('face_frames', 0)} / {vd.get('total_analyzed', 0)} "
            f"({scoring.fmt_pct(vd.get('face_pct_raw', vd.get('face_pct', 0)))})"
        )
        pdf_metrics["Eye Contact (during answer)"] = scoring.fmt_pct(vd.get("contact_pct_raw", vd.get("contact_pct", 0)))
        pdf_metrics["Looking Down (during answer)"] = scoring.fmt_pct(vd.get("looking_down_pct_raw", vd.get("looking_down_pct", 0)))
        pdf_metrics["Head Centered (during answer)"] = scoring.fmt_pct(vd.get("head_pct_raw", vd.get("head_pct", 0)))
        pdf_metrics["Low Light / Backlit"] = scoring.fmt_pct(vd.get("low_light_pct_raw", vd.get("low_light_pct", 0)))
    if whole_snap:
        pdf_metrics["Whole-Session Visual"] = f"{whole_snap.get('face_frames', 0)} / {whole_snap.get('total_analyzed', 0)} frames"

    pdf_payload = dict(active_report)
    pdf_payload["timestamp"] = timestamp_str
    pdf_payload["metrics"] = pdf_metrics

    try:
        pdf_path = generate_pdf(pdf_payload)
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        os.unlink(pdf_path)
        fname = f"interview_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf",
            type="secondary",
        )
    except Exception as e:
        st.markdown(ui.notice_banner(f"PDF generation failed: {e}", tone="bad"), unsafe_allow_html=True)
