"""
UI helper components for AI Interview Analyzer.
All HTML fragments rely on styles.css (loaded via load_css).
No emojis, no em-dashes, no inline blue accents, no gradients or drop shadows.
"""

import html
import re
from pathlib import Path
import streamlit as st
import scoring

GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=Google+Sans+Flex:wght@300;400;500&"
    "family=Google+Sans:wght@400;500&"
    "family=DM+Sans:wght@300;400;500&display=swap"
)


def load_css(css_path: str = "styles.css") -> None:
    """Load Google Fonts link and styles.css once via st.markdown."""
    st.markdown(
        f'<link rel="stylesheet" href="{GOOGLE_FONTS_URL}">',
        unsafe_allow_html=True,
    )
    raw_css = Path(css_path).read_text(encoding="utf-8")
    compact_css = "\n".join(line for line in raw_css.splitlines() if line.strip())
    st.markdown(f"<style>\n{compact_css}\n</style>", unsafe_allow_html=True)


def status_dot(tone: str = "good") -> str:
    """Return a 6px status indicator dot HTML span ('good', 'warn', or 'bad')."""
    cls = {
        "good": "dot-good",
        "warn": "dot-warn",
        "bad": "dot-bad",
    }.get(tone, "dot-good")
    return f'<span class="status-dot {cls}"></span>'


def metric_row(label: str, value: str) -> str:
    """Return a single hairline-separated key/value row."""
    return (
        '<div class="kv-row">'
        f'<span class="kv-label">{html.escape(str(label))}</span>'
        f'<span class="kv-value">{html.escape(str(value))}</span>'
        "</div>"
    )


def metric_card(title: str, rows: list[tuple[str, str]], empty_text: str | None = None) -> str:
    """Return a bordered card containing key/value metric_row items."""
    body = "".join(metric_row(lbl, val) for lbl, val in rows)
    if not body and empty_text:
        body = f'<div class="body-muted" style="margin-bottom:0">{html.escape(empty_text)}</div>'
    return (
        '<div class="editorial-card">'
        f'<div class="card-heading">{html.escape(title)}</div>'
        f"{body}"
        "</div>"
    )


def score_block(
    overall: float | None,
    components: list[tuple[str, float, float]],
    excluded: list[tuple[str, str]] | None = None,
    gate_reason: str | None = None,
) -> str:
    """Return centered overall score block, normalized weights, and exclusion reasons."""
    if gate_reason or overall is None:
        num_html = '<span class="overall-score-num" style="font-size:2.1rem">Not Scored</span>'
        denom_html = ""
        caption_txt = gate_reason if gate_reason else "OVERALL UNAVAILABLE"
    else:
        num_html = f'<span class="overall-score-num">{overall:.1f}</span>'
        denom_html = '<span class="overall-score-denom">/ 100</span>'
        caption_txt = "OVERALL"

    weights_parts = []
    if components and overall is not None:
        total_w = sum(w for _, _, w in components) or 1.0
        weights_parts.extend(f"{html.escape(lbl)} {round(w / total_w * 100)}%" for lbl, _, w in components)
    if excluded:
        for lbl, _reason in excluded:
            weights_parts.append(f"{html.escape(lbl)} excluded")

    weights_html = f'<div class="overall-weights-line">{", ".join(weights_parts)}</div>' if weights_parts else ""
    excl_reasons_html = ""
    if excluded:
        reason_lines = " / ".join(f"{html.escape(lbl)}: {html.escape(r)}" for lbl, r in excluded)
        excl_reasons_html = f'<div class="rubric-evidence" style="margin-top:0.45rem">{reason_lines}</div>'

    return (
        '<div class="overall-score-block">'
        f'<div class="overall-score-row">{num_html}{denom_html}</div>'
        f'<div class="overall-score-caption">{html.escape(caption_txt)}</div>'
        f"{weights_html}"
        f"{excl_reasons_html}"
        "</div>"
    )


def bar_row(label: str, score: float | None) -> str:
    """Return a 2px horizontal bar row for component breakdown."""
    if score is None:
        pct = 0.0
        val_txt = "n/a"
    else:
        pct = max(0.0, min(100.0, float(score)))
        val_txt = f"{pct:.1f}"
    return (
        '<div class="bar-row">'
        f'<span class="bar-row-label">{html.escape(label)}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
        f'<span class="bar-row-val">{val_txt}</span>'
        "</div>"
    )


def breakdown_bars_card(scores: list[tuple[str, float | None]]) -> str:
    """Return horizontal breakdown card for Answer / Visual / Voice."""
    rows_html = "".join(bar_row(lbl, sc) for lbl, sc in scores)
    return (
        '<div class="editorial-card bars-card">'
        '<div class="card-heading">Component Breakdown</div>'
        f"{rows_html}"
        "</div>"
    )


def step_indicator(active_step: int) -> str:
    """Render quiet 01 / 02 / 03 horizontal step indicator."""
    steps = [(1, "01", "Question"), (2, "02", "Interview"), (3, "03", "Report")]
    items = []
    for idx, num, label in steps:
        cls = "active" if idx == active_step else ("done" if idx < active_step else "")
        items.append(
            f'<div class="step-item {cls}">'
            f'<span class="step-num">{num}</span>{html.escape(label)}'
            "</div>"
        )
    return f'<div class="step-indicator">{"".join(items)}</div>'


def live_stats_line(snapshot: dict | None, playing: bool) -> str:
    """Return single-line inline camera stats text under the video."""
    if not snapshot or snapshot.get("total_analyzed", 0) == 0:
        msg = "Waiting for frames..." if playing else "Camera idle  /  Frames analyzed 0"
        return f'<div class="live-stats-line">{html.escape(msg)}</div>'

    total = snapshot["total_analyzed"]
    face_pct = snapshot.get("face_frames", 0) / total * 100
    contact_pct = snapshot.get("eye_contact_good", 0) / total * 100
    face_str = scoring.fmt_pct(face_pct)
    contact_str = scoring.fmt_pct(contact_pct)
    res = snapshot.get("resolution", "")
    res_part = f'<span class="live-stats-sep">/</span>Resolution <span class="val">{html.escape(res)}</span>' if res else ""
    light_part = (
        '<span class="live-stats-sep">/</span><span style="color:var(--status-warn)">Low light or backlit</span>'
        if snapshot.get("last_low_light")
        else ""
    )

    return (
        '<div class="live-stats-line">'
        f'Frames analyzed <span class="val">{total}</span>'
        '<span class="live-stats-sep">/</span>'
        f'Face <span class="val">{face_str}</span>'
        '<span class="live-stats-sep">/</span>'
        f'Eye contact <span class="val">{contact_str}</span>'
        f"{res_part}"
        f"{light_part}"
        "</div>"
    )


def starting_banner(label: str = "Starting camera and microphone") -> str:
    """Quiet indeterminate grey/white 2px loading bar shown while waiting for live frames."""
    return (
        '<div class="live-status-box">'
        f'<div class="status-progress-text">{html.escape(label)}</div>'
        '<div class="status-progress-track"><div class="status-progress-fill"></div></div>'
        '</div>'
    )


def preparing_models_banner(label: str = "Preparing models") -> str:
    """Quiet monochrome line shown once on cold app load while caching detectors and STT."""
    return (
        '<div class="live-status-box">'
        f'<div class="status-progress-text">{html.escape(label)}</div>'
        '<div class="status-progress-track"><div class="status-progress-fill"></div></div>'
        '</div>'
    )


def live_session_status(
    status: dict | None,
    session_state: str = "idle",
    audio_only: bool = False,
) -> str:
    """
    Render state-aware status:
    - starting: quiet loading bar (NO timer yet)
    - live: elapsed timer from live t0, track-connectivity alerts, MIC bar, face status
    - idle / stopping / error: clean status summary without false silence alerts
    """
    st_data = status or {}
    if session_state == "starting":
        return starting_banner("Starting camera and microphone")

    elapsed = float(st_data.get("elapsed_s") or 0.0)
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    timer_str = f"{mins:02d}:{secs:02d}"
    mic_pct = max(0.0, min(100.0, float(st_data.get("mic_level") or 0.0) * 100.0))

    has_video = bool(st_data.get("has_video"))
    has_audio = bool(st_data.get("has_audio"))

    if session_state != "live":
        if audio_only:
            face_txt = "Audio-only mode ready"
        elif elapsed > 0:
            face_txt = f"Session complete ({st_data.get('face_frames', 0)}/{st_data.get('total_video_frames', 0)} face frames)"
        else:
            face_txt = "Ready"
        timer_part = (
            f'<span class="live-status-timer">{timer_str}</span><span class="live-stats-sep">/</span>'
            if elapsed > 0
            else ""
        )
        return (
            '<div class="live-status-box">'
            '<div class="live-status-top">'
            f'{timer_part}'
            f'<span class="live-status-face">{html.escape(face_txt)}</span>'
            '</div>'
            '</div>'
        )

    # Active LIVE state: evaluate camera & mic connectivity cleanly
    if audio_only:
        face_txt = "Audio-only (no camera)"
    elif not has_video:
        face_txt = "Camera not connected"
    elif st_data.get("last_face_found"):
        face_txt = f"Face detected ({st_data.get('face_frames', 0)}/{st_data.get('total_video_frames', 0)})"
    elif st_data.get("last_low_light"):
        face_txt = "Low light or backlit"
    else:
        face_txt = "No face detected"

    warn_html = ""
    if not audio_only and not has_video:
        warn_html += (
            f'<div class="notice-line" style="margin-top:0.55rem">'
            f'{status_dot("bad")}<span>Camera not connected</span></div>'
        )
    if not has_audio:
        warn_html += (
            f'<div class="notice-line" style="margin-top:0.55rem">'
            f'{status_dot("bad")}<span>Microphone not connected</span></div>'
        )
    elif st_data.get("mic_silent_warning"):
        warn_html += (
            f'<div class="notice-line" style="margin-top:0.55rem">'
            f'{status_dot("bad")}<span>No sound from the microphone</span></div>'
        )

    return (
        '<div class="live-status-box">'
        '<div class="live-status-top">'
        f'<span class="live-status-timer">{timer_str}</span>'
        '<span class="live-stats-sep">/</span>'
        f'<span class="live-status-face">{html.escape(face_txt)}</span>'
        '</div>'
        '<div class="live-mic-row">'
        '<span class="live-mic-lbl">MIC</span>'
        '<div class="live-mic-track">'
        f'<div class="live-mic-fill" style="width:{mic_pct:.1f}%"></div>'
        '</div>'
        '</div>'
        f'{warn_html}'
        '</div>'
    )


def pipeline_progress_card(current_step: str, completed: list[str]) -> str:
    """Render visible Stop-pipeline progress lines."""
    steps = ["Decoding recording", "Analyzing video", "Transcribing", "Scoring", "Building report"]
    rows = []
    for lbl in steps:
        if lbl in completed:
            dot = status_dot("good")
            cls = "progress-step done"
        elif lbl == current_step:
            dot = status_dot("warn")
            cls = "progress-step active"
        else:
            dot = '<span class="status-dot" style="background-color:#2E2E2E"></span>'
            cls = "progress-step"
        rows.append(f'<div class="{cls}">{dot}<span>{html.escape(lbl)}</span></div>')
    return (
        '<div class="editorial-card">'
        '<div class="card-heading">Processing Session</div>'
        f'{"".join(rows)}'
        '</div>'
    )


def session_timeline_card(timeline: dict | None) -> str:
    """Render monochrome SVG timeline with speech activity, eye contact per s, and filler ticks."""
    if not timeline or timeline.get("n_bins", 0) <= 0:
        return ""
    n_bins = int(timeline["n_bins"])
    speech = timeline.get("speech_activity") or [0] * n_bins
    eye_rates = timeline.get("eye_contact_rate") or [None] * n_bins
    fillers = timeline.get("filler_markers") or []
    sw = timeline.get("speech_window")

    w = 780.0
    left_pad = 86.0
    right_pad = 16.0
    plot_w = w - left_pad - right_pad
    bin_w = plot_w / max(n_bins, 1)

    y_speech = 18.0
    h_speech = 12.0
    y_eye_base = 64.0
    h_eye_max = 22.0
    y_filler = 86.0
    h_filler = 14.0
    y_axis = 114.0

    svg_parts = []

    # Speech window highlight band + vertical markers
    if sw and len(sw) == 2 and sw[0] is not None and sw[1] is not None:
        ws = max(0.0, min(float(n_bins), float(sw[0])))
        we = max(ws, min(float(n_bins), float(sw[1])))
        x0 = left_pad + (ws / n_bins) * plot_w
        x1 = left_pad + (we / n_bins) * plot_w
        svg_parts.append(
            f'<rect x="{x0:.1f}" y="8" width="{max(1.0, x1 - x0):.1f}" height="98" fill="#121212" />'
        )
        svg_parts.append(
            f'<line x1="{x0:.1f}" y1="8" x2="{x0:.1f}" y2="108" stroke="#5C5C5C" stroke-width="1" stroke-dasharray="3,3" />'
        )
        svg_parts.append(
            f'<line x1="{x1:.1f}" y1="8" x2="{x1:.1f}" y2="108" stroke="#5C5C5C" stroke-width="1" stroke-dasharray="3,3" />'
        )

    # Track labels + subtle horizontal tracks
    svg_parts.append('<text x="0" y="28" fill="#8A8A8A" font-size="11">Speech</text>')
    svg_parts.append(f'<rect x="{left_pad}" y="{y_speech}" width="{plot_w}" height="{h_speech}" fill="#141414" />')

    svg_parts.append('<text x="0" y="59" fill="#8A8A8A" font-size="11">Eye contact</text>')
    svg_parts.append(f'<line x1="{left_pad}" y1="{y_eye_base}" x2="{left_pad + plot_w}" y2="{y_eye_base}" stroke="#1F1F1F" stroke-width="1" />')

    svg_parts.append('<text x="0" y="96" fill="#8A8A8A" font-size="11">Fillers</text>')
    svg_parts.append(f'<line x1="{left_pad}" y1="{y_filler + h_filler / 2}" x2="{left_pad + plot_w}" y2="{y_filler + h_filler / 2}" stroke="#1F1F1F" stroke-width="1" />')

    # Per-second speech blocks and eye contact bars
    bar_pad = min(1.5, bin_w * 0.14)
    for b in range(n_bins):
        bx = left_pad + b * bin_w + bar_pad * 0.5
        bw = max(1.0, bin_w - bar_pad)
        if speech[b]:
            svg_parts.append(
                f'<rect x="{bx:.1f}" y="{y_speech}" width="{bw:.1f}" height="{h_speech}" fill="#F5F5F5" rx="1" />'
            )
        er = eye_rates[b]
        if er is not None:
            bh = max(2.0, float(er) * h_eye_max)
            col = "#F5F5F5" if er >= 0.60 else "#757575"
            svg_parts.append(
                f'<rect x="{bx:.1f}" y="{y_eye_base - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="1" />'
            )

    # Filler ticks in warn color (#C9A15B)
    for fm in fillers:
        t_val = max(0.0, min(float(n_bins), float(fm["t"])))
        fx = left_pad + (t_val / n_bins) * plot_w
        tip = html.escape(f"{fm.get('word', '')} ({t_val:.1f}s)")
        svg_parts.append(
            f'<rect x="{fx - 1.2:.1f}" y="{y_filler}" width="2.4" height="{h_filler}" fill="#C9A15B">'
            f'<title>{tip}</title></rect>'
        )

    # Seconds axis
    tick_step = 1 if n_bins <= 10 else (2 if n_bins <= 20 else (5 if n_bins <= 50 else 10))
    tick_vals = list(range(0, n_bins + 1, tick_step))
    if tick_vals[-1] != n_bins:
        tick_vals.append(n_bins)
    for tv in tick_vals:
        tx = left_pad + (tv / n_bins) * plot_w
        anchor = "start" if tv == 0 else ("end" if tv == n_bins else "middle")
        svg_parts.append(
            f'<line x1="{tx:.1f}" y1="{y_axis - 5}" x2="{tx:.1f}" y2="{y_axis - 1}" stroke="#5C5C5C" stroke-width="1" />'
        )
        svg_parts.append(
            f'<text x="{tx:.1f}" y="{y_axis + 12}" fill="#8A8A8A" font-size="10" text-anchor="{anchor}">{tv}s</text>'
        )

    win_note = (
        f"Answer speech window: {sw[0]:.1f} s to {sw[1]:.1f} s"
        if (sw and len(sw) == 2 and sw[0] is not None)
        else "No speech window detected"
    )
    svg_html = (
        f'<svg viewBox="0 0 {int(w)} 132" class="timeline-svg" role="img" aria-label="Session timeline">'
        f'{"".join(svg_parts)}</svg>'
    )
    return (
        '<div class="editorial-card" style="margin-top:1.5rem">'
        '<div class="card-heading">Session Timeline</div>'
        f'{svg_html}'
        f'<div class="transcript-legend">{html.escape(win_note)}  /  White: speech and eye contact  /  Amber ticks: fillers</div>'
        '</div>'
    )


def combined_insights_card(insights: list[str]) -> str:
    """Render combined audio + visual insights only when segments have sufficient data."""
    if not insights:
        return ""
    rows = "".join(
        f'<div class="insight-row"><span class="status-dot" style="background-color:#F5F5F5"></span><span>{html.escape(item)}</span></div>'
        for item in insights
    )
    return (
        '<div class="editorial-card" style="margin-top:1.5rem">'
        '<div class="card-heading">Combined Audio and Video Insights</div>'
        f'<div class="insight-list">{rows}</div>'
        '</div>'
    )


def transcribing_banner(label: str = "Transcribing...") -> str:
    """Quiet monochrome status label with 2px indeterminate progress track."""
    return (
        '<div class="status-progress-wrap">'
        f'<div class="status-progress-text">{html.escape(label)}</div>'
        '<div class="status-progress-track"><div class="status-progress-fill"></div></div>'
        "</div>"
    )


def notice_banner(message: str, tone: str = "warn") -> str:
    """Monochrome status message line with a 6px dot."""
    return f'<div class="notice-line">{status_dot(tone)}<span>{html.escape(message)}</span></div>'


def empty_state_card(message: str) -> str:
    """Minimal bordered empty state card with muted copy."""
    return (
        '<div class="editorial-card">'
        f'<div class="body-muted" style="margin-bottom:0">{html.escape(message)}</div>'
        "</div>"
    )


def _highlight_fillers_html(transcript: str, filler_counts: dict) -> str:
    text = html.escape(transcript)
    for fw in sorted((filler_counts or {}).keys(), key=len, reverse=True):
        esc_fw = html.escape(fw)
        pattern = r"\b" + re.escape(esc_fw) + r"\b"
        text = re.sub(
            pattern,
            lambda m: f'<span class="filler-underline">{m.group(0)}</span>',
            text,
            flags=re.IGNORECASE,
        )
    return text


def _render_word_confidences_html(
    word_items: list[dict],
    filler_counts: dict,
    conf_threshold: float = 0.50,
) -> tuple[str, bool]:
    """
    Render original Whisper tokens highlighting low-confidence words (< 0.50)
    with a dotted underline and single-word fillers with a solid amber underline.
    """
    single_fillers = {fw.lower() for fw in (filler_counts or {}) if " " not in fw}
    parts = []
    has_low_conf = False
    for item in word_items:
        raw_tok = item.get("word", "").strip()
        if not raw_tok:
            continue
        prob = float(item.get("prob", 1.0))
        norm = re.sub(r"[^a-zA-Z0-9']", "", raw_tok).lower()
        esc_tok = html.escape(raw_tok)
        classes = []
        if norm in single_fillers:
            classes.append("filler-underline")
        if prob < conf_threshold:
            classes.append("low-conf-underline")
            has_low_conf = True
        if classes:
            parts.append(
                f'<span class="{" ".join(classes)}" title="confidence {prob:.2f}">{esc_tok}</span>'
            )
        else:
            parts.append(esc_tok)
    return " ".join(parts), has_low_conf


def transcript_card(
    transcript: str,
    word_count: int,
    wpm_display: str,
    filler_counts: dict,
    show_metrics: bool = True,
    word_items: list[dict] | None = None,
    transcript_edited: bool = False,
    conf_threshold: float = 0.50,
) -> str:
    """Render transcript card with filler underlines, low-confidence underlines, and metrics."""
    has_low_conf = False
    if word_items and not transcript_edited:
        body_html, has_low_conf = _render_word_confidences_html(word_items, filler_counts, conf_threshold)
    else:
        body_html = _highlight_fillers_html(transcript, filler_counts or {})

    legend_bits = []
    if filler_counts:
        legend_bits.append("Solid underline: filler word")
    if has_low_conf:
        legend_bits.append(f"Dotted underline: confidence under {conf_threshold:.2f}")
    if transcript_edited:
        legend_bits.append("Transcript edited by user")
    legend_html = (
        f'<div class="transcript-legend">{"  /  ".join(html.escape(b) for b in legend_bits)}</div>'
        if legend_bits
        else ""
    )

    total_fillers = sum((filler_counts or {}).values())
    metrics_html = ""
    if show_metrics:
        metrics_html = (
            '<div class="transcript-metrics-grid">'
            '<div class="transcript-metric-cell">'
            f'<div class="transcript-metric-val">{word_count}</div>'
            '<div class="transcript-metric-lbl">Words</div>'
            "</div>"
            '<div class="transcript-metric-cell">'
            f'<div class="transcript-metric-val">{html.escape(wpm_display)}</div>'
            '<div class="transcript-metric-lbl">WPM</div>'
            "</div>"
            '<div class="transcript-metric-cell">'
            f'<div class="transcript-metric-val">{total_fillers}</div>'
            '<div class="transcript-metric-lbl">Fillers</div>'
            "</div>"
            "</div>"
        )
    return (
        '<div class="editorial-card">'
        '<div class="card-heading">Transcript</div>'
        f'<p class="transcript-body">{body_html}</p>'
        f"{legend_html}"
        f"{metrics_html}"
        "</div>"
    )


def insight_list(title: str, items: list[str], tone: str = "good") -> str:
    """Plain editorial list with 6px status dots and 1px hairline dividers."""
    if not items:
        rows = '<div class="body-muted" style="margin-bottom:0">No items recorded for this sample.</div>'
    else:
        rows = "".join(
            f'<div class="insight-row">{status_dot(tone)}<span>{html.escape(item)}</span></div>'
            for item in items
        )
    return (
        '<div class="editorial-card">'
        f'<div class="card-heading">{html.escape(title)}</div>'
        f'<div class="insight-list">{rows}</div>'
        "</div>"
    )


def rubric_breakdown_card(answer_metrics: dict) -> str:
    """Render each Answer rubric sub-score with bar and evidence summary."""
    ev = answer_metrics.get("evidence", {})
    parts = [
        ("Relevance", answer_metrics.get("relevance"), 35.0, ev.get("relevance", "")),
        ("Depth",     answer_metrics.get("depth"),     25.0, ev.get("depth", "")),
        ("Structure", answer_metrics.get("structure"), 20.0, ev.get("structure", "")),
        ("Clarity",   answer_metrics.get("clarity"),   20.0, ev.get("clarity", "")),
    ]
    rows_html = []
    for name, val, max_pts, desc in parts:
        pct = max(0.0, min(100.0, (val / max_pts) * 100.0)) if (val is not None and max_pts) else 0.0
        val_str = f"{val:.1f} / {max_pts:.0f}" if val is not None else "n/a"
        rows_html.append(
            '<div class="rubric-row">'
            '<div class="rubric-top">'
            f'<span class="bar-row-label">{html.escape(name)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span class="bar-row-val">{val_str}</span>'
            "</div>"
            f'<div class="rubric-evidence">{html.escape(desc)}</div>'
            "</div>"
        )
    return (
        '<div class="editorial-card" style="margin-top:1.5rem">'
        '<div class="card-heading">Answer Rubric and Evidence</div>'
        f'{"".join(rows_html)}'
        "</div>"
    )
