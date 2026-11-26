"""
Unit tests for SessionStore, offline PyAV WebM decoding, speech-window alignment,
recorder event handling, timeline arrays, combined insights, and PDF export.
Run with: MPLCONFIGDIR=/tmp/mpl ./venv/bin/pytest -v tests/test_session.py
"""

import inspect
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import av
import numpy as np

import app
import recorder_component
import scoring
import session_store
import ui

Q_HIRE = "Why should we hire you?"

STRONG_50W = (
    "You should hire me because I bring five years of Python and PostgreSQL backend experience. "
    "On the Billing Engine project, I redesigned our Kafka ingestion pipeline and reduced checkout latency by 42 percent across 2 million daily requests. "
    "I can apply that distributed systems ownership directly to your platform team from week one."
)

WEAK_20W = (
    "Um you should hire me because I worked on software stuff at my previous job "
    "and uh I want to grow with your team."
)


def _tone_pcm(duration_s: float, amp: int = 4000, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.int16)


def _word_items_evenly(text: str, start_s: float, end_s: float) -> list[dict]:
    words = text.split()
    if not words:
        return []
    span = max(0.2, end_s - start_s)
    step = span / len(words)
    items = []
    for i, w in enumerate(words):
        ws = start_s + i * step
        we = ws + step * 0.85
        items.append({"word": w, "start": round(ws, 3), "end": round(we, 3), "prob": 0.95})
    return items


def _mock_transcribe(transcript: str, word_items: list[dict], speech_s: float, pause_ratio: float = 0.0, longest_pause_s: float = 0.0):
    def _fn(_wav_path: str, _question: str, pcm_16k: np.ndarray):
        return {
            "transcript": transcript,
            "word_items": word_items,
            "model_label": "mock-whisper",
            "audio_duration_s": round(pcm_16k.size / 16000.0, 2),
            "speech_duration_s": speech_s,
            "pause_ratio": pause_ratio,
            "longest_pause_s": longest_pause_s,
        }, None
    return _fn


def _add_video_span(
    store: session_store.SessionStore,
    t_start: float,
    t_end: float,
    fps: float,
    eye_contact_rate: float,
    looking_down_rate: float = 0.0,
    face_rate: float = 1.0,
) -> None:
    count = max(1, int(round((t_end - t_start) * fps)))
    for i in range(count):
        t = t_start + (i + 0.5) / fps
        face_ok = (i / count) < face_rate
        ec_ok = face_ok and ((i % 10) / 10.0 < eye_contact_rate)
        ld_ok = face_ok and not ec_ok and ((i % 10) / 10.0 < looking_down_rate)
        store.add_video_record(
            face_found=face_ok,
            eye_visible=face_ok,
            eye_contact=ec_ok,
            looking_down=ld_ok,
            head_centered=face_ok,
            low_light=False,
            resolution="1280x720",
            active_detector="SyntheticTest",
            t_override=t,
        )


def test_windowed_visual_vs_whole_session():
    # Speech window 5..20 s (15 s); video 0..30 s with 90% eye contact inside [5, 20] and 10% outside
    store = session_store.SessionStore(duration_override=30.0)
    store.add_synthetic_audio(_tone_pcm(30.0), start_t=0.0)
    _add_video_span(store, 0.0, 5.0, fps=10.0, eye_contact_rate=0.10)
    _add_video_span(store, 5.0, 20.0, fps=10.0, eye_contact_rate=0.90)
    _add_video_span(store, 20.0, 30.0, fps=10.0, eye_contact_rate=0.10)

    words = _word_items_evenly(STRONG_50W, start_s=5.0, end_s=20.0)
    report = session_store.analyze_session(
        store.snapshot(),
        question=Q_HIRE,
        transcribe_fn=_mock_transcribe(STRONG_50W, words, speech_s=15.0),
    )

    assert report["status"] == "ok"
    assert report["visual_score"] is not None
    # Visual score must come from the 5..20s window (~90%), NOT whole-session mean (~50%)
    assert 88.0 <= report["visual_data"]["contact_pct"] <= 92.0
    assert 48.0 <= report["whole_visual_data"]["contact_pct"] <= 52.0


def test_fewer_than_40_face_frames_in_window_excluded():
    # 90 face frames outside speech window, only 30 (< 40) inside speech window [5, 20]
    store = session_store.SessionStore(duration_override=30.0)
    store.add_synthetic_audio(_tone_pcm(30.0), start_t=0.0)
    _add_video_span(store, 0.0, 4.5, fps=10.0, eye_contact_rate=0.90)    # 45 frames outside
    _add_video_span(store, 5.0, 20.0, fps=2.0, eye_contact_rate=0.90)    # 30 frames inside
    _add_video_span(store, 21.0, 25.5, fps=10.0, eye_contact_rate=0.90)  # 45 frames outside

    words = _word_items_evenly(STRONG_50W, start_s=5.0, end_s=20.0)
    report = session_store.analyze_session(
        store.snapshot(),
        question=Q_HIRE,
        transcribe_fn=_mock_transcribe(STRONG_50W, words, speech_s=15.0),
    )

    assert report["status"] == "ok"
    assert report["visual_score"] is None
    excl = dict(report["excluded_components"])
    assert "Visual" in excl
    assert "40 with a face needed" in excl["Visual"]
    assert report["overall_score"] is not None  # Answer + Voice still score cleanly


def test_no_audio_no_scoring():
    store = session_store.SessionStore(duration_override=8.0)
    _add_video_span(store, 0.0, 8.0, fps=10.0, eye_contact_rate=0.80)

    report = session_store.analyze_session(
        store.snapshot(),
        question=Q_HIRE,
        transcribe_fn=_mock_transcribe("", [], speech_s=0.0),
    )

    assert report["status"] == "no_speech"
    assert report["overall_score"] is None
    assert "no speech detected" in report["error"].lower()


def test_audio_only_builds_report_and_pdf_visual_excluded():
    store = session_store.SessionStore(duration_override=20.0)
    store.add_synthetic_audio(_tone_pcm(20.0), start_t=0.0)
    words = _word_items_evenly(STRONG_50W, start_s=1.0, end_s=18.0)

    report = session_store.analyze_session(
        store.snapshot(),
        question=Q_HIRE,
        transcribe_fn=_mock_transcribe(STRONG_50W, words, speech_s=17.0),
    )

    assert report["status"] == "ok"
    assert report["overall_score"] is not None
    assert report["visual_score"] is None
    assert dict(report["excluded_components"]).get("Visual") == "Visual excluded: no camera"

    pdf_payload = dict(report)
    pdf_payload["timestamp"] = "2026-11-26 10:00:00"
    pdf_payload["metrics"] = {"Words Spoken": report["word_count"]}
    pdf_path = app.generate_pdf(pdf_payload)
    try:
        data = open(pdf_path, "rb").read()
        assert data.startswith(b"%PDF") and len(data) > 5000
    finally:
        if os.path.exists(pdf_path):
            os.unlink(pdf_path)


def test_timeline_alignment_and_lengths():
    store = session_store.SessionStore(duration_override=20.0)
    store.add_synthetic_audio(_tone_pcm(20.0), start_t=0.0)
    _add_video_span(store, 0.0, 20.0, fps=6.0, eye_contact_rate=0.80)
    text_with_filler = STRONG_50W.replace("backend experience.", "backend um experience.")
    words = _word_items_evenly(text_with_filler, start_s=5.0, end_s=15.0)

    report = session_store.analyze_session(
        store.snapshot(),
        question=Q_HIRE,
        transcribe_fn=_mock_transcribe(text_with_filler, words, speech_s=10.0),
    )

    tl = report["timeline"]
    assert tl["n_bins"] == 20
    assert len(tl["speech_activity"]) == 20
    assert len(tl["eye_contact_rate"]) == 20
    assert tl["speech_activity"][0] == 0
    assert sum(tl["speech_activity"][5:15]) >= 9
    assert len(tl["filler_markers"]) == 1
    assert 5.0 <= tl["filler_markers"][0]["t"] <= 15.0
    svg_html = ui.session_timeline_card(tl)
    assert "<svg" in svg_html and "Answer speech window" in svg_html


def test_combined_insights_suppressed_under_3s_and_present_over_3s():
    # Case 1: short 4.5s speech with zero >=3s pauses -> zero combined insights
    s_short = session_store.SessionStore(duration_override=6.0)
    s_short.add_synthetic_audio(_tone_pcm(6.0), start_t=0.0)
    _add_video_span(s_short, 0.0, 6.0, fps=10.0, eye_contact_rate=0.80)
    w_short = _word_items_evenly("I built Python APIs cleanly and shipped fast results to users today.", 1.0, 5.5)
    r_short = session_store.analyze_session(
        s_short.snapshot(), Q_HIRE, _mock_transcribe("I built Python APIs cleanly and shipped fast results to users today.", w_short, 4.5)
    )
    assert r_short["combined_insights"] == []

    # Case 2: 22s answer (1..23s) with speaking parts (1..9s and 13..23s) + 4s pause (9..13s)
    s_long = session_store.SessionStore(duration_override=24.0)
    s_long.add_synthetic_audio(_tone_pcm(24.0), start_t=0.0)
    # First 5s (1..6s): 90% eye contact; 6..9s: 80%; Pause (9..13s): 20% eye contact + 70% looking down;
    # Later speaking (13..18s): 70%; Last 5s (18..23s): 40% eye contact
    _add_video_span(s_long, 1.0, 6.0, fps=10.0, eye_contact_rate=0.90)
    _add_video_span(s_long, 6.0, 9.0, fps=10.0, eye_contact_rate=0.80)
    _add_video_span(s_long, 9.0, 13.0, fps=10.0, eye_contact_rate=0.20, looking_down_rate=0.70)
    _add_video_span(s_long, 13.0, 18.0, fps=10.0, eye_contact_rate=0.70)
    _add_video_span(s_long, 18.0, 23.0, fps=10.0, eye_contact_rate=0.40)

    part1 = " ".join(STRONG_50W.split()[:25])
    part2 = " ".join(STRONG_50W.split()[25:])
    w_all = _word_items_evenly(part1, 1.0, 9.0) + _word_items_evenly(part2, 13.0, 23.0)
    r_long = session_store.analyze_session(
        s_long.snapshot(), Q_HIRE, _mock_transcribe(STRONG_50W, w_all, speech_s=18.0, pause_ratio=0.18, longest_pause_s=4.0)
    )
    insights = r_long["combined_insights"]
    assert len(insights) == 3
    assert "while speaking and" in insights[0]
    assert "pauses over 0.7 s" in insights[1]
    assert "first 5 s" in insights[2] and "last 5 s" in insights[2]


def test_two_different_stores_and_rescore():
    s1 = session_store.SessionStore(duration_override=22.0)
    s1.add_synthetic_audio(_tone_pcm(22.0), start_t=0.0)
    _add_video_span(s1, 1.0, 21.0, fps=10.0, eye_contact_rate=0.90)
    r1 = session_store.analyze_session(
        s1.snapshot(), Q_HIRE, _mock_transcribe(STRONG_50W, _word_items_evenly(STRONG_50W, 1.0, 21.0), speech_s=20.0)
    )

    s2 = session_store.SessionStore(duration_override=12.0)
    s2.add_synthetic_audio(_tone_pcm(12.0), start_t=0.0)
    _add_video_span(s2, 1.0, 11.0, fps=10.0, eye_contact_rate=0.30)
    r2 = session_store.analyze_session(
        s2.snapshot(), Q_HIRE, _mock_transcribe(WEAK_20W, _word_items_evenly(WEAK_20W, 1.0, 11.0), speech_s=10.0)
    )

    assert r1["overall_score"] > r2["overall_score"]
    assert r1["answer_score"] > r2["answer_score"]
    assert r1["visual_score"] > r2["visual_score"]

    # Re-score Store 2 with edited transcript reusing stored audio/video snapshot
    r2_edited = session_store.analyze_session(
        s2.snapshot(),
        Q_HIRE,
        override_transcript=STRONG_50W,
        cached_asr=r2["cached_asr"],
    )
    assert r2_edited["transcript_edited"] is True
    assert r2_edited["answer_score"] > r2["answer_score"]
    assert r2_edited["visual_score"] == r2["visual_score"]


def _make_ffmpeg_webm(out_path: str, duration_s: float = 3.5, silent_audio: bool = False, video: bool = True) -> None:
    """Create a synthetic WebM (VP9+Opus or Opus-only) test clip via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    assert os.path.exists(ffmpeg), "ffmpeg must be installed to generate WebM test fixture"
    cmd = [ffmpeg, "-y"]
    if video:
        cmd.extend(["-f", "lavfi", "-i", f"testsrc=size=640x360:rate=24:duration={duration_s}"])
    if silent_audio:
        cmd.extend(["-f", "lavfi", "-i", f"anullsrc=channel_layout=mono:sample_rate=48000:d={duration_s}"])
    else:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration_s}"])
    if video:
        cmd.extend(["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-c:a", "libopus"])
    else:
        cmd.extend(["-c:a", "libopus"])
    cmd.append(out_path)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ffmpeg failed: {res.stderr}"


def test_decode_ffmpeg_webm_resamples_16k_and_syncs_pts():
    with tempfile.TemporaryDirectory() as td:
        webm_path = os.path.join(td, "sample.webm")
        _make_ffmpeg_webm(webm_path, duration_s=3.5, silent_audio=False, video=True)

        seen_steps: list[str] = []
        snap, err = session_store.decode_recording_to_snapshot(
            webm_path,
            mime="video/webm;codecs=vp9,opus",
            duration_ms=3500,
            audio_only=False,
            progress_cb=seen_steps.append,
        )
        assert err is None, f"Unexpected decode error: {err}"
        assert snap is not None
        assert "Decoding recording" in seen_steps
        assert "Analyzing video" in seen_steps
        assert snap["sample_rate"] == 16000
        assert snap["pcm_16k"].size >= int(3.0 * 16000)
        rms = float(np.sqrt(np.mean(snap["pcm_16k"].astype(np.float32) ** 2)))
        assert rms > 1000.0
        # PTS durations must agree within 0.3 s and both start near 0.0
        assert abs(snap["audio_duration_s"] - snap["video_duration_s"]) <= 0.3
        assert snap["first_video_t"] is not None and snap["first_video_t"] <= 0.25
        assert snap["first_audio_start_t"] is not None and snap["first_audio_start_t"] <= 0.25
        assert len(snap["video_records"]) >= 30


def test_duplicate_event_id_ignored_and_mime_extension():
    seen: set[str] = set()
    ev = {"id": "sess-123", "event": "stopped", "mime": "video/webm"}
    assert session_store.should_process_event(ev, seen) is True
    seen.add(ev["id"])
    assert session_store.should_process_event(ev, seen) is False
    assert session_store.should_process_event(None, seen) is False
    assert session_store.should_process_event({"event": "stopped"}, seen) is False

    assert session_store.mime_to_extension("video/webm;codecs=vp9,opus") == ".webm"
    assert session_store.mime_to_extension("video/mp4") == ".mp4"
    assert session_store.mime_to_extension("audio/ogg") == ".ogg"


def test_map_recorder_error_variants_and_no_emdash():
    cases = [
        {"error_code": "timeout", "name": "TimeoutError"},
        {"name": "NotAllowedError", "part": "microphone"},
        {"name": "NotFoundError", "part": "microphone"},
        {"name": "NotReadableError", "part": "camera"},
        {"name": "EmptyRecording", "part": "cancelled"},
        {"name": "AbortError", "part": "cancelled"},
    ]
    for c in cases:
        headline, detail = session_store.map_recorder_error(c)
        assert headline and detail
        assert "\u2014" not in headline and "\u2014" not in detail

    h_perm, d_perm = session_store.map_recorder_error({"name": "NotAllowedError", "part": "microphone"})
    assert "Permission denied" in h_perm
    assert "address bar" in d_perm


def test_short_silent_and_audio_only_webm_negative_cases():
    with tempfile.TemporaryDirectory() as td:
        short_webm = os.path.join(td, "short.webm")
        _make_ffmpeg_webm(short_webm, duration_s=1.2, silent_audio=False, video=True)
        snap_short, err_short = session_store.decode_recording_to_snapshot(short_webm)
        assert err_short is None and snap_short is not None
        rep_short = session_store.analyze_session(
            snap_short,
            Q_HIRE,
            transcribe_fn=lambda p, q, pcm: ({"transcript": "should not run"}, None),
        )
        assert rep_short["status"] == "too_short"

        silent_webm = os.path.join(td, "silent.webm")
        _make_ffmpeg_webm(silent_webm, duration_s=4.0, silent_audio=True, video=True)
        snap_silent, err_silent = session_store.decode_recording_to_snapshot(silent_webm)
        assert err_silent is None and snap_silent is not None
        rep_silent = session_store.analyze_session(
            snap_silent,
            Q_HIRE,
            transcribe_fn=lambda p, q, pcm: ({"transcript": "should not run"}, None),
        )
        assert rep_silent["status"] == "no_speech"

        audio_only_webm = os.path.join(td, "audio_only.webm")
        _make_ffmpeg_webm(audio_only_webm, duration_s=3.5, silent_audio=False, video=False)
        snap_ao, err_ao = session_store.decode_recording_to_snapshot(audio_only_webm, audio_only=True)
        assert err_ao is None and snap_ao is not None
        assert snap_ao["camera_disabled_or_missing"] is True
        assert snap_ao["video_records"] == []


def test_recorder_180s_cap_configured():
    sig = inspect.signature(recorder_component.session_recorder)
    assert sig.parameters["max_duration_s"].default == 180
    js_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "recorder_component",
        "frontend",
        "recorder.js",
    )
    with open(js_path, "r", encoding="utf-8") as f:
        js_src = f.read()
    assert "maxDurationS = 180" in js_src
    assert "capTimeoutTimer = setTimeout" in js_src


def test_state_machine_idle_starting_live_stopping_and_timer():
    sm = session_store.SessionStateMachine(timeout_s=12.0)
    assert sm.state == session_store.STATE_IDLE
    assert sm.elapsed_seconds(100.0) == 0.0

    sm.on_start_clicked(100.0, audio_only=False)
    assert sm.state == session_store.STATE_STARTING
    assert sm.elapsed_seconds(104.0) == 0.0  # timer MUST remain 0 while starting

    # Video arrives first without audio -> stays starting, timer still 0
    st, became_live, timed_out = sm.on_media_progress(101.0, has_video=True, has_audio=False, ctx_playing=True)
    assert st == session_store.STATE_STARTING and not became_live and not timed_out
    assert sm.elapsed_seconds(102.0) == 0.0

    # Audio arrives at 101.5 -> transitions to live, timer starts at 101.5
    st, became_live, timed_out = sm.on_media_progress(101.5, has_video=True, has_audio=True, ctx_playing=True)
    assert st == session_store.STATE_LIVE and became_live and not timed_out
    assert sm.elapsed_seconds(101.5) == 0.0
    assert sm.elapsed_seconds(106.5) == 5.0

    sm.on_stop_clicked(106.5)
    assert sm.state == session_store.STATE_STOPPING
    assert sm.elapsed_seconds(110.0) == 5.0
    sm.on_stopped()
    assert sm.state == session_store.STATE_IDLE


def test_state_machine_timeouts_name_failing_part():
    # Connection stall
    sm1 = session_store.SessionStateMachine(timeout_s=12.0)
    sm1.on_start_clicked(10.0)
    st, _, timed_out = sm1.on_media_progress(22.1, has_video=False, has_audio=False, ctx_playing=False)
    assert timed_out and st == session_store.STATE_ERROR
    assert sm1.failing_part == "connection"
    assert "Could not start the camera and microphone" in sm1.error_message

    # Video ok, audio missing
    sm2 = session_store.SessionStateMachine(timeout_s=12.0)
    sm2.on_start_clicked(10.0)
    st, _, timed_out = sm2.on_media_progress(22.1, has_video=True, has_audio=False, ctx_playing=True)
    assert timed_out and st == session_store.STATE_ERROR
    assert sm2.failing_part == "audio frames"

    # Audio ok, video missing
    sm3 = session_store.SessionStateMachine(timeout_s=12.0)
    sm3.on_start_clicked(10.0)
    st, _, timed_out = sm3.on_media_progress(22.1, has_video=False, has_audio=True, ctx_playing=True)
    assert timed_out and st == session_store.STATE_ERROR
    assert sm3.failing_part == "video frames"


def test_state_machine_stop_during_starting_and_store_clock_at_live():
    sm = session_store.SessionStateMachine(timeout_s=12.0)
    sm.on_start_clicked(50.0)
    sm.on_stop_clicked(51.5)
    assert sm.state == session_store.STATE_STOPPING
    assert sm.elapsed_seconds(52.0) == 0.0
    sm.on_stopped()
    assert sm.state == session_store.STATE_IDLE

    # Store t0 must stay None after click & video-only, starting only when audio ALSO arrives
    store = session_store.SessionStore()
    store.mark_clicked()
    assert store.t0 is None
    assert store.get_live_status()["elapsed_s"] == 0.0
    store.mark_first_video_frame()
    assert store.t0 is None
    store.mark_first_audio_frame()
    assert store.t0 is not None
    assert store.get_live_status()["is_live"] is True

    # Starting UI renders indeterminate loading bar without timer
    html_start = ui.live_session_status(store.get_live_status(), session_state="starting")
    assert "Starting camera and microphone" in html_start
    assert "live-status-timer" not in html_start
