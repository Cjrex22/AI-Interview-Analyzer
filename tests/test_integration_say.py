"""
Step 5: Offline end-to-end integration test using macOS `say` + synthetic video records + Whisper.
Run directly: MPLCONFIGDIR=/tmp/mpl ./venv/bin/pytest -v -s tests/test_integration_say.py
"""

import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import av
import numpy as np
import pytest

import app
import scoring
import session_store

SAY_REFERENCE = (
    "You should hire me because I bring five years of Python and PostgreSQL backend experience. "
    "On our Core Payments project, I rebuilt the Kafka ingestion pipeline and reduced checkout latency "
    "by forty two percent across two million daily requests. I also mentored three junior engineers on "
    "automated load testing and can contribute directly to your platform team from week one."
)


def _word_error_rate(ref: str, hyp: str) -> float:
    r = scoring.extract_normalized_tokens(ref, lowercase=True)
    h = scoring.extract_normalized_tokens(hyp, lowercase=True)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / float(len(r))


def _synthesize_with_say_16k(text: str, rate_wpm: int = 145) -> np.ndarray:
    fd, aiff_path = tempfile.mkstemp(suffix=".aiff")
    os.close(fd)
    try:
        subprocess.run(
            ["/usr/bin/say", "-r", str(rate_wpm), "-o", aiff_path, text],
            check=True,
            timeout=30,
        )
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []
        with av.open(aiff_path) as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1).astype(np.int16))
        flushed = resampler.resample(None)
        for out in (flushed or []):
            chunks.append(out.to_ndarray().reshape(-1).astype(np.int16))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    finally:
        if os.path.exists(aiff_path):
            os.unlink(aiff_path)


def test_offline_say_20s_end_to_end():
    if shutil.which("say") is None:
        pytest.skip("macOS `say` binary unavailable")

    pcm_say = _synthesize_with_say_16k(SAY_REFERENCE, rate_wpm=148)
    if pcm_say.size == 0:
        pytest.skip("macOS `say` returned 0 frames inside sandbox (run outside sandbox to exercise)")

    audio_dur = pcm_say.size / 16000.0
    total_dur = audio_dur + 4.0
    store = session_store.SessionStore(duration_override=total_dur)

    # Pre-speech 0..1.5s at low eye contact, main answer 1.5..(1.5+audio_dur) at ~85% eye contact, post at 20%
    fps = 12.0
    for i in range(int(total_dur * fps)):
        t = (i + 0.5) / fps
        in_win = 1.5 <= t <= (1.5 + audio_dur)
        ec = (i % 10 < 8) if in_win else (i % 5 == 0)
        store.add_video_record(
            face_found=True,
            eye_visible=True,
            eye_contact=ec,
            looking_down=False,
            head_centered=True,
            low_light=False,
            resolution="1280x720",
            active_detector="SyntheticMediaPipe",
            t_override=t,
        )
    store.add_synthetic_audio(pcm_say, start_t=1.5)

    def _whisper_fn(wav_path: str, question: str, pcm_arr: np.ndarray):
        return session_store.transcribe_wav_file(
            wav_path, question, model_tuple=app.load_whisper(), pcm_16k=pcm_arr
        )

    report = session_store.analyze_session(
        store.snapshot(),
        question="Why should we hire you?",
        transcribe_fn=_whisper_fn,
    )
    assert report["status"] == "ok"
    assert report["overall_score"] is not None
    assert report["visual_score"] is not None

    wer = _word_error_rate(SAY_REFERENCE, report["raw_transcript"])
    sw = report["speech_window"]
    sw_str = f"{sw[0]:.2f}s - {sw[1]:.2f}s"

    print("\n--- OFFLINE SAY INTEGRATION RESULT ---")
    print(f"Transcript: {report['raw_transcript']}")
    print(f"{'Metric':<18} | {'Value'}")
    print("-" * 44)
    print(f"{'WER':<18} | {wer * 100:.1f}%")
    print(f"{'Speech Window':<18} | {sw_str}")
    print(f"{'Words':<18} | {report['word_count']}")
    print(f"{'WPM':<18} | {report['wpm']}")
    print(f"{'Answer Score':<18} | {report['answer_score']}")
    print(f"{'Voice Score':<18} | {report['voice_score']}")
    print(f"{'Visual Score':<18} | {report['visual_score']}")
    print(f"{'Overall Score':<18} | {report['overall_score']}")

    assert wer <= 0.25
    assert report["answer_score"] >= 65.0
    assert 75.0 <= report["visual_data"]["contact_pct"] <= 85.0
