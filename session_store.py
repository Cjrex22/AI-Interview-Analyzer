"""
Shared monotonic session clock, thread-safe video/audio store, WebRTC audio
processor, speech-window alignment, timeline builder, and combined insights.
"""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
import threading
import time
import uuid
import wave
from typing import Any, Callable

import av
import cv2
import numpy as np

import scoring

logger = logging.getLogger("session_store")

AUDIO_SAMPLE_RATE = 16000
MIC_SILENCE_RMS_THRESHOLD = 0.008      # ~260 / 32768 int16 RMS
MIC_SILENCE_WARNING_SECONDS = 4.0
MIN_SESSION_DURATION_SECONDS = 3.0
START_TIMEOUT_SECONDS = 12.0
COMBINED_INSIGHT_MIN_SEGMENT_S = 3.0
LONG_PAUSE_THRESHOLD_S = 0.70
SILENT_PCM_RMS_MIN = 150.0             # int16 RMS ceiling for empty/silent clip
STALL_CHECK_MIC_MIN_SECONDS = 2.0

STATE_IDLE = "idle"
STATE_STARTING = "starting"
STATE_LIVE = "live"
STATE_STOPPING = "stopping"
STATE_ERROR = "error"


class SessionStateMachine:
    """
    # SESSION: explicit state machine: idle -> starting -> live -> stopping -> idle (or error).
    Timer t0 starts strictly at live (first video AND first audio), never on Start click.
    """

    def __init__(self, timeout_s: float = START_TIMEOUT_SECONDS) -> None:
        self.timeout_s = float(timeout_s)
        self.state: str = STATE_IDLE
        self.audio_only: bool = False
        self.start_clicked_mono: float | None = None
        self.live_started_mono: float | None = None
        self.stopped_elapsed_s: float | None = None
        self.error_message: str | None = None
        self.failing_part: str | None = None

    def on_start_clicked(self, now_mono: float, audio_only: bool = False) -> str:
        self.state = STATE_STARTING
        self.audio_only = bool(audio_only)
        self.start_clicked_mono = float(now_mono)
        self.live_started_mono = None
        self.stopped_elapsed_s = None
        self.error_message = None
        self.failing_part = None
        return self.state

    def on_media_progress(
        self,
        now_mono: float,
        has_video: bool,
        has_audio: bool,
        ctx_playing: bool,
        ctx_signalling: bool = False,
    ) -> tuple[str, bool, bool]:
        """Evaluate starting -> live or starting -> error on 12s timeout."""
        if self.state != STATE_STARTING:
            return self.state, False, False

        ready = (has_audio and (self.audio_only or has_video))
        if ready:
            self.state = STATE_LIVE
            self.live_started_mono = float(now_mono)
            return self.state, True, False

        elapsed_wait = max(0.0, float(now_mono) - float(self.start_clicked_mono or now_mono))
        if elapsed_wait >= self.timeout_s:
            if not ctx_playing and not has_video and not has_audio:
                part = "connection"
            elif not self.audio_only and not has_video and has_audio:
                part = "video frames"
            elif has_video and not has_audio:
                part = "audio frames"
            elif self.audio_only and not has_audio:
                part = "audio frames"
            else:
                part = "video and audio frames"
            self.state = STATE_ERROR
            self.failing_part = part
            self.error_message = f"Could not start the camera and microphone ({part})."
            return self.state, False, True

        return self.state, False, False

    def on_stop_clicked(self, now_mono: float) -> str:
        if self.state in (STATE_IDLE, STATE_ERROR):
            return self.state
        if self.state == STATE_LIVE and self.live_started_mono is not None:
            self.stopped_elapsed_s = max(0.0, float(now_mono) - self.live_started_mono)
        else:
            self.stopped_elapsed_s = 0.0
        self.state = STATE_STOPPING
        return self.state

    def on_stopped(self) -> str:
        self.state = STATE_IDLE
        return self.state

    def on_error(self, message: str, failing_part: str = "permission") -> str:
        self.state = STATE_ERROR
        self.error_message = message
        self.failing_part = failing_part
        self.live_started_mono = None
        return self.state

    def elapsed_seconds(self, now_mono: float) -> float:
        if self.state == STATE_LIVE and self.live_started_mono is not None:
            return max(0.0, float(now_mono) - self.live_started_mono)
        if self.state == STATE_STOPPING and self.stopped_elapsed_s is not None:
            return float(self.stopped_elapsed_s)
        return 0.0


def build_stt_prompt(question: str) -> str:
    """Provide question context + domain/acronym hints so Whisper disambiguates terms cleanly."""
    q_clean = question.strip()
    hints = ", ".join(scoring.STT_VOCAB_HINTS)
    return (
        f"Interview question: {q_clean} "
        f"Common interview terms, degrees, and acronyms: {hints}. "
        "Um, uh, like, you know."
    )


class SessionStore:
    """Thread-safe container persisted in st.session_state across stream reruns."""

    def __init__(
        self,
        session_id: str | None = None,
        started_t0: float | None = None,
        duration_override: float | None = None,
        audio_only_mode: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.t0: float | None = started_t0
        self.stopped_elapsed_s: float | None = duration_override
        self.audio_only_mode: bool = bool(audio_only_mode)
        self.click_mono: float | None = started_t0
        self.first_video_mono: float | None = None
        self.first_audio_mono: float | None = None
        self.first_video_t: float | None = None
        self.first_audio_start_t: float | None = None
        self.first_audio_end_t: float | None = None
        self._last_ctx_state: tuple[bool, bool] | None = None
        self._last_ice_state: str | None = None
        self.lifecycle_events: list[str] = []

        self.video_records: list[dict[str, Any]] = []
        self.audio_chunks: list[np.ndarray] = []
        self.audio_chunk_spans: list[tuple[float, float, float]] = []
        self.audio_sample_count: int = 0

        self.latest_mic_rms: float = 0.0
        self.last_nonzero_mic_t: float | None = None
        self.mic_first_seen_t: float | None = None

        self.resolution: str = ""
        self.active_detector: str = "Unknown"
        self.camera_disabled_or_missing: bool = bool(audio_only_mode)

    def mark_clicked(self) -> float:
        """Record start button click time without starting elapsed timer t0 yet."""
        with self.lock:
            now = time.monotonic()
            self.click_mono = now
            self._append_event_locked("button_click: Start pressed", now)
            return now

    def mark_started(self) -> float:
        """Explicitly start clock t0 (used in unit tests or immediate synthetic runs)."""
        with self.lock:
            now = time.monotonic()
            if self.click_mono is None:
                self.click_mono = now
            if self.t0 is None:
                self.t0 = now
            return self.t0

    def _maybe_promote_live_locked(self, now: float) -> None:
        if self.t0 is not None:
            return
        if self.first_audio_mono is not None and (self.audio_only_mode or self.first_video_mono is not None):
            self.t0 = now
            self._append_event_locked("state -> live (t0 started)", now)

    def _append_event_locked(self, msg: str, now_mono: float | None = None) -> None:
        now = now_mono if now_mono is not None else time.monotonic()
        base = self.click_mono if self.click_mono is not None else (self.t0 or now)
        line = f"[{now - base:6.3f}s] {msg}"
        self.lifecycle_events.append(line)
        if len(self.lifecycle_events) > 80:
            self.lifecycle_events = self.lifecycle_events[-80:]
        logger.info("%s", line)

    def log_event(self, msg: str) -> None:
        with self.lock:
            self._append_event_locked(msg)

    def record_ctx_state(self, signalling: bool, playing: bool) -> None:
        cur = (bool(signalling), bool(playing))
        with self.lock:
            if cur != self._last_ctx_state:
                self._last_ctx_state = cur
                self._append_event_locked(f"ctx_state: signalling={cur[0]} playing={cur[1]}")

    def record_ice_state(self, ice_state: str) -> None:
        with self.lock:
            if ice_state and ice_state != self._last_ice_state:
                self._last_ice_state = ice_state
                self._append_event_locked(f"ice_state: {ice_state}")

    def mark_first_video_frame(self) -> None:
        with self.lock:
            if self.first_video_mono is None:
                now = time.monotonic()
                self.first_video_mono = now
                self._append_event_locked("first_video_frame received", now)
                self._maybe_promote_live_locked(now)

    def mark_first_audio_frame(self) -> None:
        with self.lock:
            if self.first_audio_mono is None:
                now = time.monotonic()
                self.first_audio_mono = now
                self._append_event_locked("first_audio_frame received", now)
                self._maybe_promote_live_locked(now)

    def get_debug_info(self) -> dict[str, Any]:
        with self.lock:
            base = self.click_mono
            v_delta = round(self.first_video_mono - base, 3) if (base and self.first_video_mono) else None
            a_delta = round(self.first_audio_mono - base, 3) if (base and self.first_audio_mono) else None
            return {
                "session_id": self.session_id,
                "ctx_state": self._last_ctx_state,
                "ice_state": self._last_ice_state or "unknown",
                "click_to_first_video_s": v_delta,
                "click_to_first_audio_s": a_delta,
                "video_frames_total": len(self.video_records),
                "audio_chunks_total": len(self.audio_chunks),
                "events": list(self.lifecycle_events),
            }

    def stop_clock(self) -> float:
        """Freeze elapsed session duration at stop time."""
        with self.lock:
            if self.stopped_elapsed_s is None:
                if self.t0 is not None:
                    self.stopped_elapsed_s = max(0.0, time.monotonic() - self.t0)
                else:
                    self.stopped_elapsed_s = 0.0
            return self.stopped_elapsed_s

    def _now_rel_locked(self) -> float:
        # SESSION: elapsed clock stays 0.0 until state becomes live (both tracks active).
        if self.t0 is None:
            return 0.0
        return max(0.0, time.monotonic() - self.t0)

    def add_video_record(
        self,
        face_found: bool,
        eye_visible: bool,
        eye_contact: bool,
        looking_down: bool,
        head_centered: bool,
        low_light: bool,
        resolution: str = "",
        active_detector: str = "",
        t_override: float | None = None,
    ) -> None:
        """# SESSION: store lightweight per-frame telemetry stamped onto shared clock t0."""
        with self.lock:
            t_rel = float(t_override) if t_override is not None else self._now_rel_locked()
            if self.first_video_t is None:
                self.first_video_t = t_rel
            if resolution:
                self.resolution = resolution
            if active_detector:
                self.active_detector = active_detector
            self.video_records.append({
                "t": round(t_rel, 4),
                "face_found": bool(face_found),
                "eye_visible": bool(eye_visible),
                "eye_contact": bool(eye_contact),
                "looking_down": bool(looking_down),
                "head_centered": bool(head_centered),
                "low_light": bool(low_light),
            })

    def add_audio_chunk(
        self,
        pcm_16k: np.ndarray,
        rms: float | None = None,
        t_end_override: float | None = None,
    ) -> None:
        """# SESSION: append 16 kHz mono int16 samples + monotonic timestamp and mic RMS."""
        if pcm_16k is None or pcm_16k.size == 0:
            return
        arr = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
        if rms is None:
            rms_val = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)) / 32768.0)
        else:
            rms_val = float(rms)
        chunk_dur = arr.size / float(AUDIO_SAMPLE_RATE)

        with self.lock:
            t_end = float(t_end_override) if t_end_override is not None else self._now_rel_locked()
            t_start = max(0.0, t_end - chunk_dur)
            if self.mic_first_seen_t is None:
                self.mic_first_seen_t = t_end
            if self.first_audio_start_t is None:
                self.first_audio_start_t = t_start
                self.first_audio_end_t = t_end
            self.latest_mic_rms = rms_val
            if rms_val >= MIC_SILENCE_RMS_THRESHOLD:
                self.last_nonzero_mic_t = t_end

            self.audio_chunks.append(arr)
            self.audio_chunk_spans.append((round(t_start, 4), round(t_end, 4), round(rms_val, 5)))
            self.audio_sample_count += int(arr.size)

    def add_synthetic_audio(
        self,
        pcm_16k: np.ndarray,
        start_t: float = 0.0,
        chunk_size: int = 1600,
    ) -> None:
        """Populate audio chunks sequentially with explicit synthetic timestamps for tests."""
        arr = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
        for off in range(0, arr.size, chunk_size):
            piece = arr[off : off + chunk_size]
            t_end = start_t + (off + piece.size) / float(AUDIO_SAMPLE_RATE)
            self.add_audio_chunk(piece, t_end_override=t_end)

    def get_live_status(self) -> dict[str, Any]:
        """Thread-safe snapshot for the 0.5 s live status fragment while recording."""
        with self.lock:
            if self.stopped_elapsed_s is not None:
                elapsed = float(self.stopped_elapsed_s)
            elif self.t0 is not None:
                elapsed = max(0.0, time.monotonic() - self.t0)
            else:
                elapsed = 0.0

            has_audio = self.first_audio_mono is not None or len(self.audio_chunks) > 0
            has_video = self.first_video_mono is not None or len(self.video_records) > 0
            is_live = self.t0 is not None

            ref_t = self.last_nonzero_mic_t if self.last_nonzero_mic_t is not None else (
                self.mic_first_seen_t if self.mic_first_seen_t is not None else 0.0
            )
            silent_for = max(0.0, elapsed - ref_t)
            # Flag near-zero mic level ONLY once live AND >= 4 s has passed with audio frames
            mic_silent = (
                is_live
                and has_audio
                and elapsed >= MIC_SILENCE_WARNING_SECONDS
                and self.latest_mic_rms < MIC_SILENCE_RMS_THRESHOLD
                and silent_for >= MIC_SILENCE_WARNING_SECONDS
            )

            total_v = len(self.video_records)
            face_v = sum(1 for r in self.video_records if r["face_found"])
            last_rec = self.video_records[-1] if self.video_records else None

            return {
                "is_live": is_live,
                "has_video": has_video,
                "has_audio": has_audio,
                "elapsed_s": elapsed,
                "mic_rms": self.latest_mic_rms,
                "mic_level": min(1.0, self.latest_mic_rms * 6.0),
                "mic_silent_warning": mic_silent,
                "audio_duration_s": round(self.audio_sample_count / float(AUDIO_SAMPLE_RATE), 2),
                "audio_chunks": len(self.audio_chunks),
                "total_video_frames": total_v,
                "face_frames": face_v,
                "last_face_found": bool(last_rec["face_found"]) if last_rec else False,
                "last_eye_contact": bool(last_rec["eye_contact"]) if last_rec else False,
                "last_low_light": bool(last_rec["low_light"]) if last_rec else False,
                "active_detector": self.active_detector,
                "resolution": self.resolution,
            }

    def snapshot(self) -> dict[str, Any]:
        """Return an immutable deep snapshot decoupled from any WebRTC worker/processor."""
        with self.lock:
            pcm = (
                np.concatenate(self.audio_chunks).astype(np.int16)
                if self.audio_chunks
                else np.zeros(0, dtype=np.int16)
            )
            audio_dur = pcm.size / float(AUDIO_SAMPLE_RATE)
            max_v_t = max((r["t"] for r in self.video_records), default=0.0)
            max_a_t = max((span[1] for span in self.audio_chunk_spans), default=audio_dur)

            if self.stopped_elapsed_s is not None:
                elapsed = float(self.stopped_elapsed_s)
            elif self.t0 is not None:
                elapsed = max(0.0, time.monotonic() - self.t0)
            else:
                elapsed = 0.0

            duration_s = round(max(elapsed, max_v_t, max_a_t, audio_dur), 3)
            offset_s = (
                round(self.first_audio_start_t - self.first_video_t, 3)
                if (self.first_audio_start_t is not None and self.first_video_t is not None)
                else None
            )

            return {
                "session_id": self.session_id,
                "duration_s": duration_s,
                "first_video_t": round(self.first_video_t, 3) if self.first_video_t is not None else None,
                "first_audio_start_t": round(self.first_audio_start_t, 3) if self.first_audio_start_t is not None else None,
                "clock_offset_s": offset_s,
                "video_records": [dict(r) for r in self.video_records],
                "pcm_16k": pcm,
                "sample_rate": AUDIO_SAMPLE_RATE,
                "audio_duration_s": round(audio_dur, 2),
                "audio_chunk_count": len(self.audio_chunks),
                "audio_chunk_spans": list(self.audio_chunk_spans),
                "resolution": self.resolution,
                "active_detector": self.active_detector,
                "camera_disabled_or_missing": bool(self.camera_disabled_or_missing),
            }


def mime_to_extension(mime: str) -> str:
    """Map a browser MediaRecorder MIME string to a container file suffix."""
    base = (mime or "").lower().split(";")[0].strip()
    if "mp4" in base or "quicktime" in base or "mov" in base:
        return ".mp4"
    if "ogg" in base:
        return ".ogg"
    if "wav" in base:
        return ".wav"
    return ".webm"


def should_process_event(event: dict[str, Any] | None, processed_ids: set[str]) -> bool:
    """Idempotency guard ensuring each component event id is processed at most once."""
    if not isinstance(event, dict):
        return False
    eid = event.get("id")
    if not isinstance(eid, str) or not eid.strip():
        return False
    if eid in processed_ids:
        return False
    return True


def map_recorder_error(event: dict[str, Any]) -> tuple[str, str]:
    """Translate recorder error payloads into clean editorial headline + detail copy (no em-dashes)."""
    err_code = str(event.get("error_code") or event.get("part") or "").strip().lower()
    err_name = str(event.get("error_name") or event.get("name") or "").strip()
    raw_msg = str(event.get("message") or "").strip()

    if err_code == "cancelled" or err_name == "AbortError":
        return (
            raw_msg or "Session stopped before media started.",
            "Click Start interview when you are ready to record.",
        )
    if err_code == "empty_recording" or err_name == "EmptyRecording":
        return (
            raw_msg or "Session stopped before audio data was captured.",
            "Record for at least 3 seconds and speak into the microphone.",
        )
    if err_code == "timeout" or err_name in ("StartupTimeout", "TimeoutError"):
        return (
            raw_msg or "Camera and microphone timed out while starting.",
            "Make sure no other app is holding the camera or microphone, then try again.",
        )
    if err_code == "permission" or err_name in ("NotAllowedError", "PermissionDeniedError", "SecurityError"):
        return (
            raw_msg or "Permission denied for camera or microphone.",
            "Click the camera icon in Chrome's address bar, allow access, and reload.",
        )
    if err_code == "no_devices" or err_name in ("NotFoundError", "DevicesNotFoundError"):
        return (
            raw_msg or "No microphone or camera found.",
            "Connect a working microphone and try again.",
        )
    if err_code == "device_busy" or err_name in ("NotReadableError", "TrackStartError"):
        return (
            raw_msg or "Camera or microphone is in use by another app.",
            "Close Zoom, Google Meet, or Photo Booth, then try again.",
        )
    if err_code == "no_audio":
        return (
            raw_msg or "Microphone track missing.",
            "A working microphone is required to record an interview answer.",
        )
    headline = raw_msg or "Could not start the camera and microphone."
    return (headline, "Check Chrome permissions and device connections, then try again.")


def decode_recording_to_snapshot(
    recording_path: str,
    mime: str = "",
    duration_ms: int | float | None = None,
    audio_only: bool = False,
    detector: Any = None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Decode an in-browser MediaRecorder WebM/MP4 file using PyAV into a SessionStore-compatible snapshot:
      1. Pass 1 decodes the audio track to 16 kHz mono int16 PCM and reads frame PTS across audio+video
         to anchor all timestamps to a single shared origin_pts = min(first_video_pts, first_audio_pts).
      2. Pass 2 decodes every 2nd video frame (unless audio_only=True or video stream absent), resizes
         frames wider than 960 px, and runs MediaPipe/YuNet/Haar analysis via detector.analyze_frame().
    """
    def _progress(label: str) -> None:
        if progress_cb is not None:
            progress_cb(label)

    if not recording_path or not os.path.exists(recording_path):
        return None, "Recorded file does not exist."
    file_size = os.path.getsize(recording_path)
    if file_size <= 0:
        return None, "Recorded file is empty."

    _progress("Decoding recording")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=AUDIO_SAMPLE_RATE)
    audio_chunks: list[np.ndarray] = []
    raw_audio_spans: list[tuple[float, float, float]] = []

    first_v_pts: float | None = None
    last_v_pts: float | None = None
    first_a_pts: float | None = None
    last_a_pts: float | None = None
    has_video_stream = False
    video_raw_count = 0
    avg_video_fps = 24.0

    try:
        with av.open(recording_path) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            video_stream = None if audio_only else next((s for s in container.streams if s.type == "video"), None)
            if audio_stream is None:
                return None, "Recording has no audio stream."
            if video_stream is not None:
                has_video_stream = True
                if video_stream.average_rate:
                    try:
                        avg_video_fps = max(1.0, float(video_stream.average_rate))
                    except (TypeError, ValueError, ZeroDivisionError):
                        avg_video_fps = 24.0

            streams_to_demux = [s for s in (video_stream, audio_stream) if s is not None]
            cum_audio_samples = 0

            for packet in container.demux(streams_to_demux):
                if packet.dts is None and packet.pts is None and packet.size == 0:
                    continue
                for frame in packet.decode():
                    stream = packet.stream
                    tb = frame.time_base or (stream.time_base if stream is not None else None)
                    pts_s: float | None = None
                    if frame.pts is not None and tb is not None:
                        pts_s = float(frame.pts * tb)

                    if stream.type == "video":
                        video_raw_count += 1
                        if pts_s is None:
                            pts_s = (video_raw_count - 1) / avg_video_fps
                        if first_v_pts is None:
                            first_v_pts = pts_s
                        frame_end = pts_s
                        if frame.duration and tb is not None:
                            frame_end = pts_s + float(frame.duration * tb)
                        last_v_pts = max(last_v_pts or frame_end, frame_end)
                    elif stream.type == "audio":
                        out_frames = resampler.resample(frame)
                        chunks = (
                            [f.to_ndarray().reshape(-1).astype(np.int16) for f in out_frames if f is not None]
                            if out_frames
                            else []
                        )
                        if not chunks:
                            continue
                        pcm_chunk = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
                        if pcm_chunk.size == 0:
                            continue
                        chunk_dur_s = pcm_chunk.size / float(AUDIO_SAMPLE_RATE)
                        if pts_s is None:
                            pts_s = cum_audio_samples / float(AUDIO_SAMPLE_RATE)
                        if first_a_pts is None:
                            first_a_pts = pts_s
                        span_end = pts_s + chunk_dur_s
                        last_a_pts = max(last_a_pts or span_end, span_end)
                        cum_audio_samples += pcm_chunk.size
                        rms = float(np.sqrt(np.mean(pcm_chunk.astype(np.float32) ** 2)) / 32768.0)
                        audio_chunks.append(pcm_chunk)
                        raw_audio_spans.append((pts_s, span_end, rms))

            # Flush resampler tail
            flushed = resampler.resample(None)
            if flushed:
                f_chunks = [f.to_ndarray().reshape(-1).astype(np.int16) for f in flushed if f is not None]
                if f_chunks:
                    f_pcm = np.concatenate(f_chunks) if len(f_chunks) > 1 else f_chunks[0]
                    if f_pcm.size > 0:
                        tail_start = last_a_pts if last_a_pts is not None else 0.0
                        tail_dur = f_pcm.size / float(AUDIO_SAMPLE_RATE)
                        last_a_pts = tail_start + tail_dur
                        rms = float(np.sqrt(np.mean(f_pcm.astype(np.float32) ** 2)) / 32768.0)
                        audio_chunks.append(f_pcm)
                        raw_audio_spans.append((tail_start, last_a_pts, rms))
    except Exception as exc:
        logger.exception("PyAV Pass 1 decode failed for %s: %s", recording_path, exc)
        return None, f"Could not decode recording: {exc}"

    pcm = np.concatenate(audio_chunks).astype(np.int16) if audio_chunks else np.zeros(0, dtype=np.int16)
    audio_dur = pcm.size / float(AUDIO_SAMPLE_RATE)
    pts_candidates = [t for t in (first_v_pts, first_a_pts) if t is not None]
    origin_pts = min(pts_candidates) if pts_candidates else 0.0

    first_video_t = round(max(0.0, first_v_pts - origin_pts), 3) if first_v_pts is not None else None
    first_audio_start_t = round(max(0.0, first_a_pts - origin_pts), 3) if first_a_pts is not None else None
    clock_offset_s = (
        round(first_audio_start_t - first_video_t, 3)
        if (first_audio_start_t is not None and first_video_t is not None)
        else None
    )

    audio_chunk_spans = [
        (round(max(0.0, s - origin_pts), 4), round(max(0.0, e - origin_pts), 4), r)
        for s, e, r in raw_audio_spans
    ]
    video_pts_dur = (
        round(max(0.0, last_v_pts - first_v_pts), 3)
        if (first_v_pts is not None and last_v_pts is not None)
        else 0.0
    )
    audio_pts_dur = (
        round(max(0.0, last_a_pts - first_a_pts), 3)
        if (first_a_pts is not None and last_a_pts is not None)
        else audio_dur
    )

    # Pass 2: Offline video frame analysis (every 2nd frame, resized <= 960 px wide)
    video_records: list[dict[str, Any]] = []
    resolution = ""
    active_detector = "Unknown"
    if has_video_stream and video_raw_count > 0 and not audio_only:
        _progress("Analyzing video")
        own_detector = False
        if detector is None:
            import vision
            detector = vision.InterviewVideoProcessor(store=None, running_mode="VIDEO")
            own_detector = True

        active_detector = getattr(detector, "active_detector", "Unknown")
        v_idx = 0
        try:
            with av.open(recording_path) as container:
                video_stream = next((s for s in container.streams if s.type == "video"), None)
                if video_stream is not None:
                    for frame in container.decode(video=0):
                        v_idx += 1
                        if (v_idx - 1) % 2 != 0:
                            continue
                        rgb = frame.to_ndarray(format="rgb24")
                        h, w = rgb.shape[:2]
                        if w > 960:
                            new_h = max(1, int(round(h * (960.0 / float(w)))))
                            rgb = cv2.resize(rgb, (960, new_h), interpolation=cv2.INTER_AREA)

                        tb = frame.time_base or video_stream.time_base
                        if frame.pts is not None and tb is not None:
                            pts_s = float(frame.pts * tb)
                        else:
                            pts_s = (v_idx - 1) / avg_video_fps
                        rel_t = max(0.0, pts_s - origin_pts)
                        rec = detector.analyze_frame(rgb, timestamp_s=rel_t, is_rgb=True)
                        video_records.append(rec)
                        resolution = rec.get("resolution") or resolution
                        active_detector = rec.get("detector") or active_detector
        except Exception as exc:
            logger.exception("PyAV Pass 2 video decode failed for %s: %s", recording_path, exc)
            return None, f"Could not analyze video track: {exc}"
        finally:
            if own_detector and hasattr(detector, "close"):
                detector.close()

    max_v_rel_t = max((r["t"] for r in video_records), default=0.0)
    duration_s = round(max(audio_dur, audio_pts_dur, video_pts_dur, max_v_rel_t), 3)
    if duration_s <= 0.0 and duration_ms:
        duration_s = round(float(duration_ms) / 1000.0, 3)

    logger.info(
        "[decode] size=%d bytes mime=%s video_frames=%d analyzed=%d audio_dur=%.2fs audio_pts=%.2fs video_pts=%.2fs first_video_t=%s first_audio_start_t=%s clock_offset=%s",
        file_size,
        mime or "unknown",
        video_raw_count,
        len(video_records),
        audio_dur,
        audio_pts_dur,
        video_pts_dur,
        first_video_t,
        first_audio_start_t,
        clock_offset_s,
    )

    return {
        "session_id": uuid.uuid4().hex[:10],
        "duration_s": duration_s,
        "video_duration_s": round(video_pts_dur, 3),
        "first_video_t": first_video_t,
        "first_audio_start_t": first_audio_start_t,
        "clock_offset_s": clock_offset_s,
        "video_records": video_records,
        "pcm_16k": pcm,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "audio_duration_s": round(audio_dur, 2),
        "audio_chunk_count": len(audio_chunks),
        "audio_chunk_spans": audio_chunk_spans,
        "resolution": resolution,
        "active_detector": active_detector,
        "camera_disabled_or_missing": bool(audio_only or not has_video_stream or video_raw_count == 0),
    }, None


def write_wav_16k_mono(pcm_16k: np.ndarray, path: str, sample_rate: int = AUDIO_SAMPLE_RATE) -> str:
    """Write a 16 kHz mono 16-bit PCM WAV file cleanly."""
    arr = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return path


def detect_speech_window(
    word_items: list[dict[str, Any]],
    audio_origin_t: float | None,
    audio_duration_s: float,
) -> tuple[float | None, float | None, list[dict[str, Any]]]:
    """
    # SESSION: align Whisper word timestamps (0..wav_dur) onto shared session clock (t0..end).
    Returns (speech_start_s, speech_end_s, aligned_word_items).
    """
    origin = float(audio_origin_t or 0.0)
    aligned: list[dict[str, Any]] = []
    for item in word_items or []:
        st_s = float(item.get("start", 0.0)) + origin
        en_s = max(st_s, float(item.get("end", st_s)) + origin)
        copy_item = dict(item)
        copy_item["session_start"] = round(st_s, 3)
        copy_item["session_end"] = round(en_s, 3)
        aligned.append(copy_item)

    if aligned:
        return aligned[0]["session_start"], max(w["session_end"] for w in aligned), aligned
    if audio_duration_s > 0:
        return round(origin, 3), round(origin + audio_duration_s, 3), aligned
    return None, None, aligned


def aggregate_visual_records(
    records: list[dict[str, Any]],
    resolution: str = "",
    active_detector: str = "Unknown",
    start_t: float | None = None,
    end_t: float | None = None,
) -> dict[str, Any] | None:
    """Aggregate per-frame video records within [start_t, end_t] (or whole session if None)."""
    if not records:
        return None
    if start_t is not None and end_t is not None:
        subset = [r for r in records if start_t <= r["t"] <= end_t]
    elif start_t is not None:
        subset = [r for r in records if r["t"] >= start_t]
    elif end_t is not None:
        subset = [r for r in records if r["t"] <= end_t]
    else:
        subset = list(records)

    total = len(subset)
    if total == 0:
        return None

    face_frames = sum(1 for r in subset if r.get("face_found"))
    eye_frames = sum(1 for r in subset if r.get("face_found") and r.get("eye_visible", r.get("eye_contact")))
    eye_contact_good = sum(1 for r in subset if r.get("face_found") and r.get("eye_contact"))
    head_centered = sum(1 for r in subset if r.get("face_found") and r.get("head_centered"))
    looking_down_frames = sum(1 for r in subset if r.get("face_found") and r.get("looking_down"))
    no_face_frames = total - face_frames
    looking_away_or_down_frames = sum(
        1 for r in subset if r.get("face_found") and not r.get("eye_contact")
    )
    low_light_frames = sum(1 for r in subset if r.get("low_light"))

    return {
        "total_analyzed": total,
        "face_frames": face_frames,
        "eye_frames": eye_frames,
        "eye_contact_good": eye_contact_good,
        "head_centered": head_centered,
        "no_face_frames": no_face_frames,
        "looking_away_or_down_frames": looking_away_or_down_frames,
        "looking_down_frames": looking_down_frames,
        "low_light_frames": low_light_frames,
        "resolution": resolution,
        "active_detector": active_detector,
    }


def extract_filler_timestamps(
    aligned_words: list[dict[str, Any]],
    filler_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Map counted filler occurrences onto shared-clock word timestamps."""
    if not aligned_words or not filler_counts:
        return []
    remaining = {k.lower(): int(v) for k, v in filler_counts.items() if v > 0}
    markers: list[dict[str, Any]] = []
    hes_set = set(scoring.HESITATION_FILLERS)

    cleaned = []
    for idx, w in enumerate(aligned_words):
        raw = str(w.get("word", "")).strip()
        norm = re.sub(r"[^a-z0-9']", "", raw.lower())
        t_mid = (float(w.get("session_start", 0.0)) + float(w.get("session_end", 0.0))) / 2.0
        prev_raw = str(aligned_words[idx - 1].get("word", "")).strip() if idx > 0 else ""
        at_sent_start = (idx == 0) or prev_raw.endswith((".", "!", "?"))
        cleaned.append((idx, norm, raw, t_mid, at_sent_start))

    for i, (_idx, norm, _raw, t_mid, at_sent_start) in enumerate(cleaned):
        # Two-word "you know"
        if "you know" in remaining and remaining["you know"] > 0 and i + 1 < len(cleaned):
            if norm == "you" and cleaned[i + 1][1] == "know":
                markers.append({"t": round(t_mid, 3), "word": "you know"})
                remaining["you know"] -= 1
                continue
        if norm in remaining and remaining[norm] > 0:
            # Skip non-filler sentence-initial discourse marker if count is small
            if (
                norm in scoring.DISCOURSE_MARKERS
                and norm not in hes_set
                and at_sent_start
                and remaining[norm] < scoring.DISCOURSE_OVERUSE_MIN_COUNT
            ):
                continue
            markers.append({"t": round(t_mid, 3), "word": norm})
            remaining[norm] -= 1

    return markers


def compute_session_timeline(
    duration_s: float,
    video_records: list[dict[str, Any]],
    aligned_words: list[dict[str, Any]],
    filler_markers: list[dict[str, Any]],
    speech_window: tuple[float | None, float | None],
) -> dict[str, Any]:
    """
    Build 1-second aligned timeline arrays across [0, ceil(duration_s)):
    - speech_activity: list[int] (0 or 1 per second)
    - eye_contact_rate: list[float | None] (0.0..1.0 per second, None if no video in second)
    - filler_markers: list[{"t": float, "bin": int, "word": str}]
    """
    n_bins = max(1, int(math.ceil(max(duration_s, 1.0))))
    speech_activity = [0] * n_bins
    for w in aligned_words or []:
        ws = max(0.0, float(w.get("session_start", 0.0)))
        we = max(ws, float(w.get("session_end", ws)))
        b0 = min(n_bins - 1, max(0, int(math.floor(ws))))
        b1 = min(n_bins - 1, max(b0, int(math.floor(max(ws, we - 1e-6)))))
        for b in range(b0, b1 + 1):
            speech_activity[b] = 1

    bin_total = [0] * n_bins
    bin_good = [0] * n_bins
    for r in video_records or []:
        b = int(math.floor(max(0.0, float(r["t"]))))
        if 0 <= b < n_bins:
            bin_total[b] += 1
            if r.get("face_found") and r.get("eye_contact"):
                bin_good[b] += 1

    eye_contact_rate = [
        round(bin_good[b] / bin_total[b], 3) if bin_total[b] > 0 else None
        for b in range(n_bins)
    ]

    norm_fillers = []
    for fm in filler_markers or []:
        t_val = float(fm["t"])
        b_idx = min(n_bins - 1, max(0, int(math.floor(t_val))))
        norm_fillers.append({"t": round(t_val, 3), "bin": b_idx, "word": str(fm.get("word", ""))})

    return {
        "n_bins": n_bins,
        "duration_s": round(duration_s, 2),
        "times": list(range(n_bins)),
        "speech_activity": speech_activity,
        "eye_contact_rate": eye_contact_rate,
        "filler_markers": norm_fillers,
        "speech_window": list(speech_window) if speech_window[0] is not None else None,
    }


def _merge_speaking_intervals(
    aligned_words: list[dict[str, Any]],
    start_bound: float,
    end_bound: float,
) -> list[tuple[float, float]]:
    raw_ivs = []
    for w in aligned_words or []:
        s = max(start_bound, float(w.get("session_start", 0.0)))
        e = min(end_bound, float(w.get("session_end", s)))
        if e > s:
            raw_ivs.append((s, e))
    if not raw_ivs:
        return []
    raw_ivs.sort()
    merged = [raw_ivs[0]]
    for s, e in raw_ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe + 0.02:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _in_intervals(t: float, intervals: list[tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s <= t <= e:
            return True
    return False


def compute_combined_insights(
    video_records: list[dict[str, Any]],
    aligned_words: list[dict[str, Any]],
    speech_window: tuple[float | None, float | None],
) -> list[str]:
    """
    Compute data-backed combined audio+video insights.
    Each insight is shown ONLY when BOTH compared segments have >= 3.0 s of data.
    """
    win_s, win_e = speech_window
    if win_s is None or win_e is None or not video_records or not aligned_words:
        return []
    win_len = win_e - win_s
    if win_len < COMBINED_INSIGHT_MIN_SEGMENT_S:
        return []

    win_records = [r for r in video_records if win_s <= r["t"] <= win_e]
    if not win_records:
        return []

    speaking_ivs = _merge_speaking_intervals(aligned_words, win_s, win_e)
    pause_ivs: list[tuple[float, float]] = []
    for idx in range(1, len(speaking_ivs)):
        gap_s = speaking_ivs[idx - 1][1]
        gap_e = speaking_ivs[idx][0]
        if gap_e > gap_s:
            pause_ivs.append((gap_s, gap_e))

    speak_dur = sum(e - s for s, e in speaking_ivs)
    pause_dur = sum(e - s for s, e in pause_ivs)

    speak_frames = [r for r in win_records if _in_intervals(r["t"], speaking_ivs)]
    pause_frames = [r for r in win_records if _in_intervals(r["t"], pause_ivs)]

    insights: list[str] = []

    # 1. Eye contact while speaking vs during pauses
    if (
        speak_dur >= COMBINED_INSIGHT_MIN_SEGMENT_S
        and pause_dur >= COMBINED_INSIGHT_MIN_SEGMENT_S
        and speak_frames
        and pause_frames
    ):
        sp_ec = sum(1 for r in speak_frames if r.get("face_found") and r.get("eye_contact")) / len(speak_frames) * 100.0
        pa_ec = sum(1 for r in pause_frames if r.get("face_found") and r.get("eye_contact")) / len(pause_frames) * 100.0
        insights.append(
            f"Eye contact was {scoring.fmt_pct(sp_ec)} while speaking and {scoring.fmt_pct(pa_ec)} during pauses."
        )

    # 2. Looking-down rate during pauses longer than 0.7 s vs while speaking
    long_pauses = [(s, e) for s, e in pause_ivs if (e - s) > LONG_PAUSE_THRESHOLD_S]
    long_pause_dur = sum(e - s for s, e in long_pauses)
    lp_frames = [r for r in win_records if _in_intervals(r["t"], long_pauses)]
    if (
        long_pause_dur >= COMBINED_INSIGHT_MIN_SEGMENT_S
        and speak_dur >= COMBINED_INSIGHT_MIN_SEGMENT_S
        and lp_frames
        and speak_frames
    ):
        lp_down = sum(1 for r in lp_frames if r.get("face_found") and r.get("looking_down")) / len(lp_frames) * 100.0
        sp_down = sum(1 for r in speak_frames if r.get("face_found") and r.get("looking_down")) / len(speak_frames) * 100.0
        insights.append(
            f"Looking down occurred {scoring.fmt_pct(lp_down)} during pauses over 0.7 s vs. {scoring.fmt_pct(sp_down)} while speaking."
        )

    # 3. Eye contact in the first 5 s vs the last 5 s of the answer (>= 10 s guarantees two disjoint 5 s >= 3 s segments)
    if win_len >= 10.0:
        first_end = win_s + 5.0
        last_start = win_e - 5.0
        first_frames = [r for r in win_records if win_s <= r["t"] <= first_end]
        last_frames = [r for r in win_records if last_start <= r["t"] <= win_e]
        if len(first_frames) >= 3 and len(last_frames) >= 3:
            first_span = max(r["t"] for r in first_frames) - min(r["t"] for r in first_frames)
            last_span = max(r["t"] for r in last_frames) - min(r["t"] for r in last_frames)
            if first_span >= COMBINED_INSIGHT_MIN_SEGMENT_S and last_span >= COMBINED_INSIGHT_MIN_SEGMENT_S:
                ec_first = sum(1 for r in first_frames if r.get("face_found") and r.get("eye_contact")) / len(first_frames) * 100.0
                ec_last = sum(1 for r in last_frames if r.get("face_found") and r.get("eye_contact")) / len(last_frames) * 100.0
                insights.append(
                    f"Eye contact was {scoring.fmt_pct(ec_first)} in the first 5 s of your answer vs. {scoring.fmt_pct(ec_last)} in the last 5 s."
                )

    return insights


def transcribe_wav_file(
    wav_path: str,
    question: str,
    model_tuple: tuple[Any, str],
    pcm_16k: np.ndarray,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run local Whisper STT on a 16 kHz mono WAV file and compute speech timing."""
    model, model_label = model_tuple
    if model is None:
        return None, "Transcription model not available. Run: pip install faster-whisper"

    prompt = build_stt_prompt(question)
    segments_list = []
    word_items: list[dict[str, Any]] = []
    try:
        segments, _info = model.transcribe(
            wav_path,
            language="en",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            word_timestamps=True,
            initial_prompt=prompt,
        )
        segments_list = list(segments)
        transcript = " ".join(s.text.strip() for s in segments_list).strip()
        for seg in segments_list:
            for w in (getattr(seg, "words", None) or []):
                w_txt = str(getattr(w, "word", "")).strip()
                if w_txt:
                    word_items.append({
                        "word": w_txt,
                        "start": float(getattr(w, "start", 0.0)),
                        "end": float(getattr(w, "end", 0.0)),
                        "prob": float(getattr(w, "probability", 1.0)),
                    })
    except TypeError:
        res_dict = model.transcribe(wav_path, language="en")
        transcript = str(res_dict.get("text", "")).strip()

    if not transcript:
        return None, "No speech detected, so there is nothing to score."

    audio_dur = pcm_16k.size / float(AUDIO_SAMPLE_RATE)
    timing = scoring.compute_speech_timing(
        word_items,
        segments_list,
        pcm_16k.astype(np.float32),
        AUDIO_SAMPLE_RATE,
        audio_dur,
    )
    return {
        "transcript": transcript,
        "word_items": word_items,
        "model_label": model_label,
        "audio_duration_s": round(audio_dur, 2),
        "speech_duration_s": timing["speech_duration_s"],
        "pause_ratio": timing["pause_ratio"],
        "longest_pause_s": timing["longest_pause_s"],
    }, None


def analyze_session(
    snapshot: dict[str, Any],
    question: str,
    transcribe_fn: Callable[[str, str, np.ndarray], tuple[dict[str, Any] | None, str | None]] | None = None,
    override_transcript: str | None = None,
    cached_asr: dict[str, Any] | None = None,
    status_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    End-to-end Step 3 + Step 4 analysis from a SessionStore snapshot.
    Supports both initial Stop run and instant Re-score using cached ASR + stored video.
    """
    def _progress(msg: str) -> None:
        if status_cb:
            status_cb(msg)

    pcm = snapshot.get("pcm_16k")
    if pcm is None:
        pcm = np.zeros(0, dtype=np.int16)
    session_dur = float(snapshot.get("duration_s") or 0.0)
    audio_dur = float(snapshot.get("audio_duration_s") or (pcm.size / float(AUDIO_SAMPLE_RATE)))

    wav_path = None
    try:
        # Step 1: save 16 kHz mono WAV when performing fresh ASR
        if cached_asr is None:
            fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            write_wav_16k_mono(pcm, wav_path, AUDIO_SAMPLE_RATE)

            if session_dur < MIN_SESSION_DURATION_SECONDS and override_transcript is None:
                return {
                    "status": "too_short",
                    "error": f"Session too short ({session_dur:.1f} s). Record for at least 3 seconds.",
                    "overall_score": None,
                    "session_duration_s": session_dur,
                }

            if pcm.size == 0:
                return {
                    "status": "no_speech",
                    "error": "No speech detected, so there is nothing to score.",
                    "overall_score": None,
                    "session_duration_s": session_dur,
                }

            rms_int16 = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if pcm.size > 0 else 0.0
            if rms_int16 < SILENT_PCM_RMS_MIN:
                return {
                    "status": "no_speech",
                    "error": "No speech detected, so there is nothing to score.",
                    "overall_score": None,
                    "session_duration_s": session_dur,
                }

            _progress("Transcribing")
            if transcribe_fn is None:
                raise RuntimeError("transcribe_fn must be supplied when cached_asr is None.")
            asr, asr_err = transcribe_fn(wav_path, question, pcm)
            if asr_err or asr is None:
                return {
                    "status": "no_speech",
                    "error": asr_err or "No speech detected, so there is nothing to score.",
                    "overall_score": None,
                    "session_duration_s": session_dur,
                }
        else:
            asr = dict(cached_asr)

        _progress("Scoring")
        raw_transcript = asr["transcript"]
        active_text = override_transcript.strip() if (override_transcript is not None and override_transcript.strip()) else raw_transcript
        was_edited = bool(override_transcript is not None and active_text != raw_transcript)

        stats = scoring.analyze_text_stats(active_text)
        active_wc = stats["word_count"]
        raw_wc = len(active_text.split()) if active_text else 0
        word_items = asr.get("word_items") or []
        speech_s = float(asr.get("speech_duration_s") or 0.0)
        pause_ratio = float(asr.get("pause_ratio") or 0.0)
        longest_pause_s = float(asr.get("longest_pause_s") or 0.0)

        active_word_items = None if was_edited else word_items
        active_fillers = scoring.count_fillers(active_text, word_items=active_word_items)

        # Step 3.3: align speech window onto shared clock
        audio_origin_t = snapshot.get("first_audio_start_t")
        speech_win_s, speech_win_e, aligned_words = detect_speech_window(
            word_items,
            audio_origin_t=audio_origin_t if audio_origin_t is not None else 0.0,
            audio_duration_s=audio_dur,
        )

        # Step 3.4: windowed visual metrics inside speech window + whole-session visual metrics
        video_records = snapshot.get("video_records") or []
        whole_video_snap = aggregate_visual_records(
            video_records,
            resolution=snapshot.get("resolution", ""),
            active_detector=snapshot.get("active_detector", "Unknown"),
        )
        window_video_snap = aggregate_visual_records(
            video_records,
            resolution=snapshot.get("resolution", ""),
            active_detector=snapshot.get("active_detector", "Unknown"),
            start_t=speech_win_s,
            end_t=speech_win_e,
        )

        exclusion_reasons: dict[str, str] = {}
        if snapshot.get("camera_disabled_or_missing") or not video_records:
            v_score, v_data, v_err = None, None, "Visual excluded: no camera"
            exclusion_reasons["Visual"] = v_err
        else:
            v_score, v_data, v_err = scoring.score_visual(window_video_snap)
            if v_err:
                wt = (window_video_snap or {}).get("total_analyzed", 0)
                wf = (window_video_snap or {}).get("face_frames", 0)
                v_err = (
                    f"{wt} frames captured inside answer window, "
                    f"{wf} with a detectable face ({scoring.MIN_VISUAL_FACE_FRAMES} with a face needed)"
                )
                exclusion_reasons["Visual"] = v_err

        _, whole_v_data, _ = scoring.score_visual(whole_video_snap)

        # Step 3.5: Score Answer and Voice using existing rubric and gates
        a_score, a_metrics = scoring.score_answer(
            active_text,
            question,
            speech_s,
            word_items=active_word_items,
        )
        answer_gated = bool(a_metrics.get("gated"))
        gate_reason = a_metrics.get("gate_reason")
        if answer_gated and gate_reason:
            exclusion_reasons["Answer"] = gate_reason

        vo_score, vo_metrics = scoring.score_voice(
            active_wc,
            speech_s,
            active_fillers,
            pause_ratio=pause_ratio,
        )
        if vo_metrics.get("gated") and vo_metrics.get("gate_reason"):
            exclusion_reasons["Voice"] = vo_metrics["gate_reason"]

        overall, components, excluded = scoring.compute_overall(
            v_score, vo_score, a_score, exclusion_reasons=exclusion_reasons
        )

        _progress("Building report")
        strengths, improvements = scoring.generate_insights(
            v_data, active_fillers, vo_metrics, a_metrics, speech_s
        )
        combined_insights = compute_combined_insights(
            video_records, aligned_words, (speech_win_s, speech_win_e)
        )
        filler_timestamps = extract_filler_timestamps(aligned_words, active_fillers)
        timeline = compute_session_timeline(
            duration_s=max(session_dur, speech_win_e or 0.0, audio_dur),
            video_records=video_records,
            aligned_words=aligned_words,
            filler_markers=filler_timestamps,
            speech_window=(speech_win_s, speech_win_e),
        )

        return {
            "status": "ok",
            "error": None,
            "question": question,
            "raw_transcript": raw_transcript,
            "active_transcript": active_text,
            "transcript_edited": was_edited,
            "raw_word_count": raw_wc,
            "word_count": active_wc,
            "unique_words": stats["unique_words"],
            "sentence_count": stats["sentence_count"],
            "word_items": word_items,
            "aligned_words": aligned_words,
            "filler_counts": active_fillers,
            "filler_timestamps": filler_timestamps,
            "model_label": asr.get("model_label", "unknown"),
            "session_duration_s": round(session_dur, 2),
            "audio_duration_s": round(audio_dur, 2),
            "speech_duration_s": speech_s,
            "pause_ratio": pause_ratio,
            "longest_pause_s": longest_pause_s,
            "speech_window": (speech_win_s, speech_win_e),
            "first_video_t": snapshot.get("first_video_t"),
            "first_audio_start_t": snapshot.get("first_audio_start_t"),
            "clock_offset_s": snapshot.get("clock_offset_s"),
            "answer_score": a_score,
            "answer_metrics": a_metrics,
            "answer_gated": answer_gated,
            "gate_reason": gate_reason,
            "voice_score": vo_score,
            "voice_metrics": vo_metrics,
            "wpm": vo_metrics.get("wpm"),
            "visual_score": v_score,
            "visual_data": v_data,
            "visual_error": v_err,
            "whole_visual_snap": whole_video_snap,
            "whole_visual_data": whole_v_data,
            "window_visual_snap": window_video_snap,
            "overall_score": overall,
            "components": components,
            "excluded_components": excluded,
            "strengths": strengths,
            "improvements": improvements,
            "combined_insights": combined_insights,
            "timeline": timeline,
            "cached_asr": asr,
        }
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except OSError:
                pass
