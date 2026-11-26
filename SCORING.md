# Scoring Audit (`SCORING.md`)

Audit of the scoring and audio/visual pipeline prior to Step 2 fixes, including verification of the 9-word regression case (`"Why should we hire you?"` -> `"You should hide me because I am a guy."`).

---

## 1. Current Metrics Inventory

### 1.1 Visual Score (`scoring.score_visual`)
- **Inputs**: `video_snapshot` dict (`total_analyzed`, `face_frames`, `eye_frames`, `eye_contact_good`, `head_centered`, `looking_down_frames`, `low_light_frames`).
- **Current Gate**: `total_analyzed < 60` (checks analyzed frames, NOT detected-face frames!).
- **UI Bug Found**: `app.py:616` renders `f"Insufficient video data ({frames}/{MIN_VIDEO_FRAMES} frames)."` — if `frames > 60` with `0` faces (or before report re-sync), it shows confusing `N/60` text.
- **Formula**: `0.30 * face_pct + 0.40 * contact_pct + 0.30 * head_pct`.

### 1.2 Audio & WPM (`app.process_audio` + `scoring.compute_speech_duration_from_segments`)
- **Clip duration**: `wf.getnframes() / wf.getframerate()`.
- **Speech duration**: Sums `[seg.start, seg.end]` from `faster-whisper` (`vad_filter=True`) — lacks per-word timestamps (`word_timestamps=True`) and does NOT explicitly exclude long internal pauses (`> 1.5s`) between words or report `pause_ratio` / `longest_pause`.
- **Transcription model**: `faster-whisper` `"base"` (`cpu`, `int8`), `initial_prompt="Umm, uhh, like, you know, basically, actually."` — lacks question context, risking homophone errors (`"hide"` vs `"hire"`). No word confidence highlights and no editable transcript textarea.

### 1.3 Voice Score (`scoring.score_voice`)
- **Current Gate**: Only checks `word_count == 0` or `speech_duration_s <= 0`. Missing minimum `20` words AND `6.0s` speech gate!
- **Formula**: `0.55 * wpm_score + 0.45 * filler_score`.
  - `wpm_score`: `120..160 -> 100`, piecewise linear down to `15`.
  - `filler_score`: `max(10, 100 - filler_ratio * 600)`.
  - Missing `pause_ratio` factor, and `0` fillers on tiny samples (<20 words) got `100` for free (`Voice = 77.2` on 9 words!).

### 1.4 Answer Score (`scoring.score_answer`)
- **Current Gate**: `< 15` words OR `< 3.0s` speech capped score at `<= 15.0` instead of returning `None` (`"Answer too short to score"`).
- **Sub-scores**: `Relevance (35) + Depth (25) + Structure (20) + Clarity (20)`.
- **20-second answer flaw**: Rubric `min_words` was `50..70`, penalizing concise `30..60` word answers inside `Relevance` (`len_sufficiency`), `Depth` (`word_pts`), `Structure` (`dev_ratio`), and `Clarity` (`clarity_scale`) instead of using a flat neutral `[30, 150]` word window with Depth driven by concrete specifics rather than word count.

### 1.5 Overall Score (`scoring.compute_overall`)
- **Nominal weights**: `Answer 45%`, `Visual 30%`, `Voice 25%` (re-normalized across non-`None` components; suppressed if `answer_gated`).

---

## 2. Regression Case Raw Values & Problem Audit

Input: Question = `"Why should we hire you?"`, Transcript = `"You should hide me because I am a guy."` (9 words), synthesized `6.16s` WAV (`2.0s` leading silence + speech + trailing silence):

- **Clip duration**: `6.16 s`
- **Speech duration (`vad_filter=True`)**: `2.56 s`
- **Word count**: `9`
- **WPM (clip length)**: `87.7 WPM` (legacy app reported `84.1 WPM` at `6.4s`)
- **WPM (speech-only)**: `210.9 WPM`
- **Filler count**: `0`
- **Voice score if ungated**: `77.2` (legacy code gave `78.0`)
- **Answer sub-scores (`scoring.py` before Step 2 fixes)**: `1.9` (`Relevance 0.0`, `Depth 0.1`, `Structure 0.4`, `Clarity 1.4`) — capped (`answer_gated=True`), whereas legacy app gave `8.0` and overall `46.2`!

### Verification of the 8 Problems
1. **9-word answer got an overall score**: **Confirmed** in the original app (`overall = 46.2`); partially addressed in the last pass (capped at `<=15`, overall hidden), still needed `answer_score = None` and explicit `"9 words, 15 needed"` / `>= 4s` speech gating.
2. **Weights under-weighted content (Voice 55 / Answer 45)**: **Confirmed** in the original app (`0.30 / 0.55 = 54.5%` Voice vs `45.5%` Answer). Now `Answer 45% / Visual 30% / Voice 25%` (when Visual is excluded -> `Answer 64% / Voice 36%`).
3. **WPM used whole clip length (`84.1 WPM` on 9 words / 6.4s)**: **Confirmed** (`9 / 6.16 * 60 = 87.7 WPM` vs speech-only `210.9 WPM`). Segment-level timestamps lacked word timestamps and >1.5s internal pause trimming.
4. **Voice score 78 with slow pace & 0 fillers on 9 words**: **Confirmed** (`score_voice` lacked a `>= 20 words AND >= 6s speech` gate and produced `77.2` on 9 words).
5. **Visual message showed `616/60` (`total` vs face-detected frames)**: **Confirmed** (`app.py:616` and `score_visual:668` checked `total_analyzed < 60` rather than requiring minimum face-detected frames and printing `"X frames captured, Y with a detectable face"`).
6. **Transcription confused `"hide"` for `"hire"`**: **Confirmed** (`base` had no question/domain prompt; testing `faster-whisper small` with question prompt returned `"You should hire me because I am a guy."` with `hire` confidence `1.00`, and editable transcript + low-confidence highlights are missing).
7. **Relevance was `0` (keyword overlap), no sub-scores/evidence**: **Confirmed** in original app; semantic MiniLM + rubric was added, but lacked `[30, 150]` neutral length window and concise `"Why should we hire you?"` 5-point rubric (`skills, experience/projects, results/impact, fit, differentiator`).
8. **Generic feedback & PDF missing excluded reasons**: **Confirmed** (`"Filler count was 0"` appeared without a 20-word voice gate, and PDF omitted exclusion reasons, transcript model, and edited status).
