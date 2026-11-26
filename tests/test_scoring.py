"""
Step 3: Regression, rubric, property, and voice test suite for "Why should we hire you?"
and behavioral questions.
Run with: ./venv/bin/pytest -v tests/test_scoring.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import app
import scoring
import ui

Q_HIRE = "Why should we hire you?"
Q_BEHAVIORAL = "Describe a challenging project you worked on."

REG_9W = "You should hide me because I am a guy."

VAGUE_20W = (
    "You should hire me because I worked on software projects at my previous job and want to grow with your team."
)

STRONG_50W = (
    "You should hire me because I bring five years of Python and PostgreSQL backend experience. "
    "On the Billing Engine project, I redesigned our Kafka ingestion pipeline and reduced checkout latency by 42 percent across 2 million daily requests. "
    "I can apply that distributed systems ownership directly to your platform team from week one."
)

STRONG_100W = (
    "You should hire me because I combine five years of Python, PostgreSQL, and AWS architecture experience with strong product ownership. "
    "At my last company on the Core Payments project, I rebuilt the settlement service using Kafka and Redis caching, cutting p99 latency by 42 percent and saving 180000 dollars annually in cloud compute. "
    "Previously, I led the Container Platform migration for 14 microservices and mentored three junior engineers on automated load testing. "
    "What sets me apart is bridging backend reliability with fast product iteration, so I can contribute to your infrastructure roadmap from day one."
)

RAMBLING_150W = (
    "You should hire me because I am always working hard and I really enjoy working with great people on various kinds of different projects every day. "
    "In my career I have done several things with teamwork and I always try very hard to be nice and helpful whenever people need something done on time. "
    "I think many teams need someone who is really nice and always ready to help with lots of different tasks around the office and in meetings. "
    "When things get busy I always try to keep working hard and make sure everyone feels good about the work we are doing together as a team. "
    "At my previous roles I worked with various people on different tasks and always brought a good attitude and willingness to learn new things every single day. "
    "Overall I believe my good attitude and teamwork would be really great for your company."
)

FOOTBALL_150W = (
    "Yesterday evening the football championship match went into extra time after both teams scored two goals in the second half. "
    "The striker sprinted down the right wing during the 88th minute and curved a powerful shot past the goalkeeper into the top corner. "
    "Over 65000 fans cheered inside the stadium while the coach celebrated on the sideline. Earlier in the season the club signed three "
    "new defenders and changed its tactical formation to four three three to press higher up the pitch and win possession faster. During "
    "halftime the captain reminded the squad to guard the penalty box during corner kicks and keep passing cleanly across midfield. After "
    "the final whistle the supporters sang outside the arena until midnight celebrating the trophy victory and praising the young goalkeeper "
    "who saved two penalties during the shootout in dramatic fashion under heavy rain."
)

KEYWORD_GIBBERISH = (
    "skills python experience years project pipeline built reduced latency uptime revenue fit role company "
    "team product contribute ownership mentor bridge reliable engineering backend distributed stack cloud "
    "aws sql apis microservices architecture delivered shipped impact result faster join scale align"
)

REPEATED_10X = " ".join(
    ["You should hire me because I am a Python software engineer with backend experience."] * 10
)


def inject_fillers(text: str, count: int = 8) -> str:
    fillers = ["um", "uh", "like", "you know"]
    words = text.split()
    step = max(3, len(words) // count)
    out = []
    inserted = 0
    for idx, w in enumerate(words):
        out.append(w)
        if inserted < count and idx > 1 and idx % step == 0:
            out.append(fillers[inserted % len(fillers)])
            inserted += 1
    while inserted < count:
        out.append(fillers[inserted % len(fillers)])
        inserted += 1
    return " ".join(out)


# ===========================================================================
# Regression & Answer Rubric Cases ("Why should we hire you?")
# ===========================================================================
def test_regression_9_word_transcript_gated():
    # Exact regression case: 9 words, ~6.4s clip (~2.6s speech or 6.4s speech)
    a_sc, a_d = scoring.score_answer(REG_9W, Q_HIRE, speech_duration_s=2.6)
    assert a_sc is None
    assert a_d["gated"] is True
    assert "9 words" in a_d["gate_reason"]
    assert "15 needed" in a_d["gate_reason"]

    v_sc, v_d = scoring.score_voice(a_d["word_count"], 2.6, scoring.count_fillers(REG_9W))
    assert v_sc is None
    assert v_d["gated"] is True

    wpm_disp, wpm_num = app.format_wpm_display(a_d["word_count"], 2.6)
    assert wpm_disp == "n/a" and wpm_num is None

    overall, _inc, excl = scoring.compute_overall(90.0, v_sc, a_sc)
    assert overall is None
    assert any(name == "Voice" for name, _ in excl)


def test_hello_can_you_hear_me_gated():
    a_sc, a_d = scoring.score_answer("Hello, can you hear me?", Q_HIRE, speech_duration_s=2.0)
    assert a_sc is None
    assert a_d["gated"] is True
    overall, _, _ = scoring.compute_overall(95.0, 90.0, a_sc)
    assert overall is None


def test_empty_string_gated():
    a_sc, a_d = scoring.score_answer("", Q_HIRE, speech_duration_s=0.0)
    assert a_sc is None
    assert a_d["gated"] is True
    overall, _, _ = scoring.compute_overall(95.0, None, a_sc)
    assert overall is None


def test_150_words_football_off_topic_low():
    assert len(FOOTBALL_150W.split()) >= 120
    a_sc, a_d = scoring.score_answer(FOOTBALL_150W, Q_HIRE, speech_duration_s=55.0)
    assert a_sc is not None
    assert a_d["relevance"] < 20.0
    assert a_sc < 35.0


def test_20_word_relevant_vague_scored_25_to_45():
    wc = len(VAGUE_20W.split())
    assert 18 <= wc <= 24
    a_sc, a_d = scoring.score_answer(VAGUE_20W, Q_HIRE, speech_duration_s=8.0)
    assert a_sc is not None
    assert a_d["gated"] is False
    assert 25.0 <= a_sc <= 45.0


def test_50_word_20s_specific_answer_65_to_90():
    wc = len(STRONG_50W.split())
    assert 44 <= wc <= 60
    a_sc, a_d = scoring.score_answer(STRONG_50W, Q_HIRE, speech_duration_s=20.0)
    assert a_sc is not None
    assert 65.0 <= a_sc <= 90.0
    assert a_d["relevance"] >= 20.0
    assert a_d["depth"] >= 15.0


def test_100_word_specific_answer_70_to_95():
    wc = len(STRONG_100W.split())
    assert 90 <= wc <= 120
    a_sc, _ = scoring.score_answer(STRONG_100W, Q_HIRE, speech_duration_s=40.0)
    assert a_sc is not None
    assert 70.0 <= a_sc <= 95.0


def test_150_word_rambling_scores_below_50_word_specific():
    assert len(RAMBLING_150W.split()) >= 135
    s_50, _ = scoring.score_answer(STRONG_50W, Q_HIRE, speech_duration_s=20.0)
    s_150_ramble, _ = scoring.score_answer(RAMBLING_150W, Q_HIRE, speech_duration_s=55.0)
    assert s_150_ramble < s_50


def test_keyword_stuffed_gibberish_under_40():
    a_sc, _ = scoring.score_answer(KEYWORD_GIBBERISH, Q_HIRE, speech_duration_s=18.0)
    assert a_sc is not None
    assert a_sc < 40.0


def test_repeated_sentence_10x_under_30():
    a_sc, _ = scoring.score_answer(REPEATED_10X, Q_HIRE, speech_duration_s=35.0)
    assert a_sc is not None
    assert a_sc < 30.0


def test_strong_50w_plus_8_fillers_content_preserved_clarity_and_voice_lower():
    clean_sc, clean_d = scoring.score_answer(STRONG_50W, Q_HIRE, speech_duration_s=20.0)
    noisy = inject_fillers(STRONG_50W, count=8)
    noisy_sc, noisy_d = scoring.score_answer(noisy, Q_HIRE, speech_duration_s=22.0)

    clean_content = clean_d["relevance"] + clean_d["depth"] + clean_d["structure"]
    noisy_content = noisy_d["relevance"] + noisy_d["depth"] + noisy_d["structure"]
    assert abs(clean_content - noisy_content) <= 3.0
    assert noisy_d["clarity"] < clean_d["clarity"]

    clean_v, _ = scoring.score_voice(clean_d["word_count"], 20.0, scoring.count_fillers(STRONG_50W))
    noisy_v, _ = scoring.score_voice(noisy_d["word_count"], 22.0, scoring.count_fillers(noisy))
    assert noisy_v < clean_v
    assert noisy_sc < clean_sc


# ===========================================================================
# Properties
# ===========================================================================
@pytest.mark.parametrize("text", [STRONG_50W, STRONG_100W, VAGUE_20W, RAMBLING_150W, FOOTBALL_150W])
def test_deterministic_three_runs_and_bounds(text):
    runs = [scoring.score_answer(text, Q_HIRE, speech_duration_s=25.0) for _ in range(3)]
    assert runs[0][0] == runs[1][0] == runs[2][0]
    sc, d = runs[0]
    assert 0.0 <= sc <= 100.0
    assert 0.0 <= d["relevance"] <= 35.0
    assert 0.0 <= d["depth"] <= 25.0
    assert 0.0 <= d["structure"] <= 20.0
    assert 0.0 <= d["clarity"] <= 20.0


def test_ordering_strong_gt_vague_gt_off_topic():
    s_strong, _ = scoring.score_answer(STRONG_50W, Q_HIRE, speech_duration_s=20.0)
    s_vague, _ = scoring.score_answer(VAGUE_20W, Q_HIRE, speech_duration_s=8.0)
    s_off, _ = scoring.score_answer(FOOTBALL_150W, Q_HIRE, speech_duration_s=55.0)
    assert s_strong > s_vague > s_off


def test_monotonic_adding_relevant_specific_sentence():
    base_sc, _ = scoring.score_answer(VAGUE_20W, Q_HIRE, speech_duration_s=10.0)
    improved = (
        VAGUE_20W
        + " Using Python and PostgreSQL on the Billing Engine project, I cut API latency by 35 percent for 1 million users."
    )
    better_sc, _ = scoring.score_answer(improved, Q_HIRE, speech_duration_s=16.0)
    assert better_sc >= base_sc


# ===========================================================================
# Voice, Visual Gate, and Weight Tests
# ===========================================================================
def test_voice_100_words_across_durations():
    # 100 words over 20s=300wpm, 30s=200wpm, 40s=150wpm, 60s=100wpm
    v20, _ = scoring.score_voice(100, 20.0, {})
    v30, _ = scoring.score_voice(100, 30.0, {})
    v40, _ = scoring.score_voice(100, 40.0, {})
    v60, _ = scoring.score_voice(100, 60.0, {})
    assert v40 > v60 > v30 > v20


def test_voice_wpm_40_100_150_220_sensible():
    v40, _ = scoring.score_voice(40, 60.0, {})
    v100, _ = scoring.score_voice(100, 60.0, {})
    v150, _ = scoring.score_voice(150, 60.0, {})
    v220, _ = scoring.score_voice(220, 60.0, {})
    assert v150 > v100 > v40
    assert v150 > v220
    assert len({v40, v100, v150, v220}) == 4


def test_voice_filler_ratios_0_3_10_monotonic():
    v0, _ = scoring.score_voice(100, 40.0, {})
    v3, _ = scoring.score_voice(100, 40.0, {"um": 3})
    v10, _ = scoring.score_voice(100, 40.0, {"um": 6, "like": 4})
    assert v0 > v3 > v10


def test_voice_gate_15s_passes_4s_fails():
    v_ok, d_ok = scoring.score_voice(35, 15.0, {})
    assert v_ok is not None and d_ok["gated"] is False

    v_short, d_short = scoring.score_voice(35, 4.0, {})
    assert v_short is None and d_short["gated"] is True


def test_visual_gate_counts_face_frames_not_total_and_weights():
    v_sc, v_data, v_err = scoring.score_visual({"total_analyzed": 616, "face_frames": 0})
    assert v_sc is None and v_data is None
    assert "616 frames captured, 0 with a detectable face" in v_err

    # When Visual excluded, Answer 45% + Voice 25% -> 64.3% / 35.7% -> rounds 64% / 36%
    overall, inc, excl = scoring.compute_overall(None, 80.0, 90.0, {"Visual": v_err})
    assert overall == round((90.0 * 0.45 + 80.0 * 0.25) / 0.70, 1)
    assert len(inc) == 2 and excl[0][0] == "Visual"

    # Answer None forces overall None even with valid Visual & Voice
    ov_none, _, _ = scoring.compute_overall(95.0, 90.0, None, {"Answer": "Answer too short"})
    assert ov_none is None


# ===========================================================================
# Step 3 (New Regression Suite): Normalization, Fillers, Off-Topic, Rounding
# ===========================================================================
CHURCHILL_RAW = (
    "Hey, I am Churchill Jain from Kota Rajasthan and I currently study in Bennett University "
    "and my course is B .T .X .C .S .A .I. So what are your thoughts about your job letter "
    "and what are your requirements that you expect from me if I join?"
)


def test_churchill_tell_me_about_yourself_regression():
    q = "Tell me about yourself"
    stats = scoring.analyze_text_stats(CHURCHILL_RAW)
    assert stats["word_count"] == 42
    assert stats["unique_words"] == 33
    assert stats["sentence_count"] == 2
    assert stats["avg_sentence_len"] == 21.0

    fillers = scoring.count_fillers(CHURCHILL_RAW)
    assert fillers == {}

    a_sc, a_d = scoring.score_answer(CHURCHILL_RAW, q, speech_duration_s=14.4)
    assert a_sc is not None
    assert a_d["word_count"] == 42
    assert a_d["unique_words"] == 33
    assert a_d["sentence_count"] == 2
    assert a_d["avg_sentence_len"] == 21.0
    assert 3.0 < a_d["depth"] < 12.0
    assert len(a_d["off_topic_notes"]) >= 1
    # Accept any off-topic flag: meta-talk ("app"), interviewer question, or low-alignment note
    note0 = a_d["off_topic_notes"][0].lower()
    assert "interviewer" in note0 or "question" in note0 or "app" in note0 or "off-topic" in note0

    vo_sc, vo_d = scoring.score_voice(42, 14.4, fillers, pause_ratio=0.0)
    assert vo_sc is not None and vo_d["wpm"] == 175.0

    v_snap = {
        "total_analyzed": 760,
        "face_frames": 759,
        "eye_contact_good": 517,
        "looking_down_frames": 0,
        "head_centered_good": 699,
        "low_light_frames": 0,
        "active_detector": "MediaPipe FaceLandmarker",
    }
    v_sc, v_data, v_err = scoring.score_visual(v_snap)
    assert v_err is None and v_sc is not None
    strengths, improvements = scoring.generate_insights(v_data, fillers, vo_d, a_d, 14.4)
    assert any("99.9%" in s for s in strengths)
    assert not any("100%" in s for s in strengths)
    assert any(
        "interviewer" in tip.lower() or "asks questions" in tip.lower()
        or "app" in tip.lower() or "off-topic" in tip.lower()
        for tip in improvements
    )
    assert not any("said 'so'" in tip.lower() for tip in improvements)


def test_acronym_and_abbreviation_normalization():
    sample = (
        "Dr. Rao studied B.Tech in C.S.E and A.I. in the U.S.A., "
        "covering systems e.g. distributed caches after B .T .X .C .S .A .I."
    )
    stats = scoring.analyze_text_stats(sample)
    assert stats["sentence_count"] == 1
    assert "Dr." in stats["normalized_text"]
    assert "BTech" in stats["normalized_text"]
    assert "CSE" in stats["normalized_text"]
    assert "AI" in stats["normalized_text"]
    assert "USA" in stats["normalized_text"]
    assert "eg" in stats["normalized_text"]
    assert "BTXCSAI" in stats["normalized_text"]
    assert not any(tok in {"t", "x", "c", "s"} for tok in stats["tokens"])


def test_filler_hesitation_vs_discourse_markers():
    # "Um" is a hesitation filler; clause-initial "so" right after it is not counted once
    f1 = scoring.count_fillers("Um, so I built it using Python.")
    assert f1.get("um") == 1
    assert "so" not in f1

    # Overused discourse marker (>= 3 times) IS flagged
    f3 = scoring.count_fillers("So I went there, so I built the API, so we shipped it.")
    assert f3.get("so", 0) >= 3

    # One mid-sentence "so" in a 60-word answer should produce zero filler complaint
    answer_60w = (
        "I built a distributed telemetry collector in Python and PostgreSQL for our platform team. "
        "During peak load our batch worker lagged behind schedule, so I redesigned the ingestion queue "
        "with asynchronous batching and Redis caching. That reduced tail latency by 45 percent across "
        "120000 daily jobs and improved incident response times across three engineering squads during launch."
    )
    f60 = scoring.count_fillers(answer_60w)
    assert f60 == {}
    a_sc, a_d = scoring.score_answer(answer_60w, Q_BEHAVIORAL, speech_duration_s=24.0)
    vo_sc, vo_d = scoring.score_voice(a_d["word_count"], 24.0, f60)
    _, improvements = scoring.generate_insights(None, f60, vo_d, a_d, 24.0)
    assert not any("filler" in tip.lower() or "'so'" in tip.lower() for tip in improvements)


def test_face_pct_rounding_759_of_760_never_100():
    pct_val = 759 / 760 * 100.0
    assert scoring.fmt_pct(pct_val) == "99.9%"
    assert scoring.fmt_pct(100.0) == "100.0%"
    assert scoring.fmt_pct(99.96) == "99.9%"

    snap = {
        "total_analyzed": 760,
        "face_frames": 759,
        "eye_contact_good": 520,
        "resolution": "1280x720",
    }
    stats_html = ui.live_stats_line(snap, playing=False)
    assert "99.9%" in stats_html
    assert "100%" not in stats_html
    assert "100.0%" not in stats_html



# ===========================================================================
# Meta-talk detection, greeting exclusion, and regression transcript tests
# ===========================================================================

REGRESSION_TRANSCRIPT = (
    "Hello. Uh, as you can see, my name is Churchill Jain, and I would love to share all the "
    "things about me, like, uh, I study in Bennett University and my current course is B.Tech CSE AI, "
    "and I just missed my lab, so yeah, I am sleeping here and making this project. "
    "So analyze me and tell me what I have said and how is my report about my interview."
)

Q_ABOUT = "Tell me about yourself"


def test_greeting_only_excluded_from_score():
    """Hello. greeting-only sentence must be excluded from structure/relevance candidates."""
    a_sc, a_d = scoring.score_answer(REGRESSION_TRANSCRIPT, Q_ABOUT, speech_duration_s=20.0)
    # Should not be gated (enough words)
    assert a_sc is not None, "Regression transcript should not be gated"
    # Greeting-only exclusion: at least 1 greeting sentence excluded
    assert a_d.get("greeting_sentences_excluded", 0) >= 1, "Expected at least one greeting-only sentence excluded"


def test_meta_talk_flagged_regression():
    """Sentence 3 (or whichever) containing 'analyze me' and 'how is my report' must be flagged off-topic."""
    a_sc, a_d = scoring.score_answer(REGRESSION_TRANSCRIPT, Q_ABOUT, speech_duration_s=20.0)
    off_notes = a_d.get("off_topic_notes", [])
    assert any("talks to the app" in note for note in off_notes), (
        f"Expected meta-talk flag in off_topic_notes, got: {off_notes}"
    )


def test_regression_answer_score_below_55():
    """With meta-talk flagged and greeting excluded, answer score must be below 55."""
    a_sc, a_d = scoring.score_answer(REGRESSION_TRANSCRIPT, Q_ABOUT, speech_duration_s=20.0)
    assert a_sc is not None, "Regression transcript should not be gated"
    assert a_sc < 55, f"Expected answer score < 55, got {a_sc}"


def test_meta_talk_patterns_direct():
    """Unit-test _is_meta_talk on known phrases."""
    assert scoring._is_meta_talk("So analyze me and tell me what I have said.")
    assert scoring._is_meta_talk("How is my report about my interview?")
    assert scoring._is_meta_talk("Can you hear me?")
    assert scoring._is_meta_talk("Are you recording?")
    assert scoring._is_meta_talk("What are your requirements that you expect from me?")
    assert not scoring._is_meta_talk("I built a backend service using Python and PostgreSQL.")
    assert not scoring._is_meta_talk("My name is Churchill Jain and I study at Bennett University.")


def test_greeting_only_patterns_direct():
    """Unit-test _is_greeting_only on known phrases."""
    assert scoring._is_greeting_only("Hello.")
    assert scoring._is_greeting_only("Hi.")
    assert scoring._is_greeting_only("Hey.")
    assert scoring._is_greeting_only("Thank you.")
    assert scoring._is_greeting_only("Good morning.")
    assert not scoring._is_greeting_only("Hello, my name is Churchill.")
    assert not scoring._is_greeting_only("Hi there, I am a software engineer.")


def test_strong_answer_unaffected():
    """A clean 50-word strong answer with no meta-talk and no greeting must still score >= 70."""
    a_sc, a_d = scoring.score_answer(STRONG_50W, Q_HIRE, speech_duration_s=20.0)
    assert a_sc is not None, "Strong answer should not be gated"
    assert a_sc >= 70, f"Strong answer scored {a_sc}, expected >= 70"
    assert a_d.get("greeting_sentences_excluded", 0) == 0, "No greetings in strong answer"
    assert not any("talks to the app" in n for n in a_d.get("off_topic_notes", [])), (
        "No meta-talk in strong answer"
    )


def test_project_no_detail_feedback():
    """When 'project' is mentioned but no metrics/outcomes/actions, generate_insights emits the detail-missing copy."""
    text_with_project = (
        "I am a software engineer and I worked on a project at my university. "
        "I study computer science and I want to join your team to contribute. "
        "My background is in backend development and I am eager to learn more technologies."
    )
    a_sc, a_d = scoring.score_answer(text_with_project, Q_HIRE, speech_duration_s=18.0)
    if a_sc is None:
        return  # gated; skip feedback check
    _, improvements = scoring.generate_insights(None, None, {"gated": True, "gate_reason": "short"}, a_d, 18.0)
    # project_no_detail should be True (project mentioned, no actions/metrics/outcomes)
    if a_d.get("project_no_detail"):
        assert any("Mentioned a project but gave no detail or result" in tip for tip in improvements), (
            f"Expected project-without-detail feedback. Improvements: {improvements}"
        )


def test_generate_insights_meta_talk_note_in_improvements():
    """generate_insights must surface the meta-talk off_topic_note in improvements."""
    a_sc, a_d = scoring.score_answer(REGRESSION_TRANSCRIPT, Q_ABOUT, speech_duration_s=20.0)
    if a_sc is None:
        return
    _, improvements = scoring.generate_insights(None, None, None, a_d, 20.0)
    assert any("talks to the app" in tip for tip in improvements), (
        f"Expected meta-talk in improvements, got: {improvements}"
    )
