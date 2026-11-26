"""
Transparent rubric scoring, normalized text metrics, and speech-time WPM.

Overall weights: Answer 45%, Visual 30%, Voice 25% (re-normalized across valid parts).
Answer score (0..100) = Relevance (35) + Depth (25) + Structure (20) + Clarity (20).
Target answer length window: 30 to 150 words (approx 12 to 60 seconds).
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

import numpy as np

logger = logging.getLogger("scoring")

# ===========================================================================
# Gating, STT Vocabulary, and Scoring Configuration (single source of truth)
# ===========================================================================
MIN_ANSWER_WORDS = 15
MIN_ANSWER_SPEECH_SECONDS = 4.0

MIN_VOICE_WORDS = 20
MIN_VOICE_SPEECH_SECONDS = 6.0
VOICE_SHORT_SAMPLE_SECONDS = 10.0

# SESSION: require 40 analyzed face frames inside the speech window
MIN_VISUAL_FACE_FRAMES = 40

LONG_PAUSE_EXCLUDE_SECONDS = 1.5
PAUSE_RATIO_COUNT_MIN_SECONDS = 0.35
WORD_LOW_CONFIDENCE_THRESHOLD = 0.50

TARGET_WORDS_MIN = 30
TARGET_WORDS_MAX = 150

OVERALL_WEIGHTS = {
    "Answer": 0.45,
    "Visual": 0.30,
    "Voice": 0.25,
}

# Editable domain & proper-noun hints passed into Whisper initial_prompt
STT_VOCAB_HINTS = [
    "B.Tech CSE AI",
    "Bennett University",
    "Kota, Rajasthan",
    "hire",
    "Python",
    "PostgreSQL",
    "Kafka",
    "AWS",
    "microservices",
    "architecture",
]

# Hesitation fillers always count; discourse markers do not count at sentence start
# or after pauses > 0.7s unless repeated 3+ times across the transcript.
HESITATION_FILLERS = ["um", "uh", "er", "ah", "hmm"]
DISCOURSE_MARKERS = ["so", "well", "okay", "right", "actually", "basically", "like", "you know"]
FILLER_WORDS = HESITATION_FILLERS + DISCOURSE_MARKERS

DISCOURSE_PAUSE_THRESHOLD_S = 0.70
DISCOURSE_OVERUSE_MIN_COUNT = 3

# Feedback appears only when >= 3 fillers OR filler_ratio >= 4%
MIN_FILLERS_FOR_FEEDBACK = 3
MIN_FILLER_RATIO_FOR_FEEDBACK = 0.04

# Smooth WPM scoring curve: best 125..175 WPM, gentle to 195, steeper >195 & <100
WPM_BAND_ANCHORS = np.array([0.0, 40.0, 75.0, 100.0, 125.0, 175.0, 195.0, 220.0, 260.0])
WPM_BAND_SCORES = np.array([10.0, 30.0, 58.0, 80.0, 100.0, 100.0, 84.0, 50.0, 15.0])

# Protected abbreviations that should never split sentences
ABBREVIATIONS = (
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "vs", "etc",
    "fig", "no", "st", "approx", "inc", "ltd",
)

VAGUE_WORDS = {
    "stuff", "things", "thing", "whatever", "something", "somehow", "while",
    "etc", "anything", "everything", "bit", "good", "nice", "great", "bad",
    "several", "various", "few", "different", "some", "many", "lots",
    "always", "really", "very", "basically", "hard", "teamwork", "tasks",
}

FUNCTION_WORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "it", "its",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "and", "or",
    "but", "that", "this", "these", "those", "is", "am", "are", "was", "were",
    "be", "been", "have", "has", "had", "do", "did", "can", "could", "will",
    "would", "should", "as", "by", "from", "into", "about", "where", "when",
    "while", "which", "who", "what", "how", "because", "if", "then", "also",
    "there", "here", "after", "before", "during", "through", "over", "under",
}

ACTION_AND_CONCRETE_TERMS = {
    "built", "designed", "implemented", "developed", "architected", "led", "managed",
    "mentored", "created", "launched", "deployed", "automated", "optimized", "reduced",
    "increased", "improved", "migrated", "refactored", "tested", "scaled", "analyzed",
    "resolved", "debugged", "delivered", "integrated", "collaborated", "owned", "cut",
    "python", "java", "javascript", "typescript", "react", "sql", "postgresql",
    "mysql", "redis", "kafka", "docker", "kubernetes", "aws", "gcp", "azure",
    "linux", "api", "apis", "rest", "graphql", "microservice", "microservices",
    "pipeline", "database", "frontend", "backend", "cloud", "ml", "ai", "ci", "cd",
    "fastapi", "django", "flask", "terraform", "pytorch", "latency", "checkout",
    "billing", "orders", "throughput", "uptime", "errors", "deployments", "transactions",
}

NON_ENTITY_STARTERS = {
    "Hey", "Hi", "Hello", "So", "Well", "Okay", "Right", "Actually", "Basically",
    "Yesterday", "Earlier", "During", "After", "Before", "Currently", "Previously",
    "Overall", "Specifically", "Next", "First", "Second", "In", "At", "On", "My",
    "When", "While", "What", "Who", "Where", "Why", "How", "The", "A", "An", "I",
    "You", "We", "They", "He", "She", "It", "There", "Here", "This", "That",
    "Using", "Having", "Being",
}

QUESTIONS = [
    "Tell me about yourself",
    "What are your strengths?",
    "Why should we hire you?",
    "Describe a challenging project you worked on.",
    "Where do you see yourself in 5 years?",
    "Tell me about a time you showed leadership.",
]

QUESTION_RUBRICS: dict[str, dict[str, Any]] = {
    "Tell me about yourself": {
        "type": "introduction",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Introduce your background, education or role, core technical or domain skills, concrete projects with results, and career goals.",
        "points": [
            {
                "name": "background",
                "desc": "Current or past role, years of experience, city, university, or degree background.",
                "keywords": ["experience", "years", "role", "engineer", "developer", "worked", "background", "degree", "study", "studied", "university", "course", "currently", "career", "company"],
            },
            {
                "name": "skills",
                "desc": "Core technical skills, tools, frameworks, or domain expertise.",
                "keywords": ["python", "software", "backend", "frontend", "distributed", "cloud", "aws", "sql", "skills", "stack", "systems", "architecture", "apis", "data", "programming", "infrastructure"],
            },
            {
                "name": "projects",
                "desc": "Specific projects built, shipped, or improved with measurable impact.",
                "keywords": ["built", "designed", "project", "pipeline", "service", "services", "product", "reduced", "increased", "improved", "launched", "latency", "transactions", "mentoring"],
            },
            {
                "name": "goals",
                "desc": "Future career goals, next step, or why this opportunity excites you.",
                "keywords": ["goal", "goals", "next", "excited", "looking", "join", "grow", "scale", "contribute", "team", "opportunity", "interested"],
            },
        ],
    },
    "What are your strengths?": {
        "type": "motivation",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Name key strengths backed by a concrete example, measurable outcome, and fit for the role.",
        "points": [
            {
                "name": "core strength",
                "desc": "Clearly named key strength or capability.",
                "keywords": ["strength", "strengths", "excel", "strong", "ability", "skilled", "problem", "communication", "ownership", "debugging", "design"],
            },
            {
                "name": "example",
                "desc": "Real project or situation demonstrating that strength in practice.",
                "keywords": ["example", "instance", "project", "worked", "when", "built", "helped", "led", "resolved", "situation"],
            },
            {
                "name": "impact",
                "desc": "Positive result or improvement achieved using the strength.",
                "keywords": ["result", "impact", "reduced", "improved", "faster", "saved", "delivered", "percent", "team"],
            },
            {
                "name": "role fit",
                "desc": "How that strength helps the target role or team.",
                "keywords": ["role", "team", "company", "contribute", "apply", "bring", "value"],
            },
        ],
    },
    "Why should we hire you?": {
        "type": "motivation",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Explain your relevant skills, projects or experience, measurable results, role and company fit, and what sets you apart.",
        "points": [
            {
                "name": "skills",
                "desc": "Relevant technical or domain skills matching the job requirements.",
                "keywords": ["python", "skills", "backend", "frontend", "cloud", "aws", "sql", "apis", "distributed", "engineering", "technical", "stack", "data", "architecture"],
            },
            {
                "name": "experience",
                "desc": "Relevant past experience, years in the role, or concrete projects shipped.",
                "keywords": ["experience", "years", "built", "designed", "project", "pipeline", "service", "system", "led", "developed", "worked", "company", "migrated"],
            },
            {
                "name": "results",
                "desc": "Measurable impact such as reduced latency, higher uptime, or revenue growth.",
                "keywords": ["reduced", "cut", "increased", "improved", "saved", "delivered", "shipped", "percent", "latency", "uptime", "revenue", "impact", "result", "faster"],
            },
            {
                "name": "fit",
                "desc": "Alignment with the team, company product, or how you will contribute immediately.",
                "keywords": ["fit", "role", "company", "team", "product", "contribute", "help", "immediately", "scale", "align", "mission", "join"],
            },
            {
                "name": "differentiator",
                "desc": "What sets you apart from other candidates, such as cross-stack ownership or mentoring.",
                "keywords": ["unique", "apart", "ownership", "mentor", "mentored", "bridge", "reliable", "fast", "learn", "end-to-end", "combine", "stand"],
            },
        ],
    },
    "Describe a challenging project you worked on.": {
        "type": "behavioral",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Describe a difficult project, bottleneck, or technical outage using Situation, Task, Action, and measurable Result.",
        "points": [
            {
                "name": "situation",
                "desc": "Context of a difficult project, production latency bottleneck, outage, or tight deadline.",
                "keywords": ["challenge", "challenging", "problem", "bottleneck", "failing", "outage", "deadline", "situation", "legacy", "context", "issue", "latency", "timeouts"],
            },
            {
                "name": "task",
                "desc": "Your specific responsibility, goal, SLA target, or engineering constraint.",
                "keywords": ["task", "goal", "responsible", "needed", "assigned", "objective", "target", "constraint", "stabilize", "milliseconds"],
            },
            {
                "name": "action",
                "desc": "Concrete steps taken: profiling queries, adding caching or async workers, refactoring, load testing.",
                "keywords": ["action", "built", "redesigned", "profiled", "migrated", "implemented", "caching", "redis", "kafka", "worker", "tests", "refactored"],
            },
            {
                "name": "result",
                "desc": "Measurable outcome such as reduced latency, fewer errors, higher reliability, and lessons learned.",
                "keywords": ["result", "outcome", "reduced", "dropped", "improved", "percent", "zero", "learned", "successfully", "faster", "saved", "orders"],
            },
        ],
    },
    "Where do you see yourself in 5 years?": {
        "type": "motivation",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Outline 5-year career direction, skill mastery, leadership impact, and alignment with the company.",
        "points": [
            {
                "name": "direction",
                "desc": "Clear career trajectory or role level over the next five years.",
                "keywords": ["years", "senior", "staff", "lead", "architect", "principal", "manager", "grow", "direction", "goal"],
            },
            {
                "name": "skill mastery",
                "desc": "Technical or domain areas you want to deepen.",
                "keywords": ["deepen", "master", "learn", "architecture", "scale", "systems", "expertise", "skills"],
            },
            {
                "name": "impact",
                "desc": "Mentoring others and owning broader product or system impact.",
                "keywords": ["mentor", "mentoring", "team", "impact", "ownership", "guide", "leadership", "org"],
            },
            {
                "name": "alignment",
                "desc": "Connection between your growth and the company mission.",
                "keywords": ["company", "team", "here", "contribute", "long", "mission", "align"],
            },
        ],
    },
    "Tell me about a time you showed leadership.": {
        "type": "behavioral",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": "Share a leadership example covering situation, ownership taken, team collaboration, and measurable result.",
        "points": [
            {
                "name": "situation",
                "desc": "Team context, conflict, or gap requiring leadership.",
                "keywords": ["team", "situation", "project", "deadline", "blocked", "conflict", "crisis", "misaligned", "behind"],
            },
            {
                "name": "ownership",
                "desc": "Stepping up to organize, decide, or set direction.",
                "keywords": ["stepped", "led", "ownership", "organized", "proposed", "coordinated", "task", "decision", "plan"],
            },
            {
                "name": "collaboration",
                "desc": "How you aligned, supported, or mentored teammates.",
                "keywords": ["paired", "mentored", "aligned", "stakeholders", "listened", "delegated", "unblocked", "supported", "meeting"],
            },
            {
                "name": "result",
                "desc": "Outcome for the team or project and leadership takeaway.",
                "keywords": ["delivered", "shipped", "result", "outcome", "succeeded", "learned", "percent", "time", "improved"],
            },
        ],
    },
}


# ===========================================================================
# Consistent Formatting Helpers (Rounding Consistency 2.7)
# ===========================================================================
def fmt_pct(value: float) -> str:
    """Format a percentage with 1 decimal; never emit 100.0% unless exact 100.0."""
    v = max(0.0, min(100.0, float(value)))
    if v < 100.0 and round(v, 1) >= 100.0:
        return "99.9%"
    return f"{v:.1f}%"


def fmt_score(value: float) -> str:
    """Format a 0..100 score consistently with 1 decimal."""
    return f"{float(value):.1f}"


# ===========================================================================
# Single Normalization Pipeline (2.1)
# ===========================================================================
_DEGREE_ABBREV_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z])\.(Tech|Sc|Com|Ed|Des|Eng|Arch|Pharm|Phil)\b(\.?)",
    re.IGNORECASE,
)
_DOTTED_INITIALS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z]\s*\.\s*){1,}[A-Za-z](?:\s*\.)?(?![A-Za-z0-9])"
)
_SPACED_CAPS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]\s+){1,}[A-Z](?![A-Za-z0-9])"
)
_ABBREV_DOT_RE = re.compile(
    r"\b(" + "|".join(ABBREVIATIONS) + r")\.(?=\s+[A-Za-z0-9])",
    re.IGNORECASE,
)


def normalize_for_metrics(text: str) -> str:
    """
    Normalize text once for counting, sentence splitting, fillers, depth, clarity, and WPM:
    - Collapse dotted initials ('B .T .X .C .S .A .I.', 'C.S.E', 'A.I.', 'U.S.A.') -> 'BTXCSAI', 'CSE', 'AI', 'USA'
    - Collapse dotted degree compounds ('B.Tech', 'M.Sc') -> 'BTech', 'MSc'
    - Collapse spaced uppercase initials ('A I', 'C S E') -> 'AI', 'CSE'
    - Preserve trailing sentence boundary '.' only when followed by whitespace + Capital letter
    """
    if not text:
        return ""

    s = re.sub(r"\s+", " ", text).strip()

    def _collapse_dotted(match: re.Match) -> str:
        raw = match.group(0)
        end_pos = match.end()
        after = s[end_pos:]
        letters = re.sub(r"[^A-Za-z]", "", raw)
        had_trailing_dot = raw.rstrip().endswith(".")
        # Keep sentence-ending period only when followed by whitespace + capitalized word
        if had_trailing_dot and re.match(r"^\s+[A-Z]", after):
            return f"{letters}."
        return letters

    def _collapse_degree(match: re.Match) -> str:
        letter, suffix, trailing_dot = match.group(1), match.group(2), match.group(3)
        after = s[match.end():]
        combined = f"{letter}{suffix}"
        if trailing_dot and re.match(r"^\s+[A-Z]", after):
            return f"{combined}."
        return combined

    s = _DEGREE_ABBREV_RE.sub(_collapse_degree, s)
    s = _DOTTED_INITIALS_RE.sub(_collapse_dotted, s)
    s = _SPACED_CAPS_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), s)
    return re.sub(r"\s{2,}", " ", s).strip()


def split_sentences(text: str, already_normalized: bool = False) -> list[str]:
    """Split normalized text into sentences without breaking on abbreviations (Dr., e.g., B.Tech, acronyms)."""
    norm = text if already_normalized else normalize_for_metrics(text)
    if not norm:
        return []

    sentinel = "<DOT>"
    # Protect lowercase dotted abbreviations like e.g. / i.e. and title abbreviations like Dr. Rao
    protected = re.sub(r"\b([a-z])\.([a-z])\.", rf"\1{sentinel}\2{sentinel}", norm)
    protected = _ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}{sentinel}", protected)

    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    sentences = []
    for part in raw_parts:
        restored = part.replace(sentinel, ".").strip()
        # Strip trailing single stray period for clean display unless question/exclamation mark
        restored_clean = restored.strip()
        if restored_clean and extract_normalized_tokens(restored_clean, already_normalized=True):
            sentences.append(restored_clean)
    return sentences if sentences else ([norm] if extract_normalized_tokens(norm, already_normalized=True) else [])


def extract_normalized_tokens(text: str, already_normalized: bool = False, lowercase: bool = True) -> list[str]:
    """Return normalized word tokens excluding punctuation-only tokens and stray leading/trailing dots."""
    norm = text if already_normalized else normalize_for_metrics(text)
    raw_toks = re.findall(r"[A-Za-z0-9'.]+", norm)
    out: list[str] = []
    for tok in raw_toks:
        cleaned = tok.strip(".")
        if not cleaned or not re.search(r"[A-Za-z0-9]", cleaned):
            continue
        out.append(cleaned.lower() if lowercase else cleaned)
    return out


def analyze_text_stats(text: str) -> dict[str, Any]:
    """Single source of truth for normalized text statistics."""
    norm_text = normalize_for_metrics(text)
    tokens = extract_normalized_tokens(norm_text, already_normalized=True, lowercase=True)
    sentences = split_sentences(norm_text, already_normalized=True)
    word_count = len(tokens)
    unique_count = len(set(tokens))
    sent_count = len(sentences)
    avg_sentence_len = round(word_count / sent_count, 1) if sent_count > 0 else 0.0
    return {
        "normalized_text": norm_text,
        "tokens": tokens,
        "sentences": sentences,
        "word_count": word_count,
        "unique_words": unique_count,
        "sentence_count": sent_count,
        "avg_sentence_len": avg_sentence_len,
    }


def _tokenize(text: str) -> list[str]:
    return extract_normalized_tokens(text, already_normalized=False, lowercase=True)


# ===========================================================================
# Fillers (2.2: Hesitation fillers always count; contextual discourse markers)
# ===========================================================================
def _find_pause_preceded_marker_indices(word_items: list[dict] | None) -> set[tuple[str, int]]:
    """
    Identify word indices in word_items preceded by pause > DISCOURSE_PAUSE_THRESHOLD_S.
    Returns set of (lowercased_token, word_index_in_stream) where pause > 0.7s preceded it.
    """
    if not word_items or len(word_items) < 2:
        return set()
    flagged: set[tuple[str, int]] = set()
    for i in range(1, len(word_items)):
        gap = max(0.0, float(word_items[i].get("start", 0.0)) - float(word_items[i - 1].get("end", 0.0)))
        if gap > DISCOURSE_PAUSE_THRESHOLD_S:
            tok = re.sub(r"[^a-zA-Z0-9']", "", str(word_items[i].get("word", "")).strip()).lower()
            if tok:
                flagged.add((tok, i))
    return flagged


def count_fillers(text: str, word_items: list[dict] | None = None) -> dict[str, int]:
    """
    Count fillers:
    - Hesitation fillers (um, uh, er, ah, hmm) always count.
    - Discourse markers (so, well, okay, right, actually, basically, like, you know)
      do NOT count when opening a sentence (even right after a hesitation filler like "Um, so...")
      or following a pause > 0.7 s, UNLESS the same marker occurs >= 3 times total.
    """
    norm_text = normalize_for_metrics(text)
    sentences = split_sentences(norm_text, already_normalized=True)
    if not sentences:
        return {}

    hes_set = set(HESITATION_FILLERS)
    pause_flagged = _find_pause_preceded_marker_indices(word_items)

    # First pass: count raw occurrences of every candidate across whole normalized text
    raw_totals: dict[str, int] = {}
    lower_full = norm_text.lower()
    for fw in FILLER_WORDS:
        matches = re.findall(r"\b" + re.escape(fw) + r"\b", lower_full)
        if matches:
            raw_totals[fw] = len(matches)

    counts: dict[str, int] = {}
    for fw in HESITATION_FILLERS:
        if raw_totals.get(fw, 0) > 0:
            counts[fw] = raw_totals[fw]

    # Build sentence-by-sentence token streams to detect sentence-opening discourse markers
    global_word_idx = 0
    for marker in DISCOURSE_MARKERS:
        total_m = raw_totals.get(marker, 0)
        if total_m == 0:
            continue
        if total_m >= DISCOURSE_OVERUSE_MIN_COUNT:
            counts[marker] = total_m
            continue

        # Multi-word vs single-word check per sentence
        valid_hits = 0
        if " " in marker:
            for sent in sentences:
                s_toks = extract_normalized_tokens(sent, already_normalized=True, lowercase=True)
                idx = 0
                while idx < len(s_toks) and s_toks[idx] in hes_set:
                    idx += 1
                s_low = sent.lower()
                for m in re.finditer(r"\b" + re.escape(marker) + r"\b", s_low):
                    prefix_toks = extract_normalized_tokens(s_low[: m.start()], already_normalized=True, lowercase=True)
                    is_opening = all(pt in hes_set for pt in prefix_toks)
                    if not is_opening:
                        valid_hits += 1
        else:
            stream_idx = 0
            for sent in sentences:
                s_toks = extract_normalized_tokens(sent, already_normalized=True, lowercase=True)
                s_low = sent.lower()
                # Leading index after any leading hesitation words
                open_end = 0
                while open_end < len(s_toks) and s_toks[open_end] in hes_set:
                    open_end += 1
                conj_so = (
                    marker == "so"
                    and bool(re.search(r",\s+so(?!\s*[,.?!])\s+[a-z]", s_low))
                    and s_toks.count("so") == 1
                )
                for i, tok in enumerate(s_toks):
                    if tok == marker:
                        is_opening = (i <= open_end)
                        after_pause = (marker, stream_idx) in pause_flagged
                        if not is_opening and not after_pause and not conj_so:
                            valid_hits += 1
                    stream_idx += 1

        if valid_hits > 0:
            counts[marker] = valid_hits

    return counts


def _strip_all_fillers_for_content(text: str) -> str:
    """Strip fillers for content scoring cleanly while keeping sentence punctuation intact."""
    cleaned = text
    for fw in sorted(FILLER_WORDS, key=len, reverse=True):
        cleaned = re.sub(r"\b" + re.escape(fw) + r"\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    cleaned = re.sub(r"^[,;\s]+", "", cleaned)
    cleaned = re.sub(r"([.!?]\s*)[,;\s]+", r"\1", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


# ===========================================================================
# Embedding Loader (cached once; TF-IDF fallback if unavailable)
# ===========================================================================
@lru_cache(maxsize=1)
def _load_embedder():
    try:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as exc:
        logger.warning("SentenceTransformer unavailable, using TF-IDF fallback: %s", exc)
        return None


def _semantic_similarity_matrix(queries: list[str], candidates: list[str]) -> np.ndarray:
    if not queries or not candidates:
        return np.zeros((len(queries), len(candidates)), dtype=float)

    model = _load_embedder()
    if model is not None:
        q_emb = model.encode(queries, normalize_embeddings=True)
        c_emb = model.encode(candidates, normalize_embeddings=True)
        return np.matmul(q_emb, c_emb.T)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(queries + candidates)
    return cosine_similarity(mat[: len(queries)], mat[len(queries) :])


def _deduplicate_sentences(sentences: list[str]) -> tuple[list[str], float]:
    if not sentences:
        return [], 0.0
    seen: set[str] = set()
    unique: list[str] = []
    for s in sentences:
        norm = " ".join(extract_normalized_tokens(s, already_normalized=True, lowercase=True))
        if not norm:
            continue
        if norm not in seen:
            seen.add(norm)
            unique.append(s)
    rep_ratio = 1.0 - (len(unique) / max(len(sentences), 1))
    return unique, max(0.0, min(1.0, rep_ratio))


def _prose_coherence_score(tokens: list[str], sentences: list[str]) -> tuple[float, bool]:
    if len(tokens) < 8:
        return 1.0, False
    fn_hits = sum(1 for t in tokens if t in FUNCTION_WORDS)
    fn_ratio = fn_hits / len(tokens)
    unique_ratio = len(set(tokens)) / len(tokens)

    if fn_ratio < 0.14:
        return 0.25, True
    if fn_ratio < 0.22 and len(sentences) <= 1 and len(tokens) >= 18:
        return 0.45, True
    if unique_ratio < 0.22 and len(tokens) >= 25:
        return 0.45, True
    return 1.0, False


# ===========================================================================
# Named Specifics Extraction (2.5: Name, city, university, course, tools)
# ===========================================================================
def extract_named_specifics(sentences: list[str]) -> list[str]:
    """
    Capitalized-phrase / proper-entity heuristic when spaCy is not installed.
    Finds multi-word proper names ('Churchill Jain', 'Kota Rajasthan', 'Bennett University'),
    collapsed acronyms ('BTXCSAI', 'AWS'), and mid-sentence proper tokens.
    """
    entities: list[str] = []
    seen: set[str] = set()

    for sent in sentences:
        # Remove punctuation other than internal periods/hyphens for cleaner phrase extraction
        raw_words = re.findall(r"[A-Za-z0-9.+_-]+", sent)
        i = 0
        while i < len(raw_words):
            w = raw_words[i].strip(".,!?;:")
            if not w:
                i += 1
                continue
            # All-caps acronym >= 2 chars (excluding "I", "A")
            if len(w) >= 2 and w.isupper() and w.isalpha():
                key = w.lower()
                if key not in seen:
                    seen.add(key)
                    entities.append(w)
                i += 1
                continue
            # Capitalized phrase run
            if w[0].isupper() and any(c.islower() for c in w[1:]) and (i > 0 or w not in NON_ENTITY_STARTERS):
                if i == 0 and w in NON_ENTITY_STARTERS:
                    i += 1
                    continue
                phrase = [w]
                j = i + 1
                while j < len(raw_words):
                    nw = raw_words[j].strip(".,!?;:")
                    if nw and nw[0].isupper() and (any(c.islower() for c in nw[1:]) or (len(nw) >= 2 and nw.isupper())):
                        phrase.append(nw)
                        j += 1
                    else:
                        break
                full_p = " ".join(phrase)
                key = full_p.lower()
                if key not in seen and full_p not in NON_ENTITY_STARTERS:
                    seen.add(key)
                    entities.append(full_p)
                i = j
                continue
            i += 1
    return entities


def _is_interviewer_question_sentence(sent: str) -> bool:
    """Detect sentences where the candidate asks the interviewer questions instead of answering."""
    s_low = sent.strip().lower()
    if s_low.endswith("?"):
        return True
    return bool(
        re.match(
            r"^(so\s+)?(what are your|what do you|do you have|can you tell me|how many|are there any|will i)\b",
            s_low,
        )
    )


# Patterns for meta-talk: candidate addresses the app, the interviewer, or the recording
# instead of answering. Each pattern is applied to the lower-cased, stripped sentence.
_META_TALK_RES = [re.compile(p) for p in [
    r"\banalyze\s+me\b",
    r"\btell\s+me\s+(what\s+i\s+(said|have\s+said)|about\s+my)\b",
    r"\bhow\s+is\s+my\s+(report|score|interview|answer|performance)\b",
    r"\bcan\s+you\s+hear\s+me\b",
    r"\bare\s+you\s+recording\b",
    r"\bwhat\s+(do\s+you\s+think|are\s+your\s+(thoughts|requirements|expectations?))\b",
    r"\bwhat\s+do\s+you\s+expect\b",
    r"\bwhat\s+are\s+your\s+requirements\b",
    r"\bif\s+i\s+join\b",
    r"\bcan\s+you\s+(see|listen|watch)\s+me\b",
    r"\bis\s+(this|the\s+mic|the\s+camera)\s+(working|on|recording)\b",
]]


def _is_meta_talk(sent: str) -> bool:
    """Return True if sentence is directed at the app/interviewer instead of answering."""
    s_low = sent.strip().lower()
    for pattern in _META_TALK_RES:
        if pattern.search(s_low):
            return True
    return False


# Canonical greeting-only phrases (after lowercasing and stripping punctuation/whitespace)
_GREETING_ONLY_PHRASES = frozenset({
    "hello", "hi", "hey", "thanks", "thank you",
    "good morning", "good afternoon", "good evening",
    "hi there", "hey there", "hello there",
})


def _is_greeting_only(sent: str) -> bool:
    """Return True if the sentence consists solely of a greeting with no other content."""
    # Strip punctuation and whitespace, lowercase
    stripped = re.sub(r"[^\w\s]", "", sent.strip().lower()).strip()
    return stripped in _GREETING_ONLY_PHRASES


def _format_answer_gate_reason(word_count: int, speech_duration_s: float | None) -> str:
    parts = []
    if word_count < MIN_ANSWER_WORDS:
        parts.append(f"{word_count} words, {MIN_ANSWER_WORDS} needed")
    if speech_duration_s is not None and speech_duration_s < MIN_ANSWER_SPEECH_SECONDS:
        parts.append(f"{speech_duration_s:.1f} s speech, {MIN_ANSWER_SPEECH_SECONDS:.0f} s needed")
    detail = "; ".join(parts) if parts else f"{word_count} words"
    return f"Answer too short to score ({detail})"


def _format_voice_gate_reason(word_count: int | None, speech_duration_s: float | None) -> str:
    wc = word_count or 0
    parts = []
    if wc < MIN_VOICE_WORDS:
        parts.append(f"{wc} words, {MIN_VOICE_WORDS} needed")
    if speech_duration_s is not None and speech_duration_s < MIN_VOICE_SPEECH_SECONDS:
        parts.append(f"{speech_duration_s:.1f} s speech, {MIN_VOICE_SPEECH_SECONDS:.0f} s needed")
    elif speech_duration_s is None or speech_duration_s <= 0:
        parts.append(f"0.0 s speech, {MIN_VOICE_SPEECH_SECONDS:.0f} s needed")
    detail = "; ".join(parts) if parts else f"{wc} words"
    return f"Not enough speech to score ({detail})"


# ===========================================================================
# Answer Rubric Scoring (0..100, neutral across 30..150 word window)
# ===========================================================================
def score_answer(
    transcript: str,
    question: str,
    speech_duration_s: float | None = None,
    word_items: list[dict] | None = None,
) -> tuple[float | None, dict]:
    """
    Score answer content using per-question rubric:
      Relevance (35) + Depth (25) + Structure (20) + Clarity (20).
    Uses normalized counts consistently across every metric and gate.
    """
    stats = analyze_text_stats(transcript)
    raw_word_count = stats["word_count"]
    unique_word_count = stats["unique_words"]
    sentences = stats["sentences"]
    tokens = stats["tokens"]

    is_gated = (raw_word_count < MIN_ANSWER_WORDS) or (
        speech_duration_s is not None and speech_duration_s < MIN_ANSWER_SPEECH_SECONDS
    )

    if is_gated:
        gate_reason = _format_answer_gate_reason(raw_word_count, speech_duration_s)
        wpm_val = (raw_word_count / speech_duration_s * 60.0) if (speech_duration_s and speech_duration_s > 0) else 0.0
        return None, {
            "word_count": raw_word_count,
            "unique_words": unique_word_count,
            "sentence_count": stats["sentence_count"],
            "avg_sentence_len": stats["avg_sentence_len"],
            "speech_duration_s": round(speech_duration_s, 2) if speech_duration_s is not None else None,
            "wpm": round(wpm_val, 1),
            "gated": True,
            "gate_reason": gate_reason,
            "relevance": None,
            "depth": None,
            "structure": None,
            "clarity": None,
            "off_topic_sentences": [],
            "evidence": {},
        }

    wpm = (raw_word_count / speech_duration_s * 60.0) if (speech_duration_s and speech_duration_s > 0) else 0.0

    rubric = QUESTION_RUBRICS.get(question) or {
        "type": "introduction",
        "target_window": (TARGET_WORDS_MIN, TARGET_WORDS_MAX),
        "summary": question,
        "points": [{"name": "topic", "desc": question, "keywords": _tokenize(question)}],
    }

    filler_counts = count_fillers(transcript, word_items=word_items)
    total_fillers = sum(filler_counts.values())
    filler_ratio = total_fillers / max(raw_word_count, 1)

    # Normalized sentences (preserving structure & punctuation; do NOT break on acronyms)
    unique_sentences_all, sent_rep_ratio = _deduplicate_sentences(sentences)

    # Greeting-only sentences (e.g. "Hello.", "Hi.") are excluded from structure/relevance
    # but their words still count toward WPM and word_count (already counted in raw_word_count).
    greeting_only_indices: set[int] = set()
    for _gi, _gs in enumerate(unique_sentences_all):
        if _is_greeting_only(_gs):
            greeting_only_indices.add(_gi)

    unique_sentences = [s for i, s in enumerate(unique_sentences_all) if i not in greeting_only_indices]

    dedup_tokens = extract_normalized_tokens(" ".join(unique_sentences), already_normalized=True, lowercase=True)
    dedup_text = " ".join(unique_sentences)
    dedup_word_count = len(dedup_tokens)

    ngram_rep_ratio = 0.0
    if len(tokens) >= 9:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        ngram_rep_ratio = 1.0 - (len(set(trigrams)) / max(len(trigrams), 1))
    repetition_ratio = max(sent_rep_ratio, ngram_rep_ratio)

    coherence_mult, is_gibberish = _prose_coherence_score(tokens, sentences)
    eff_words = dedup_word_count if not is_gibberish else min(dedup_word_count, 20)
    below_window_ratio = min(1.0, eff_words / TARGET_WORDS_MIN)

    # -----------------------------------------------------------------------
    # 1. RELEVANCE (0..35): per-sentence semantic check + off-topic flagging + rubric coverage
    # -----------------------------------------------------------------------
    points = rubric["points"]
    sent_candidates = unique_sentences if unique_sentences else [stats["normalized_text"]]
    query_texts = [f"{question}. {rubric['summary']}"] + [f"{p['name']}: {p['desc']}" for p in points]
    sim_mat = _semantic_similarity_matrix(query_texts, sent_candidates + [dedup_text])

    on_topic_sentences: list[str] = []
    on_topic_indices: list[int] = []
    off_topic_notes: list[str] = []
    per_sent_max_sims: list[float] = []

    all_rubric_kws = {kw for p in points for kw in p["keywords"]}
    for s_idx, sent in enumerate(sent_candidates):
        s_col = sim_mat[:, s_idx] if sim_mat.shape[1] > s_idx else np.array([0.0])
        max_s_sim = float(np.max(s_col))
        s_toks = set(extract_normalized_tokens(sent, already_normalized=True, lowercase=True))
        kw_overlap = sum(1 for kw in all_rubric_kws if kw in s_toks)

        if _is_meta_talk(sent):
            off_topic_notes.append(
                f"Sentence {s_idx + 1} is off-topic: talks to the app instead of answering."
            )
            per_sent_max_sims.append(0.0)
        elif _is_interviewer_question_sentence(sent):
            off_topic_notes.append(
                f"Sentence {s_idx + 1} is off-topic: asks the interviewer questions instead of answering."
            )
            per_sent_max_sims.append(0.0)
        elif max_s_sim < 0.22 and kw_overlap == 0:
            off_topic_notes.append(f"Sentence {s_idx + 1} is off-topic (low alignment {max_s_sim:.2f}).")
            per_sent_max_sims.append(max_s_sim * 0.5)
        else:
            on_topic_sentences.append(sent)
            on_topic_indices.append(s_idx)
            per_sent_max_sims.append(max_s_sim)

    on_topic_ratio = len(on_topic_sentences) / max(len(sent_candidates), 1)
    on_topic_text = " ".join(on_topic_sentences)
    on_topic_tokens = extract_normalized_tokens(on_topic_text, already_normalized=True, lowercase=True)
    on_topic_token_set = set(on_topic_tokens)

    # Sustained semantic similarity across on-topic sentences
    if on_topic_indices:
        on_sims = [float(np.max(sim_mat[:, i])) for i in on_topic_indices]
        sustained_cos = float(np.mean(on_sims))
    else:
        sustained_cos = float(np.mean(per_sent_max_sims)) if per_sent_max_sims else 0.0

    sem_norm = max(0.0, min(1.0, (sustained_cos - 0.16) / (0.50 - 0.16)))
    sem_factor = (0.55 + 0.45 * below_window_ratio) * (0.35 + 0.65 * on_topic_ratio)
    sem_pts = 15.0 * sem_norm * sem_factor

    covered_points: list[str] = []
    missing_points: list[str] = []
    point_scores: list[float] = []

    for idx, pt in enumerate(points):
        kw_hits = sum(1 for kw in pt["keywords"] if kw in on_topic_token_set or (len(kw) > 4 and kw in on_topic_text.lower()))
        kw_score = min(1.0, kw_hits / 2.0)
        if on_topic_indices and sim_mat.shape[0] > idx + 1:
            pt_cos = float(max(sim_mat[idx + 1, i] for i in on_topic_indices))
        else:
            pt_cos = 0.0
        pt_sem = max(0.0, min(1.0, (pt_cos - 0.20) / (0.50 - 0.20)))

        if is_gibberish:
            combined = pt_sem * 0.25
        elif not on_topic_indices:
            combined = 0.0
        elif kw_hits == 0:
            combined = pt_sem * 0.72
        else:
            combined = 0.60 * pt_sem + 0.40 * kw_score

        if sustained_cos < 0.16 and kw_hits < 2:
            combined = 0.0
        if combined >= 0.46:
            covered_points.append(pt["name"])
        else:
            missing_points.append(pt["name"])
        point_scores.append(combined)

    cov_pts = 20.0 * (sum(point_scores) / max(len(points), 1)) * (0.60 + 0.40 * below_window_ratio)
    raw_relevance = (sem_pts + cov_pts) * (0.35 if is_gibberish else 1.0)
    if sustained_cos < 0.16 and len(covered_points) == 0:
        raw_relevance = min(raw_relevance, 8.0)
    relevance_score = round(max(0.0, min(35.0, raw_relevance)), 1)

    cov_str = ", ".join(covered_points) if covered_points else "none"
    miss_str = ", ".join(missing_points) if missing_points else "none"
    off_note_str = f" {' '.join(off_topic_notes)}" if off_topic_notes else ""
    rel_evidence = f"covered: {cov_str}; missing: {miss_str} (semantic sim {sustained_cos:.2f}).{off_note_str}"

    topic_gate = max(0.15, min(1.0, relevance_score / 11.0))

    # -----------------------------------------------------------------------
    # 2. DEPTH (0..25): named specifics + metrics + tools/actions + outcomes
    #    Inspects on-topic content (or full content if none) so off-topic questions don't inflate Depth.
    # -----------------------------------------------------------------------
    depth_sentences = on_topic_sentences if on_topic_sentences else unique_sentences
    depth_text = " ".join(depth_sentences)
    depth_toks = extract_normalized_tokens(depth_text, already_normalized=True, lowercase=True)
    depth_tok_set = set(depth_toks)

    num_hits = len(re.findall(r"\b\d+(?:\.\d+)?%?\b", depth_text))
    action_hits = sum(1 for t in depth_tok_set if t in ACTION_AND_CONCRETE_TERMS)
    outcome_hits = sum(
        1 for w in ("reduced", "cut", "increased", "improved", "saved", "delivered", "shipped", "achieved", "result", "impact", "percent", "zero")
        if w in depth_tok_set
    )
    example_cues = len(re.findall(r"\b(for example|for instance|specifically|such as|project|at my|when i|in my last)\b", depth_text.lower()))
    named_specifics = extract_named_specifics(depth_sentences)

    metric_pts = min(7.0, num_hits * 3.5)
    tool_action_pts = min(10.0, action_hits * 1.4)
    # Named specifics (name, city, university, course, company) earn modest credit (up to 6.0)
    named_pts = min(6.0, len(named_specifics) * 1.5)
    outcome_pts = min(5.0, outcome_hits * 2.5)
    example_pts = min(3.0, example_cues * 1.5)

    spec_total = num_hits + action_hits + outcome_hits
    raw_depth = metric_pts + tool_action_pts + named_pts + outcome_pts + example_pts
    # Without concrete projects/tools/metrics/outcomes, cap pure biographical named entities at 10.0
    if num_hits == 0 and action_hits == 0 and outcome_hits == 0:
        raw_depth = min(raw_depth, 9.0)
    if eff_words < TARGET_WORDS_MIN:
        raw_depth = min(raw_depth, 10.0 * below_window_ratio + 2.0)

    raw_depth *= topic_gate * coherence_mult
    depth_score = round(max(0.0, min(25.0, raw_depth)), 1)

    # Detect project mention without details (no metrics, no outcomes, no action terms)
    _project_mentioned = bool(re.search(r"\bproject\b", depth_text.lower()))
    _project_no_detail = _project_mentioned and num_hits == 0 and outcome_hits == 0 and action_hits == 0

    depth_evidence = (
        f"{unique_word_count} unique words; {len(named_specifics)} named specifics, "
        f"{num_hits} metrics, {action_hits} tools/actions, {outcome_hits} outcomes"
    )

    # -----------------------------------------------------------------------
    # 3. STRUCTURE (0..20): STAR for behavioral; opening/body/closing otherwise
    # -----------------------------------------------------------------------
    q_type = rubric["type"]
    lower_on_topic = on_topic_text.lower()
    if q_type == "behavioral":
        s_hit = any(w in on_topic_token_set for w in ("situation", "challenge", "challenging", "problem", "context", "team", "outage", "deadline", "project"))
        t_hit = any(w in lower_on_topic for w in ("task", "goal", "needed to", "responsible", "assigned", "had to", "objective"))
        a_hit = any(w in on_topic_token_set for w in ("action", "built", "designed", "implemented", "led", "organized", "created", "migrated", "refactored", "fixed", "worked"))
        r_hit = any(w in on_topic_token_set for w in ("result", "outcome", "reduced", "improved", "increased", "delivered", "learned", "saved", "succeeded"))
        star_found = [lbl for lbl, ok in [("situation", s_hit), ("task", t_hit), ("action", a_hit), ("result", r_hit)] if ok]
        star_missing = [lbl for lbl, ok in [("situation", s_hit), ("task", t_hit), ("action", a_hit), ("result", r_hit)] if not ok]
        raw_struct = len(star_found) * 5.0
        struct_evidence = f"STAR present: {', '.join(star_found) or 'none'}; missing: {', '.join(star_missing) or 'none'}"
    else:
        first_sent = unique_sentences[0].lower() if unique_sentences else ""
        last_sent = unique_sentences[-1].lower() if len(unique_sentences) > 1 else ""
        last_on_topic = not off_topic_notes or (
            not _is_interviewer_question_sentence(unique_sentences[-1])
            and not _is_meta_talk(unique_sentences[-1])
        )
        open_hit = any(
            k in first_sent
            for k in ("hey", "hello", "i am", "i'm", "my ", "currently", "i have", "i believe", "in five", "over the", "i worked", "you should", "i bring", "my main")
        )
        spec_substance = min(1.0, (spec_total + len(named_specifics) * 0.4) / 3.0)
        if len(on_topic_sentences) >= 3:
            body_pts = 4.0 + 5.0 * spec_substance
        elif len(on_topic_sentences) == 2:
            body_pts = 3.0 + 4.5 * spec_substance
        elif len(on_topic_sentences) == 1:
            body_pts = 2.0 + 2.0 * spec_substance
        else:
            body_pts = 0.5

        close_hit = last_on_topic and any(
            k in last_sent
            for k in ("goal", "looking", "excited", "next", "future", "role", "company", "team", "contribute", "grow", "want", "learn", "result", "help", "immediately", "fit")
        )
        raw_struct = (5.0 if open_hit else 2.0) + body_pts + (6.0 if close_hit else (2.0 if len(on_topic_sentences) >= 2 else 0.0))
        struct_evidence = (
            f"opening: {'yes' if open_hit else 'weak'}; "
            f"sentences: {stats['sentence_count']} ({len(greeting_only_indices)} greeting-only excluded, {len(on_topic_sentences)} on-topic); "
            f"closing: {'yes' if close_hit else 'weak'}"
        )

    raw_struct *= topic_gate * (0.20 if is_gibberish else 1.0)
    if len(on_topic_sentences) <= 1 and len(unique_sentences) <= 1:
        raw_struct = min(raw_struct, 7.0)
    structure_score = round(max(0.0, min(20.0, raw_struct)), 1)

    # -----------------------------------------------------------------------
    # 4. CLARITY (0..20): normalized sentence balance (5), repetition (5), specificity (6), fillers (4)
    # -----------------------------------------------------------------------
    sent_lengths = [len(extract_normalized_tokens(s, already_normalized=True, lowercase=True)) for s in sentences]
    avg_sl = float(np.mean(sent_lengths)) if sent_lengths else float(raw_word_count)
    if 8.0 <= avg_sl <= 28.0:
        sl_pts = 5.0
    elif 5.0 <= avg_sl < 8.0 or 28.0 < avg_sl <= 36.0:
        sl_pts = 3.0
    else:
        sl_pts = 1.0

    rep_pts = max(0.0, 5.0 * (1.0 - repetition_ratio * 2.2))

    vague_hits = sum(1 for t in tokens if t in VAGUE_WORDS)
    vague_ratio = vague_hits / max(len(tokens), 1)
    vague_pts = max(0.0, 6.0 * (1.0 - vague_ratio * 10.0))

    filler_pts = max(0.0, 4.0 * (1.0 - filler_ratio * 10.0))

    clarity_scale = (0.45 + 0.55 * below_window_ratio) * max(0.25, topic_gate)
    raw_clarity = (sl_pts + rep_pts + vague_pts + filler_pts) * clarity_scale
    if is_gibberish:
        raw_clarity = min(raw_clarity, 4.0)
    if repetition_ratio >= 0.65:
        raw_clarity = min(raw_clarity, 4.0)
    clarity_score = round(max(0.0, min(20.0, raw_clarity)), 1)
    clarity_evidence = (
        f"avg sentence {avg_sl:.1f}w; repetition {repetition_ratio*100:.0f}%; "
        f"vague {vague_hits}; fillers {filler_ratio*100:.1f}%"
    )

    total_score = round(max(0.0, min(100.0, relevance_score + depth_score + structure_score + clarity_score)), 1)

    return total_score, {
        "word_count": raw_word_count,
        "unique_words": unique_word_count,
        "sentence_count": stats["sentence_count"],
        "avg_sentence_len": round(avg_sl, 1),
        "speech_duration_s": round(speech_duration_s, 2) if speech_duration_s is not None else None,
        "wpm": round(wpm, 1),
        "gated": False,
        "gate_reason": None,
        "relevance": relevance_score,
        "depth": depth_score,
        "structure": structure_score,
        "clarity": clarity_score,
        "semantic_sim": round(sustained_cos, 3),
        "on_topic_sentences": len(on_topic_sentences),
        "off_topic_notes": off_topic_notes,
        "named_specifics": named_specifics,
        "repetition_ratio": round(repetition_ratio, 3),
        "filler_ratio": round(filler_ratio, 3),
        "is_gibberish": is_gibberish,
        "question_type": q_type,
        "covered_points": covered_points,
        "missing_points": missing_points,
        "greeting_sentences_excluded": len(greeting_only_indices),
        "project_no_detail": _project_no_detail,
        "evidence": {
            "relevance": rel_evidence,
            "depth": depth_evidence,
            "structure": struct_evidence,
            "clarity": clarity_evidence,
        },
    }


# ===========================================================================
# Voice Scoring (uses normalized word count over speech-only duration)
# ===========================================================================
def score_wpm_band(wpm: float) -> float:
    """Smooth piecewise-linear WPM score (0..100). Best at 125..175 WPM."""
    if wpm <= 0:
        return 0.0
    return round(float(np.interp(wpm, WPM_BAND_ANCHORS, WPM_BAND_SCORES)), 1)


def score_voice(
    word_count: int | None,
    speech_duration_s: float | None,
    filler_counts: dict | None,
    pause_ratio: float = 0.0,
) -> tuple[float | None, dict]:
    """
    Compute voice delivery score (0..100) from pace (45), filler ratio (35), and pause ratio (20).
    Returns (None, details) if below Voice gate (< 20 words OR < 6.0s speech).
    """
    wc = word_count or 0
    if wc < MIN_VOICE_WORDS or not speech_duration_s or speech_duration_s < MIN_VOICE_SPEECH_SECONDS:
        return None, {
            "gated": True,
            "gate_reason": _format_voice_gate_reason(wc, speech_duration_s),
            "wpm": None,
            "short_sample": False,
            "pace": None,
            "fillers": None,
            "pauses": None,
        }

    wpm = (wc / speech_duration_s) * 60.0
    short_sample = speech_duration_s < VOICE_SHORT_SAMPLE_SECONDS
    total_fillers = sum((filler_counts or {}).values())
    filler_ratio = total_fillers / max(wc, 1)

    pace_norm = score_wpm_band(wpm)
    pace_pts = round(0.45 * pace_norm, 1)

    filler_norm = max(0.0, min(100.0, 100.0 - filler_ratio * 750.0))
    filler_pts = round(0.35 * filler_norm, 1)

    pause_norm = max(20.0, min(100.0, 100.0 - max(0.0, pause_ratio - 0.18) * 250.0))
    pause_pts = round(0.20 * pause_norm, 1)

    total_voice = round(max(0.0, min(100.0, pace_pts + filler_pts + pause_pts)), 1)
    return total_voice, {
        "gated": False,
        "gate_reason": None,
        "wpm": round(wpm, 1),
        "short_sample": short_sample,
        "filler_count": total_fillers,
        "filler_ratio": round(filler_ratio, 3),
        "pause_ratio": round(pause_ratio, 3),
        "pace": {"value": f"{wpm:.0f} WPM", "points": pace_pts, "max": 45.0},
        "fillers": {"value": fmt_pct(filler_ratio * 100.0), "points": filler_pts, "max": 35.0},
        "pauses": {"value": fmt_pct(pause_ratio * 100.0), "points": pause_pts, "max": 20.0},
    }


# ===========================================================================
# Visual Scoring & Overall Aggregation
# ===========================================================================
def score_visual(snapshot: dict | None) -> tuple[float | None, dict | None, str | None]:
    if not snapshot:
        return None, None, "0 frames captured, 0 with a detectable face"

    total = snapshot.get("total_analyzed", 0)
    face_frames = snapshot.get("face_frames", 0)
    if face_frames < MIN_VISUAL_FACE_FRAMES:
        msg = (
            f"{total} frames captured, {face_frames} with a detectable face "
            f"({MIN_VISUAL_FACE_FRAMES} with a face needed)"
        )
        return None, None, msg

    face_pct = face_frames / max(total, 1) * 100.0
    eye_pct = snapshot.get("eye_frames", 0) / max(total, 1) * 100.0
    contact_pct = snapshot.get("eye_contact_good", 0) / max(total, 1) * 100.0
    head_pct = snapshot.get("head_centered", 0) / max(total, 1) * 100.0
    looking_down_pct = snapshot.get("looking_down_frames", 0) / max(total, 1) * 100.0
    looking_away_or_down_pct = snapshot.get("looking_away_or_down_frames", 0) / max(total, 1) * 100.0
    no_face_pct = snapshot.get("no_face_frames", 0) / max(total, 1) * 100.0
    low_light_pct = snapshot.get("low_light_frames", 0) / max(total, 1) * 100.0

    score = face_pct * 0.30 + contact_pct * 0.40 + head_pct * 0.30
    data = {
        "total_analyzed": total,
        "face_frames": face_frames,
        "face_pct": round(face_pct, 1) if (face_pct == 100.0 or round(face_pct, 1) < 100.0) else 99.9,
        "eye_pct": round(eye_pct, 1) if (eye_pct == 100.0 or round(eye_pct, 1) < 100.0) else 99.9,
        "contact_pct": round(contact_pct, 1) if (contact_pct == 100.0 or round(contact_pct, 1) < 100.0) else 99.9,
        "head_pct": round(head_pct, 1) if (head_pct == 100.0 or round(head_pct, 1) < 100.0) else 99.9,
        "looking_down_pct": round(looking_down_pct, 1),
        "looking_away_or_down_pct": round(looking_away_or_down_pct, 1),
        "no_face_pct": round(no_face_pct, 1),
        "low_light_pct": round(low_light_pct, 1),
        "face_pct_raw": face_pct,
        "eye_pct_raw": eye_pct,
        "contact_pct_raw": contact_pct,
        "head_pct_raw": head_pct,
        "looking_down_pct_raw": looking_down_pct,
        "low_light_pct_raw": low_light_pct,
        "active_detector": snapshot.get("active_detector", "Unknown"),
    }
    return round(score, 1), data, None


def compute_overall(
    visual: float | None,
    voice: float | None,
    answer: float | None,
    exclusion_reasons: dict[str, str] | None = None,
) -> tuple[float | None, list[tuple[str, float, float]], list[tuple[str, str]]]:
    reasons = exclusion_reasons or {}
    candidates = [
        ("Answer", answer, OVERALL_WEIGHTS["Answer"]),
        ("Visual", visual, OVERALL_WEIGHTS["Visual"]),
        ("Voice", voice, OVERALL_WEIGHTS["Voice"]),
    ]
    included = [(lbl, sc, w) for lbl, sc, w in candidates if sc is not None]
    excluded = [
        (lbl, reasons.get(lbl, "Insufficient data"))
        for lbl, sc, _w in candidates
        if sc is None
    ]

    if answer is None or not included:
        return None, included, excluded

    total_w = sum(w for _, _, w in included)
    overall = sum(sc * w for _, sc, w in included) / total_w
    return round(overall, 1), included, excluded


def generate_insights(
    visual_data: dict | None,
    filler_counts: dict | None,
    voice_metrics: dict | None,
    answer_metrics: dict | None,
    speech_duration_s: float | None,
) -> tuple[list[str], list[str]]:
    """
    Produce concrete strengths and improvements using consistent rounding (fmt_pct)
    and filler feedback threshold (>= 3 fillers OR >= 4% ratio).
    """
    strengths: list[str] = []
    improvements: list[str] = []

    if visual_data:
        fp = visual_data.get("face_pct_raw", visual_data.get("face_pct", 0.0))
        cp = visual_data.get("contact_pct_raw", visual_data.get("contact_pct", 0.0))
        hp = visual_data.get("head_pct_raw", visual_data.get("head_pct", 0.0))
        ld = visual_data.get("looking_down_pct_raw", visual_data.get("looking_down_pct", 0.0))
        ll = visual_data.get("low_light_pct_raw", visual_data.get("low_light_pct", 0.0))

        if fp >= 80:
            strengths.append(f"Face presence was {fmt_pct(fp)} across {visual_data.get('total_analyzed', 0)} frames.")
        else:
            improvements.append(f"Face presence was {fmt_pct(fp)}. Stay framed and check camera lighting.")

        if cp >= 60:
            strengths.append(f"Eye contact was {fmt_pct(cp)}.")
        else:
            down_note = f" You looked down in {fmt_pct(ld)} of frames." if ld >= 10.0 else ""
            improvements.append(f"Eye contact was {fmt_pct(cp)}.{down_note} Keep your gaze near the lens.")

        if hp >= 70:
            strengths.append(f"Head was centered in {fmt_pct(hp)} of frames.")
        else:
            improvements.append(f"Head was centered in {fmt_pct(hp)} of frames. Align facing the camera.")

        if ll >= 30:
            improvements.append(f"Low light or backlight affected {fmt_pct(ll)} of frames. Add front lighting.")

    if voice_metrics and not voice_metrics.get("gated"):
        wpm = voice_metrics.get("wpm")
        dur = speech_duration_s or 0.0
        if wpm is not None:
            if 125 <= wpm <= 175:
                strengths.append(f"Pace was {wpm:.0f} WPM over {dur:.1f} s of speech (target 125-175).")
            elif wpm > 175:
                improvements.append(f"Pace was {wpm:.0f} WPM over {dur:.1f} s of speech, above the 125-175 target.")
            else:
                improvements.append(f"Pace was {wpm:.0f} WPM over {dur:.1f} s of speech, below the 125-175 target.")

        total_f = voice_metrics.get("filler_count", 0)
        f_ratio = voice_metrics.get("filler_ratio", 0.0)
        # Only emit filler feedback when >= 3 fillers OR ratio >= 4%; otherwise NO filler line at all
        if (total_f >= MIN_FILLERS_FOR_FEEDBACK or f_ratio >= MIN_FILLER_RATIO_FOR_FEEDBACK) and filler_counts:
            worst = max(filler_counts, key=filler_counts.get)
            wc = answer_metrics.get("word_count", 0) if answer_metrics else 0
            improvements.append(
                f"You said '{worst}' {filler_counts[worst]} time{'s' if filler_counts[worst] > 1 else ''} "
                f"({total_f} total fillers across {wc} words, {fmt_pct(f_ratio * 100.0)})."
            )

        pr = voice_metrics.get("pause_ratio", 0.0)
        if pr > 0.25:
            improvements.append(f"Internal pauses made up {fmt_pct(pr * 100.0)} of your speaking span.")

    if answer_metrics and answer_metrics.get("gated"):
        improvements.append(answer_metrics.get("gate_reason") or "Answer too short to score.")
    elif answer_metrics and answer_metrics.get("relevance") is not None:
        rel = answer_metrics["relevance"]
        dep = answer_metrics["depth"]
        cov = answer_metrics.get("covered_points", [])
        miss = answer_metrics.get("missing_points", [])
        off_notes = answer_metrics.get("off_topic_notes", [])
        for note in off_notes:
            improvements.append(note)
        if cov and miss:
            if rel >= 22:
                strengths.append(f"Relevance was {rel:.1f}/35: covered {', '.join(cov)}.")
            improvements.append(f"Covered {', '.join(cov)} but gave no {', '.join(miss)}.")
        elif cov:
            strengths.append(f"Relevance was {rel:.1f}/35: covered all rubric points ({', '.join(cov)}).")
        else:
            improvements.append(f"Relevance was {rel:.1f}/35: missing {', '.join(miss) or 'all rubric points'}.")

        if dep >= 15:
            strengths.append(f"Depth scored {dep:.1f}/25 with concrete specifics.")
        else:
            # Distinguish: project mentioned with no detail vs. no project at all
            if answer_metrics.get("project_no_detail"):
                improvements.append(
                    f"Depth scored {dep:.1f}/25. Mentioned a project but gave no detail or result."
                )
            else:
                improvements.append(f"Depth scored {dep:.1f}/25. Add concrete metrics, named tools, or outcomes.")

    return strengths, improvements


# ===========================================================================
# Speech Timing & Pauses from Word Timestamps
# ===========================================================================
def compute_speech_timing(
    word_items: list[dict],
    segments: list,
    samples: np.ndarray,
    sample_rate: int,
    clip_duration_s: float,
) -> dict:
    if clip_duration_s <= 0:
        return {
            "speech_duration_s": 0.0,
            "pause_ratio": 0.0,
            "longest_pause_s": 0.0,
            "speech_span_s": 0.0,
        }

    if len(word_items) >= 2:
        first_s = max(0.0, float(word_items[0]["start"]))
        last_e = min(clip_duration_s, float(word_items[-1]["end"]))
        span_s = max(0.0, last_e - first_s)
        gaps = [
            max(0.0, float(word_items[i]["start"]) - float(word_items[i - 1]["end"]))
            for i in range(1, len(word_items))
        ]
        longest_pause = max(gaps, default=0.0)
        excluded_gaps = sum(g for g in gaps if g > LONG_PAUSE_EXCLUDE_SECONDS)
        word_dur_sum = sum(max(0.0, float(w["end"]) - float(w["start"])) for w in word_items)
        speech_s = max(word_dur_sum, span_s - excluded_gaps)
        speech_s = min(clip_duration_s, speech_s)
        internal_pauses = sum(g for g in gaps if g >= PAUSE_RATIO_COUNT_MIN_SECONDS)
        pause_ratio = internal_pauses / max(span_s, 1e-6)
        return {
            "speech_duration_s": round(speech_s, 2),
            "pause_ratio": round(min(1.0, pause_ratio), 3),
            "longest_pause_s": round(longest_pause, 2),
            "speech_span_s": round(span_s, 2),
        }

    if len(word_items) == 1:
        dur = min(clip_duration_s, max(0.0, float(word_items[0]["end"]) - float(word_items[0]["start"])))
        return {
            "speech_duration_s": round(dur, 2),
            "pause_ratio": 0.0,
            "longest_pause_s": 0.0,
            "speech_span_s": round(dur, 2),
        }

    if segments:
        seg_speech = sum(
            max(0.0, min(clip_duration_s, float(getattr(seg, "end", 0.0))) - max(0.0, float(getattr(seg, "start", 0.0))))
            for seg in segments
        )
        return {
            "speech_duration_s": round(min(clip_duration_s, seg_speech), 2),
            "pause_ratio": 0.0,
            "longest_pause_s": 0.0,
            "speech_span_s": round(min(clip_duration_s, seg_speech), 2),
        }

    return {
        "speech_duration_s": 0.0,
        "pause_ratio": 0.0,
        "longest_pause_s": 0.0,
        "speech_span_s": 0.0,
    }
