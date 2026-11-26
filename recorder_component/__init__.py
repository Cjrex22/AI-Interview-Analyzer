"""Static custom Streamlit component for in-browser MediaRecorder capture."""

from __future__ import annotations

import os
from typing import Any

import streamlit.components.v1 as components
from streamlit.runtime.scriptrunner import get_script_run_ctx

_FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

_recorder_func = (
    components.declare_component("session_recorder", path=_FRONTEND_DIR)
    if get_script_run_ctx() is not None
    else None
)


def session_recorder(
    key: str = "interview_recorder",
    reset_nonce: int = 0,
    max_duration_s: int = 180,
) -> dict[str, Any] | None:
    """Render the unified in-browser camera + mic MediaRecorder widget and return latest event."""
    if _recorder_func is None:
        return None
    return _recorder_func(
        key=key,
        reset_nonce=int(reset_nonce),
        max_duration_s=int(max_duration_s),
        default=None,
    )
