"""Temporary Streamlit UI profiling for rerun diagnostics (Phase 0).

Enable via environment ``KIRANA_UI_PROFILE=1`` or the sidebar expander checkbox.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Generator

if TYPE_CHECKING:
    import streamlit as st

PROFILE_ENV = "KIRANA_UI_PROFILE"
SESSION_FLAG = "_ui_profile_enabled"
TIMINGS_KEY = "_ui_timings"
CURRENT_KEY = "_ui_timings_current"
RERUN_COUNT_KEY = "_ui_rerun_count"
RERUN_WALL_START_KEY = "_ui_rerun_wall_started_at"
# Top-level blocks for ``total`` (nested health_* are subsets of sidebar_total).
TOP_LEVEL_BLOCKS = ("health_main", "sidebar_total", "page_handler")


def _env_enabled() -> bool:
    return os.environ.get(PROFILE_ENV, "").strip().lower() in ("1", "true", "yes")


def is_enabled() -> bool:
    """True when profiling is on (env or session flag)."""
    if _env_enabled():
        return True
    try:
        import streamlit as st_module

        return bool(st_module.session_state.get(SESSION_FLAG, False))
    except Exception:
        return False


@contextmanager
def measure(block: str) -> Generator[None, None, None]:
    """Accumulate wall time for *block* in the current rerun."""
    if not is_enabled():
        yield
        return
    import streamlit as st_module

    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        current: dict[str, float] = st_module.session_state.setdefault(CURRENT_KEY, {})
        current[block] = current.get(block, 0.0) + elapsed


def begin_rerun() -> None:
    """Reset per-rerun accumulators at the start of ``main()``."""
    if not is_enabled():
        return
    import streamlit as st_module

    st_module.session_state[RERUN_WALL_START_KEY] = time.perf_counter()
    st_module.session_state[CURRENT_KEY] = {}


def finalize_rerun(*, page: str | None = None) -> None:
    """Publish block timings to ``st.session_state[TIMINGS_KEY]``."""
    if not is_enabled():
        return
    import streamlit as st_module

    current: dict[str, float] = st_module.session_state.pop(CURRENT_KEY, {})
    total = sum(current.get(k, 0.0) for k in TOP_LEVEL_BLOCKS)
    wall_start = st_module.session_state.pop(RERUN_WALL_START_KEY, None)
    total_rerun_wall = (
        time.perf_counter() - wall_start if wall_start is not None else None
    )
    rerun_count = int(st_module.session_state.get(RERUN_COUNT_KEY, 0)) + 1
    st_module.session_state[RERUN_COUNT_KEY] = rerun_count
    payload: dict[str, Any] = {
        **current,
        "total": total,
        "rerun_count": rerun_count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "page": page,
    }
    if total_rerun_wall is not None:
        payload["total_rerun_wall"] = total_rerun_wall
    st_module.session_state[TIMINGS_KEY] = payload


def render_profile_sidebar_toggle() -> None:
    """Sidebar expander to toggle profiling when env is off."""
    if _env_enabled():
        return
    import streamlit as st_module

    with st_module.expander("🐛 UI profiling", expanded=False):
        st_module.session_state[SESSION_FLAG] = st_module.checkbox(
            "Включить замеры rerun",
            value=bool(st_module.session_state.get(SESSION_FLAG, False)),
            key="_ui_profile_checkbox",
        )


def render_profile_panel() -> None:
    """Compact timings panel (sidebar if space, else bottom of main area)."""
    if not is_enabled():
        return
    import streamlit as st_module

    data: dict[str, Any] | None = st_module.session_state.get(TIMINGS_KEY)
    if not data:
        return

    meta_keys = {"total", "total_rerun_wall", "rerun_count", "timestamp", "page"}
    wall = data.get("total_rerun_wall")
    lines = [
        f"**total_rerun_wall:** {wall:.3f} s" if isinstance(wall, (int, float)) else None,
        f"**total (blocks):** {data.get('total', 0):.3f} s",
        f"**rerun:** {data.get('rerun_count', '?')}",
    ]
    lines = [line for line in lines if line]
    page = data.get("page")
    if page:
        lines.append(f"**page:** {page}")
    for key in sorted(k for k in data if k not in meta_keys):
        val = data[key]
        if isinstance(val, (int, float)):
            lines.append(f"- `{key}`: {val:.3f} s")

    body = "\n".join(lines)
    with st_module.sidebar.expander("⏱ Последний rerun", expanded=False):
        st_module.markdown(body)
        if data.get("timestamp"):
            st_module.caption(str(data["timestamp"]))


@contextmanager
def measure_into(blocks: dict[str, float], block: str) -> Generator[None, None, None]:
    """Non-Streamlit helper for baseline timing blocks (used outside Streamlit reruns)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        blocks[block] = blocks.get(block, 0.0) + (time.perf_counter() - t0)


def blocks_total(blocks: dict[str, float]) -> float:
    return sum(blocks.values())
