"""Streamlit web interface and Evaluation Dashboard for the College FAQ RAG Chatbot."""

from __future__ import annotations

import html
import re
import time
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.chatbot import (
    DATA_PATH,
    EMBEDDING_MODEL_NAME,
    FALLBACK_RESPONSE,
    LLM_MODEL_NAME,
    SIMILARITY_THRESHOLD,
    TOP_K,
    ChatResponse,
    EvaluationSummary,
    RAGChatbot,
    run_evaluation,
)

# ---------------------------------------------------------------------------
# Page Configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MITM FAQ Intelligence — Grounded RAG Assistant",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTED_QUESTIONS: list[tuple[str, str]] = [
    ("Courses", "What B.Tech branches and postgraduate programs are offered at MITM?"),
    ("Admissions", "What are the important admission dates and eligibility for B.Tech CSE?"),
    ("Hostel", "What is the annual domestic hostel and mess fee?"),
    ("Placements", "Does the institution help students find jobs?"),
    ("Fees", "What is the annual tuition fee for B.Tech CSE and can it be paid in installments?"),
    ("Facilities", "What library timings, computing labs, and campus Wi-Fi exist?"),
]

AVAILABLE_MODELS: list[str] = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
]

# ---------------------------------------------------------------------------
# Custom Editorial Tech Dark CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter+Tight:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-ink: #0B0D12;
    --bg-surface: #12161F;
    --bg-glass: rgba(18, 22, 31, 0.72);
    --bg-glass-strong: rgba(22, 27, 38, 0.88);
    --border-hairline: rgba(244, 242, 236, 0.09);
    --border-hover: rgba(200, 241, 53, 0.42);
    --text-primary: #F4F2EC;
    --text-secondary: #9CA3B2;
    --text-muted: #677082;
    --accent: #C8F135;
    --accent-soft: rgba(200, 241, 53, 0.12);
    --danger: #F87171;
    --danger-soft: rgba(248, 113, 113, 0.12);
    --warn: #FBBF24;
    --font-display: 'Instrument Serif', Georgia, serif;
    --font-sans: 'Inter Tight', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

/* Global canvas & subtle grain texture */
.stApp {
    background-color: var(--bg-ink);
    color: var(--text-primary);
    font-family: var(--font-sans);
    background-image:
        radial-gradient(ellipse 70% 45% at 15% -5%, rgba(200, 241, 53, 0.06), transparent 60%),
        radial-gradient(ellipse 55% 40% at 88% 5%, rgba(148, 163, 184, 0.05), transparent 60%);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.025;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

/* Hide Streamlit default chrome while keeping sidebar toggle functional */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

/* Custom selection, scrollbar, focus rings */
::selection {
    background: var(--accent);
    color: #0B0D12;
}
::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}
::-webkit-scrollbar-track {
    background: #0B0D12;
}
::-webkit-scrollbar-thumb {
    background: rgba(244, 242, 236, 0.16);
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(200, 241, 53, 0.45);
}
*:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}

/* Main container spacing */
.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 4.5rem !important;
    max-width: 1120px !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0E1118 !important;
    border-right: 1px solid var(--border-hairline) !important;
}
[data-testid="stSidebar"] .stMarkdown h3,
[data-testid="stSidebar"] .stMarkdown h4 {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-top: 1rem;
    margin-bottom: 0.4rem;
}

/* Hero header with slow animated aurora mesh */
@keyframes auroraDrift {
    0% { transform: translate3d(-4%, -2%, 0) scale(1); }
    50% { transform: translate3d(4%, 3%, 0) scale(1.06); }
    100% { transform: translate3d(-4%, -2%, 0) scale(1); }
}

.hero-shell {
    position: relative;
    overflow: hidden;
    border: 1px solid var(--border-hairline);
    border-radius: 16px;
    padding: 1.55rem 1.85rem;
    margin-bottom: 1.25rem;
    background: var(--bg-glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 18px 40px rgba(0, 0, 0, 0.32);
}

.hero-aurora {
    position: absolute;
    inset: -40%;
    background:
        radial-gradient(circle at 22% 35%, rgba(200, 241, 53, 0.14), transparent 42%),
        radial-gradient(circle at 78% 60%, rgba(244, 242, 236, 0.06), transparent 46%);
    filter: blur(36px);
    animation: auroraDrift 16s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}

.hero-content {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
}

.hero-kicker {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.35rem;
}

.hero-title {
    font-family: var(--font-display);
    font-size: clamp(2rem, 3.2vw, 2.75rem);
    font-weight: 400;
    line-height: 1.05;
    color: var(--text-primary);
    margin: 0;
    letter-spacing: -0.01em;
}

.hero-subtitle {
    font-size: 0.94rem;
    color: var(--text-secondary);
    margin: 0.45rem 0 0 0;
    max-width: 64ch;
    line-height: 1.48;
}

.hero-pill-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.hero-pill {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    border: 1px solid var(--border-hairline);
    background: rgba(11, 13, 18, 0.55);
    color: var(--text-secondary);
}

.hero-pill strong {
    color: var(--text-primary);
    font-weight: 500;
}

/* Glassmorphism stat cards */
.glass-card {
    background: var(--bg-glass);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    transition: border-color 200ms ease, transform 200ms ease, box-shadow 200ms ease;
}

.glass-card:hover {
    border-color: var(--border-hover);
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
}

.stat-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.55rem;
    margin-bottom: 0.65rem;
}

.stat-box {
    background: rgba(18, 22, 31, 0.7);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.6rem 0.75rem;
}

.stat-label {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
}

.stat-value {
    font-family: var(--font-mono);
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 0.15rem;
}

.stat-value.accent {
    color: var(--accent);
}

/* Welcome card */
.welcome-panel {
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 1rem;
    background: linear-gradient(180deg, rgba(18, 22, 31, 0.78), rgba(14, 17, 24, 0.72));
}

.welcome-heading {
    font-family: var(--font-display);
    font-size: 1.55rem;
    color: var(--text-primary);
    margin: 0 0 0.25rem 0;
}

.welcome-copy {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 0;
}

/* Suggested question chips (Streamlit buttons inside welcome grid) */
div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
    background: rgba(18, 22, 31, 0.78) !important;
    border: 1px solid var(--border-hairline) !important;
    color: var(--text-primary) !important;
    border-radius: 12px !important;
    padding: 0.75rem 0.9rem !important;
    text-align: left !important;
    font-family: var(--font-sans) !important;
    font-size: 0.86rem !important;
    line-height: 1.35 !important;
    min-height: 4.5rem !important;
    transition: transform 200ms ease, border-color 200ms ease, box-shadow 200ms ease, background 200ms ease !important;
}

div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
    transform: translateY(-2px) !important;
    border-color: var(--accent) !important;
    background: rgba(200, 241, 53, 0.07) !important;
    box-shadow: 0 8px 22px rgba(200, 241, 53, 0.08) !important;
}

/* Chat message animations & bubbles */
@keyframes messageSlideIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.chat-row {
    display: flex;
    width: 100%;
    margin: 0.65rem 0 0.35rem 0;
    animation: messageSlideIn 260ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
}

.chat-row.user {
    justify-content: flex-end;
}

.chat-row.assistant {
    justify-content: flex-start;
}

.bubble-user {
    max-width: 76%;
    background: rgba(22, 27, 38, 0.85);
    border: 1px solid rgba(200, 241, 53, 0.42);
    border-radius: 14px 14px 4px 14px;
    padding: 0.82rem 1.1rem;
    color: var(--text-primary);
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.bubble-role {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
}

.bubble-assistant {
    width: 100%;
    max-width: 88%;
    background: var(--bg-glass);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border-hairline);
    border-radius: 14px 14px 14px 4px;
    padding: 1rem 1.2rem;
    color: var(--text-primary);
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 12px 30px rgba(0, 0, 0, 0.25);
}

.bubble-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-hairline);
}

.badge-grounded {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid rgba(200, 241, 53, 0.35);
}

.badge-unanswered {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: var(--danger-soft);
    color: var(--danger);
    border: 1px solid rgba(248, 113, 113, 0.35);
}

.badge-greeting {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.12);
    color: var(--text-secondary);
    border: 1px solid rgba(148, 163, 184, 0.28);
}

.meta-telemetry {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-muted);
}

.cite-pill {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    padding: 0.08rem 0.42rem;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid rgba(200, 241, 53, 0.3);
    white-space: nowrap;
}

/* Thinking indicator */
@keyframes pulseDot {
    0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
    40% { opacity: 1; transform: scale(1.1); }
}

@keyframes shimmerSlide {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.thinking-box {
    display: inline-flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.75rem 1.05rem;
    border-radius: 12px;
    border: 1px solid var(--border-hairline);
    background: var(--bg-glass);
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.thinking-dots span {
    display: inline-block;
    width: 6px;
    height: 6px;
    margin-right: 3px;
    border-radius: 50%;
    background: var(--accent);
    animation: pulseDot 1.2s infinite ease-in-out;
}
.thinking-dots span:nth-child(2) { animation-delay: 0.18s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.36s; }

.thinking-stage {
    background: linear-gradient(90deg, #9CA3B2 0%, #F4F2EC 50%, #9CA3B2 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmerSlide 2.2s linear infinite;
}

/* Source cards & animated score bar */
@keyframes barGrow {
    from { width: 0%; }
}

.source-card {
    background: rgba(13, 16, 23, 0.85);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 0.78rem 0.95rem;
    margin-bottom: 0.55rem;
    transition: border-color 200ms ease, transform 200ms ease;
}

.source-card:hover {
    border-color: var(--border-hover);
    transform: translateY(-1px);
}

.source-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.42rem;
}

.source-id {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--text-primary);
}

.category-chip {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    border: 1px solid var(--border-hairline);
    background: rgba(244, 242, 236, 0.05);
    color: var(--text-secondary);
}

.score-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.38rem 0 0.45rem 0;
}

.score-track {
    flex: 1;
    height: 6px;
    border-radius: 999px;
    background: rgba(244, 242, 236, 0.08);
    overflow: hidden;
}

.score-fill {
    height: 100%;
    border-radius: 999px;
    animation: barGrow 550ms cubic-bezier(0.22, 1, 0.36, 1);
}

.score-high { background: #C8F135; }
.score-med  { background: #FBBF24; }
.score-low  { background: #F87171; }

.score-pct {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    min-width: 3.6rem;
    text-align: right;
    color: var(--text-primary);
}

.source-q {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.22rem;
}

.source-a {
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

/* Styled tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
    border-radius: 8px;
    padding: 0.45rem 0.95rem;
    transition: all 200ms ease;
}
.stTabs [aria-selected="true"] {
    color: #0B0D12 !important;
    background: var(--accent) !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Styled chat input */
[data-testid="stChatInput"] {
    background: rgba(18, 22, 31, 0.92) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 14px !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px rgba(200, 241, 53, 0.25) !important;
}

/* Dashboard KPI row */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.85rem 0 1.2rem 0;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .bubble-user, .bubble-assistant {
        max-width: 100%;
    }
}

.kpi-card {
    background: var(--bg-glass);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    transition: border-color 200ms ease, transform 200ms ease;
}

.kpi-card:hover {
    border-color: var(--border-hover);
    transform: translateY(-1px);
}

.kpi-label {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-muted);
}

.kpi-num {
    font-family: var(--font-mono);
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 0.22rem;
}

.kpi-num.lime { color: var(--accent); }
.kpi-num.coral { color: var(--danger); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State & Caching Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing default FAQ index and embedding model...")
def get_default_chatbot() -> RAGChatbot:
    """Build or load the default persisted College FAQ chatbot once per server."""
    return RAGChatbot(dataset_source=DATA_PATH, persist_default=True)


def _init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_bot" not in st.session_state:
        st.session_state.active_bot = get_default_chatbot()
    if "is_custom_dataset" not in st.session_state:
        st.session_state.is_custom_dataset = False
    if "last_upload_sig" not in st.session_state:
        st.session_state.last_upload_sig = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "eval_summary" not in st.session_state:
        st.session_state.eval_summary = None


def _format_answer_html(text: str) -> str:
    """Escape HTML and style [Source #ID] citations as monospace pills."""
    escaped = html.escape(text)
    escaped = re.sub(
        r"\[Source #([A-Za-z0-9_-]+)\]",
        r'<span class="cite-pill">Source #\1</span>',
        escaped,
    )
    paragraphs = [p.strip() for p in escaped.split("\n\n") if p.strip()]
    if not paragraphs:
        return escaped.replace("\n", "<br>")
    return "".join(f"<p style='margin:0 0 0.55rem 0;'>{p.replace(chr(10), '<br>')}</p>" for p in paragraphs)


def _render_user_bubble(content: str) -> None:
    """Render a right-aligned user chat bubble."""
    safe = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="chat-row user">
            <div class="bubble-user">
                <div class="bubble-role">You</div>
                <div>{safe}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_bubble(msg: dict[str, Any]) -> None:
    """Render a left-aligned glassmorphic assistant card with grounding badge and latency."""
    status = msg.get("status", "unanswered")
    grounded = bool(msg.get("grounded", False))
    latency_ms = float(msg.get("latency_ms", 0.0))
    best_score = float(msg.get("best_score", 0.0))

    if status == "grounded" and grounded:
        badge_html = '<span class="badge-grounded">Grounded</span>'
    elif status == "greeting":
        badge_html = '<span class="badge-greeting">Assistant</span>'
    elif status == "error":
        badge_html = '<span class="badge-unanswered">API Error</span>'
    else:
        badge_html = '<span class="badge-unanswered">Not in dataset</span>'

    telemetry = f"{latency_ms:.0f} ms"
    if status in {"grounded", "unanswered"} and best_score > 0:
        telemetry = f"top sim {best_score * 100:.1f}% · {latency_ms:.0f} ms"

    body_html = _format_answer_html(msg.get("answer", ""))
    st.markdown(
        f"""
        <div class="chat-row assistant">
            <div class="bubble-assistant">
                <div class="bubble-meta">
                    {badge_html}
                    <span class="meta-telemetry">{html.escape(telemetry)}</span>
                </div>
                <div>{body_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sources_panel(sources: list[dict[str, Any]]) -> None:
    """Render expandable retrieved source cards with color-coded similarity bars."""
    if not sources:
        return
    with st.expander(f"Retrieved Sources ({len(sources)})", expanded=False):
        for src in sources:
            score = float(src.get("score", 0.0))
            pct = max(0.0, min(100.0, score * 100.0))
            if score >= 0.70:
                bar_cls = "score-high"
                tier_label = "High"
            elif score >= 0.50:
                bar_cls = "score-med"
                tier_label = "Medium"
            else:
                bar_cls = "score-low"
                tier_label = "Low"

            row_id = html.escape(str(src.get("row_id", "")))
            category = html.escape(str(src.get("category", "General")))
            question = html.escape(str(src.get("question", "")))
            answer = html.escape(str(src.get("answer", "")))

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-id">Source #{row_id}</span>
                        <span class="category-chip">{category} · {tier_label}</span>
                    </div>
                    <div class="score-row">
                        <div class="score-track">
                            <div class="score-fill {bar_cls}" style="width: {pct:.1f}%;"></div>
                        </div>
                        <span class="score-pct">{pct:.1f}%</span>
                    </div>
                    <div class="source-q">{question}</div>
                    <div class="source-a">{answer}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _export_chat_markdown(messages: list[dict[str, Any]]) -> str:
    """Serialize conversation history into a clean downloadable Markdown transcript."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# MITM FAQ Chatbot Transcript ({timestamp})",
        "",
    ]
    for msg in messages:
        if msg["role"] == "user":
            lines.append(f"### User\n{msg['content']}\n")
        else:
            status = "Grounded" if msg.get("grounded") else msg.get("status", "Unanswered").title()
            latency = float(msg.get("latency_ms", 0.0))
            lines.append(f"### Assistant (`{status}` | `{latency:.0f} ms`)\n{msg['answer']}\n")
            if msg.get("grounded") and msg.get("sources"):
                lines.append("**Retrieved Sources:**")
                for src in msg["sources"]:
                    lines.append(
                        f"- `[Source #{src['row_id']}]` ({src['category']}, "
                        f"similarity={src['score']:.3f}) — {src['question']}"
                    )
                lines.append("")
    return "\n".join(lines)


def _render_sidebar(bot: RAGChatbot) -> tuple[int, float, str, bool]:
    """Render sidebar control panel and return active inference settings."""
    with st.sidebar:
        st.markdown("### Dataset Telemetry")
        stats = bot.cleaning_stats
        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-label">Clean Rows</div>
                    <div class="stat-value accent">{stats.clean_rows}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Categories</div>
                    <div class="stat-value">{len(stats.categories)}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Rows Removed</div>
                    <div class="stat-value">{stats.total_removed}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Raw Input</div>
                    <div class="stat-value">{stats.raw_rows}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Source: `{stats.source_name}` · Dropped `{stats.removed_missing}` blank/missing "
            f"& `{stats.removed_duplicates}` duplicate row(s)."
        )

        st.markdown("### Retrieval & Model")
        top_k = st.slider(
            "Top-K Records",
            min_value=1,
            max_value=8,
            value=TOP_K,
            step=1,
            help="Number of top cosine-ranked FAQ records passed to the gate.",
        )
        threshold = st.slider(
            "Similarity Threshold",
            min_value=0.20,
            max_value=0.80,
            value=SIMILARITY_THRESHOLD,
            step=0.01,
            help="Minimum cosine score required before invoking the LLM.",
        )
        selected_model = st.selectbox(
            "Groq LLM Model",
            options=AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(LLM_MODEL_NAME) if LLM_MODEL_NAME in AVAILABLE_MODELS else 0,
        )
        show_sources = st.toggle("Show retrieved sources", value=True)
        st.caption(f"Embedder: `{EMBEDDING_MODEL_NAME}`")

        st.markdown("### Session Actions")
        col_clear, col_export = st.columns(2)
        with col_clear:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_prompt = None
                st.rerun()
        with col_export:
            if st.session_state.messages:
                st.download_button(
                    label="Export .md",
                    data=_export_chat_markdown(st.session_state.messages),
                    file_name="mitm_faq_chat.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            else:
                st.button("Export .md", disabled=True, use_container_width=True)

        st.markdown("### Custom Dataset")
        uploaded = st.file_uploader(
            "Upload CSV or JSON FAQ",
            type=["csv", "json"],
            help="Must contain `question` and `answer` columns (optional `id`, `category`).",
        )
        if uploaded is not None:
            sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.last_upload_sig != sig:
                progress = st.progress(0.15, text="Cleaning uploaded dataset...")
                try:
                    ext = uploaded.name.rsplit(".", 1)[-1].lower()
                    progress.progress(0.45, text="Generating embeddings & FAISS index...")
                    custom_bot = RAGChatbot(
                        dataset_source=uploaded,
                        file_type=ext,
                        persist_default=False,
                        llm_model_name=selected_model,
                    )
                    progress.progress(1.0, text="Index ready.")
                    st.session_state.active_bot = custom_bot
                    st.session_state.is_custom_dataset = True
                    st.session_state.last_upload_sig = sig
                    st.session_state.messages = []
                    st.session_state.eval_summary = None
                    st.rerun()
                except Exception as exc:
                    progress.empty()
                    st.error(f"Could not index uploaded file: {exc}")

        if st.session_state.is_custom_dataset:
            if st.button("Reset to default dataset", use_container_width=True):
                st.session_state.active_bot = get_default_chatbot()
                st.session_state.is_custom_dataset = False
                st.session_state.last_upload_sig = None
                st.session_state.messages = []
                st.rerun()

    return top_k, threshold, selected_model, show_sources


def _render_hero(bot: RAGChatbot) -> None:
    """Render the custom dark editorial hero header."""
    stats = bot.cleaning_stats
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-aurora"></div>
            <div class="hero-content">
                <div>
                    <div class="hero-kicker">Meridian Institute · Strictly Grounded RAG</div>
                    <h1 class="hero-title">Campus Knowledge, Verified by Retrieval</h1>
                    <p class="hero-subtitle">
                        Answers strictly from <span style="font-family:var(--font-mono);color:var(--text-primary);">{html.escape(stats.source_name)}</span>
                        using normalized MiniLM embeddings, FAISS inner-product search, and a hard refusal gate.
                    </p>
                </div>
                <div class="hero-pill-group">
                    <span class="hero-pill"><strong>{stats.clean_rows}</strong> records</span>
                    <span class="hero-pill"><strong>{len(stats.categories)}</strong> topics</span>
                    <span class="hero-pill">gate <strong>zero-hallucination</strong></span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _process_query(
    prompt: str,
    bot: RAGChatbot,
    top_k: int,
    threshold: float,
    model_name: str,
    show_sources: bool,
) -> None:
    """Execute the RAG pipeline for a user query with animated stage progress and typewriter."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    _render_user_bubble(prompt)

    thinking_slot = st.empty()
    thinking_slot.markdown(
        """
        <div class="chat-row assistant">
            <div class="thinking-box">
                <div class="thinking-dots"><span></span><span></span><span></span></div>
                <span class="thinking-stage">Embedding query → Searching index</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    def _on_stage(stage_label: str) -> None:
        thinking_slot.markdown(
            f"""
            <div class="chat-row assistant">
                <div class="thinking-box">
                    <div class="thinking-dots"><span></span><span></span><span></span></div>
                    <span class="thinking-stage">Embedding query → Searching index → {html.escape(stage_label)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    response: ChatResponse = bot.ask(
        query=prompt,
        top_k=top_k,
        threshold=threshold,
        model_name=model_name,
        stage_callback=_on_stage,
    )

    # Smooth typewriter reveal inside glassmorphic bubble once post-checked
    words = response.answer.split(" ")
    if len(words) > 2 and response.status != "error":
        streamed = ""
        step = max(1, len(words) // 28)
        for idx in range(0, len(words), step):
            streamed = " ".join(words[: idx + step])
            thinking_slot.markdown(
                f"""
                <div class="chat-row assistant">
                    <div class="bubble-assistant">
                        <div class="bubble-meta">
                            <span class="badge-greeting">Streaming</span>
                            <span class="meta-telemetry">verifying grounding...</span>
                        </div>
                        <div>{_format_answer_html(streamed)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            time.sleep(0.018)

    thinking_slot.empty()

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "answer": response.answer,
        "sources": response.sources if response.grounded else [],
        "scores": response.scores if response.grounded else [],
        "best_score": response.best_score,
        "latency_ms": response.latency_ms,
        "grounded": response.grounded,
        "status": response.status,
    }
    st.session_state.messages.append(assistant_msg)
    _render_assistant_bubble(assistant_msg)
    if show_sources and assistant_msg["grounded"] and assistant_msg["sources"]:
        _render_sources_panel(assistant_msg["sources"])


def _render_chat_tab(
    bot: RAGChatbot,
    top_k: int,
    threshold: float,
    model_name: str,
    show_sources: bool,
) -> None:
    """Render the interactive chat tab with welcome chips, history, and chat input."""
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            """
            <div class="welcome-panel">
                <h2 class="welcome-heading">Ask anything covered in the college FAQ.</h2>
                <p class="welcome-copy">
                    Questions outside the dataset (such as international hostel fees, visas, or weather)
                    are refused verbatim rather than guessed. Select a topic below or type your own question.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for row_start in (0, 3):
            cols = st.columns(3)
            for col_idx in range(3):
                cat_label, q_text = SUGGESTED_QUESTIONS[row_start + col_idx]
                with cols[col_idx]:
                    if st.button(f"{cat_label.upper()}\n{q_text}", key=f"chip_{row_start + col_idx}", use_container_width=True):
                        st.session_state.pending_prompt = q_text
                        st.rerun()

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            _render_user_bubble(msg["content"])
        else:
            _render_assistant_bubble(msg)
            if show_sources and msg.get("grounded") and msg.get("sources"):
                _render_sources_panel(msg["sources"])

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _process_query(queued, bot, top_k, threshold, model_name, show_sources)

    user_input = st.chat_input("Ask about MITM courses, admissions, tuition, hostels, placements, or facilities...")
    if user_input and user_input.strip():
        _process_query(user_input.strip(), bot, top_k, threshold, model_name, show_sources)


def _render_dashboard_tab(
    bot: RAGChatbot,
    top_k: int,
    threshold: float,
    model_name: str,
) -> None:
    """Render the Evaluation Dashboard tab calling run_evaluation() and Plotly chart."""
    st.markdown(
        """
        <div class="welcome-panel" style="margin-bottom:0.85rem;">
            <h2 class="welcome-heading">Grounding & Retrieval Evaluation Suite</h2>
            <p class="welcome-copy">
                Executes 15 curated factual, paraphrased, out-of-dataset, and near-miss test cases against
                the active FAISS index and Groq LLM, updating <code style="color:var(--accent);">test_report.md</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_btn, col_info = st.columns([1.2, 3.0])
    with col_btn:
        run_clicked = st.button("Run Evaluation Suite", type="primary", use_container_width=True)
    with col_info:
        st.caption(
            f"Active parameters: `top_k={top_k}` · `threshold={threshold:.2f}` · `model={model_name}`"
        )

    if run_clicked:
        if st.session_state.is_custom_dataset:
            st.warning("Evaluation suite targets the default MITM FAQ dataset; switch back to default dataset first.")
        else:
            with st.spinner("Running 15 evaluation cases through FAISS + Groq..."):
                try:
                    summary = run_evaluation(
                        chatbot=bot,
                        top_k=top_k,
                        threshold=threshold,
                        model_name=model_name,
                        write_report=True,
                    )
                    st.session_state.eval_summary = summary
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")

    summary: EvaluationSummary | None = st.session_state.eval_summary
    if summary is None:
        st.info("Click **Run Evaluation Suite** to execute all 15 test cases and inspect live accuracy metrics.")
        return

    halluc_cls = "lime" if summary.hallucination_count == 0 else "coral"
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Overall Pass Rate</div>
                <div class="kpi-num lime">{summary.overall_accuracy:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Retrieval Hit@K</div>
                <div class="kpi-num">{summary.retrieval_accuracy:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Grounding Accuracy</div>
                <div class="kpi-num lime">{summary.grounding_accuracy:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Hallucinations</div>
                <div class="kpi-num {halluc_cls}">{summary.hallucination_count}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg Latency</div>
                <div class="kpi-num">{summary.avg_latency_ms:.0f} ms</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Plotly chart: Top Cosine Score per Test Case with Threshold Reference Line
    case_labels = [f"#{r.case_id} ({r.case_type[:4]})" for r in summary.rows]
    scores = [r.top_score for r in summary.rows]
    colors = ["#C8F135" if r.passed else "#F87171" for r in summary.rows]
    hover_text = [
        f"Case #{r.case_id}: {r.question}<br>"
        f"Type: {r.case_type}<br>"
        f"Top Score: {r.top_score:.4f}<br>"
        f"Grounded: {'Yes' if r.grounded else 'No'}<br>"
        f"Result: {'PASS' if r.passed else 'FAIL'}"
        for r in summary.rows
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=case_labels,
            y=scores,
            marker=dict(color=colors, line=dict(width=0)),
            hovertext=hover_text,
            hoverinfo="text",
            name="Top Cosine Score",
        )
    )
    fig.add_hline(
        y=summary.threshold,
        line_dash="dash",
        line_color="#F4F2EC",
        opacity=0.65,
        annotation_text=f"Threshold ({summary.threshold:.2f})",
        annotation_font=dict(color="#F4F2EC", family="JetBrains Mono, monospace", size=11),
    )
    fig.update_layout(
        title=dict(
            text="Cosine Similarity Score per Evaluation Case vs. Threshold Gate",
            font=dict(family="Instrument Serif, Georgia, serif", size=20, color="#F4F2EC"),
        ),
        paper_bgcolor="rgba(18, 22, 31, 0.55)",
        plot_bgcolor="rgba(11, 13, 18, 0.35)",
        font=dict(family="JetBrains Mono, monospace", color="#9CA3B2", size=11),
        yaxis=dict(range=[0, 1.0], gridcolor="rgba(244, 242, 236, 0.07)", title="Cosine Score"),
        xaxis=dict(gridcolor="rgba(244, 242, 236, 0.04)"),
        margin=dict(l=48, r=24, t=54, b=42),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    table_df = pd.DataFrame(
        [
            {
                "#": r.case_id,
                "Question": r.question,
                "Type": r.case_type,
                "Retrieved IDs": ", ".join(f"#{i}" for i in r.retrieved_ids) if r.retrieved_ids else "—",
                "Top Score": round(r.top_score, 4),
                "Grounded": "Yes" if r.grounded else "No",
                "Latency (ms)": round(r.latency_ms, 1),
                "Result": "PASS" if r.passed else "FAIL",
                "Actual Response": r.actual[:110] + ("..." if len(r.actual) > 110 else ""),
            }
            for r in summary.rows
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the Streamlit application."""
    _init_session_state()
    bot: RAGChatbot = st.session_state.active_bot

    top_k, threshold, selected_model, show_sources = _render_sidebar(bot)
    _render_hero(bot)

    chat_tab, eval_tab = st.tabs(["Chat Assistant", "Evaluation Dashboard"])
    with chat_tab:
        _render_chat_tab(bot, top_k, threshold, selected_model, show_sources)
    with eval_tab:
        _render_dashboard_tab(bot, top_k, threshold, selected_model)


if __name__ == "__main__":
    main()
