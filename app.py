import os
import html
import tempfile

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summary, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Pipeline stage definitions (used to drive the sidebar checklist)
# ---------------------------------------------------------------------------
PIPELINE_STAGES = [
    ("audio", "🎧", "Audio Processing"),
    ("transcription", "📝", "Transcription"),
    ("title", "🏷️", "Title Generation"),
    ("summary", "📋", "Summarisation"),
    ("extraction", "🔎", "Extraction"),
    ("rag", "🧠", "RAG Engine"),
]

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --bg: #0b0b10;
        --bg-panel: #131318;
        --bg-card: #121218;
        --border: #24242c;
        --text: #f2f2f5;
        --muted: #8b8b96;
        --purple: #8b5cf6;
        --pink: #ec4899;
        --teal: #2dd4bf;
        --green: #4ade80;
        --blue: #3b82f6;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: var(--bg) !important;
        color: var(--text);
    }
    [data-testid="stHeader"] { background-color: transparent; }

    [data-testid="stSidebar"] {
        background-color: var(--bg-panel);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }

    /* ---- Sidebar logo block ---- */
    .logo-block { margin-bottom: 1.2rem; }
    .logo-block .logo-line {
        font-size: 1.5rem;
        font-weight: 800;
        line-height: 1.15;
        color: var(--text);
    }
    .logo-block .logo-sub {
        color: var(--muted);
        font-size: 0.65rem;
        letter-spacing: 0.22em;
        font-weight: 700;
        text-transform: uppercase;
        margin-top: 0.2rem;
    }

    /* ---- Generic pill / section badge ---- */
    .pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.15rem 0.7rem;
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        border: 1px solid;
        background: rgba(255,255,255,0.02);
        margin-bottom: 0.6rem;
    }
    .pill-purple { color: var(--purple); border-color: rgba(139,92,246,0.4); }
    .pill-pink   { color: var(--pink);   border-color: rgba(236,72,153,0.4); }
    .pill-teal   { color: var(--teal);   border-color: rgba(45,212,191,0.4); }
    .pill-green  { color: var(--green);  border-color: rgba(74,222,128,0.4); }
    .pill-blue   { color: var(--blue);   border-color: rgba(59,130,246,0.4); }

    /* ---- Hero header ---- */
    .hero-title {
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #ffffff 0%, #c9b8ff 45%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.4rem;
    }
    .hero-subtitle {
        color: var(--muted);
        font-size: 0.8rem;
        letter-spacing: 0.26em;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 1.2rem;
    }
    .hero-divider { border: none; border-top: 1px solid var(--border); margin: 0 0 2rem 0; }

    /* ---- Info / success banners ---- */
    .status-banner {
        border-radius: 10px;
        padding: 0.8rem 1.1rem;
        font-size: 0.9rem;
        margin-bottom: 1.6rem;
        border: 1px solid;
    }
    .status-banner.running {
        background: rgba(59,130,246,0.08);
        border-color: rgba(59,130,246,0.35);
        color: #bcd6ff;
    }
    .status-banner.done {
        background: rgba(74,222,128,0.08);
        border-color: rgba(74,222,128,0.35);
        color: #b9f6cf;
    }

    /* ---- Empty state ---- */
    .empty-state {
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; padding: 3rem 1rem 5rem 1rem;
    }
    .empty-state .emoji { font-size: 3.2rem; margin-bottom: 1.2rem; }
    .empty-state h2 { font-size: 1.8rem; font-weight: 700; color: var(--text); margin-bottom: 0.8rem; }
    .empty-state p { color: var(--muted); font-size: 0.95rem; max-width: 480px; line-height: 1.6; margin-bottom: 1.8rem; }
    .badge-row { display: flex; gap: 0.7rem; flex-wrap: wrap; justify-content: center; }

    /* ---- Result cards (Streamlit bordered containers) ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-card);
        border-color: var(--border) !important;
        border-radius: 12px !important;
    }

    .card-title { font-size: 1.4rem; font-weight: 700; color: var(--text); }

    /* ---- Pipeline status checklist ---- */
    .stage-row { display: flex; align-items: center; gap: 0.55rem; padding: 0.3rem 0; font-size: 0.85rem; }
    .stage-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
    .stage-dot.pending { background: #33333c; border: 1px solid #45454f; }
    .stage-dot.active  { background: var(--purple); box-shadow: 0 0 6px var(--purple); }
    .stage-dot.done    { background: var(--green); box-shadow: 0 0 6px var(--green); }
    .stage-label.pending { color: var(--muted); }
    .stage-label.active  { color: var(--text); font-weight: 600; }
    .stage-label.done    { color: var(--text); }

    /* ---- Transcript scroll panel ---- */
    .transcript-box {
        max-height: 480px;
        overflow-y: auto;
        font-size: 0.8rem;
        line-height: 1.6;
        color: var(--muted);
        padding-right: 0.4rem;
        white-space: pre-wrap;
    }

    /* ---- Buttons ---- */
    .stButton > button {
        background-color: var(--bg-panel);
        color: var(--text);
        border: 1px solid rgba(139,92,246,0.5);
        font-weight: 600;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--purple);
        border: 1px solid var(--purple);
        box-shadow: 0 0 18px rgba(139,92,246,0.45);
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #7c4ff0;
        box-shadow: 0 0 24px rgba(139,92,246,0.65);
    }

    textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: var(--bg-panel) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 600; }
    .stTabs [aria-selected="true"] { color: var(--text) !important; border-bottom-color: var(--purple) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processing" not in st.session_state:
    st.session_state.processing = False
if "pipeline_status" not in st.session_state:
    st.session_state.pipeline_status = {key: "pending" for key, _, _ in PIPELINE_STAGES}


def render_pipeline_status_html() -> str:
    rows = []
    for key, icon, label in PIPELINE_STAGES:
        state = st.session_state.pipeline_status.get(key, "pending")
        rows.append(
            f'<div class="stage-row">'
            f'<span class="stage-dot {state}"></span>'
            f'<span class="stage-label {state}">{icon} {label}</span>'
            f'</div>'
        )
    return "".join(rows)


def set_stage(status_placeholder, key: str, state: str):
    st.session_state.pipeline_status[key] = state
    status_placeholder.markdown(render_pipeline_status_html(), unsafe_allow_html=True)


def run_pipeline(source: str, language: str, status_placeholder, banner_placeholder) -> dict:
    banner_placeholder.markdown(
        '<div class="status-banner running">⚙️ Pipeline running — see sidebar for live status...</div>',
        unsafe_allow_html=True,
    )

    set_stage(status_placeholder, "audio", "active")
    chunks = process_input(source)
    set_stage(status_placeholder, "audio", "done")

    set_stage(status_placeholder, "transcription", "active")
    transcript = transcribe_all(chunks, language=language)
    set_stage(status_placeholder, "transcription", "done")

    set_stage(status_placeholder, "title", "active")
    title = generate_title(transcript)
    set_stage(status_placeholder, "title", "done")

    set_stage(status_placeholder, "summary", "active")
    summary_text = summary(transcript)
    set_stage(status_placeholder, "summary", "done")

    set_stage(status_placeholder, "extraction", "active")
    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)
    set_stage(status_placeholder, "extraction", "done")

    set_stage(status_placeholder, "rag", "active")
    rag_chain = build_rag_chain(transcript)
    set_stage(status_placeholder, "rag", "done")

    banner_placeholder.markdown(
        '<div class="status-banner done">✅ Analysis complete — results below</div>',
        unsafe_allow_html=True,
    )

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary_text,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="logo-block">
            <div class="logo-line">🎬 AI</div>
            <div class="logo-line">Video</div>
            <div class="logo-sub">Meeting Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<span class="pill pill-purple">Input</span>', unsafe_allow_html=True)

    input_mode = st.radio("Source type", ["YouTube URL", "Upload a file"], label_visibility="collapsed")

    source = None
    if input_mode == "YouTube URL":
        source = st.text_input("YouTube URL or File Path", placeholder="https://www.youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader("Upload audio/video file", type=["mp4", "mov", "mkv", "mp3", "wav", "m4a", "webm"])
        if uploaded_file is not None:
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                source = tmp.name

    language = st.selectbox("Language", ["english", "hinglish"], index=0)

    run_clicked = st.button(
        "⚡ Analyse",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.processing or not source,
    )

    st.markdown("<hr class='hero-divider' style='margin: 1.2rem 0;' />", unsafe_allow_html=True)
    st.markdown('<span class="pill pill-blue">Pipeline Status</span>', unsafe_allow_html=True)
    status_placeholder = st.empty()
    status_placeholder.markdown(render_pipeline_status_html(), unsafe_allow_html=True)

    if st.session_state.result is not None:
        st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)
        if st.button("Start over", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.pipeline_status = {key: "pending" for key, _, _ in PIPELINE_STAGES}
            st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="hero-title">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Transcribe &nbsp;·&nbsp; Summarise &nbsp;·&nbsp; Chat with your meetings</div>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="hero-divider" />', unsafe_allow_html=True)

banner_placeholder = st.empty()

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------
if run_clicked and source:
    st.session_state.processing = True
    st.session_state.pipeline_status = {key: "pending" for key, _, _ in PIPELINE_STAGES}
    try:
        st.session_state.result = run_pipeline(source, language, status_placeholder, banner_placeholder)
        st.session_state.chat_history = []
    except Exception as e:
        banner_placeholder.empty()
        st.error(f"Something went wrong while processing: {e}")
    finally:
        st.session_state.processing = False

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
result = st.session_state.result

if result is None:
    st.markdown(
        """
        <div class="empty-state">
            <div class="emoji">🎬</div>
            <h2>Ready to Analyse</h2>
            <p>Paste a YouTube URL or local file path in the sidebar, choose your
            language, and hit Analyse to get started.</p>
            <div class="badge-row">
                <span class="pill pill-purple">Transcription</span>
                <span class="pill pill-teal">Summarisation</span>
                <span class="pill pill-green">RAG Chat</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    if not run_clicked:
        st.markdown('<div class="status-banner done">✅ Analysis complete — results below</div>', unsafe_allow_html=True)

    left, right = st.columns([2.2, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<span class="pill pill-pink">🚀 Session Title</span>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-title">{html.escape(result["title"])}</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<span class="pill pill-purple">📋 Summary</span>', unsafe_allow_html=True)
            st.markdown(result["summary"])

        with st.container(border=True):
            st.markdown('<span class="pill pill-teal">✅ Action Items</span>', unsafe_allow_html=True)
            st.markdown(result["action_items"])

        with st.container(border=True):
            st.markdown('<span class="pill pill-blue">🔑 Key Decisions</span>', unsafe_allow_html=True)
            st.markdown(result["key_decisions"])

        with st.container(border=True):
            st.markdown('<span class="pill pill-green">❓ Open Questions</span>', unsafe_allow_html=True)
            st.markdown(result["open_questions"])

        with st.container(border=True):
            st.markdown('<span class="pill pill-purple">💬 Chat</span>', unsafe_allow_html=True)
            st.caption("Ask questions about this meeting/video.")

            for role, text in st.session_state.chat_history:
                with st.chat_message(role):
                    st.markdown(text)

            question = st.chat_input("Ask something about this meeting...")
            if question:
                st.session_state.chat_history.append(("user", question))
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            answer = ask_question(result["rag_chain"], question)
                        except Exception as e:
                            answer = f"⚠️ Error answering question: {e}"
                        st.markdown(answer)
                st.session_state.chat_history.append(("assistant", answer))

    with right:
        with st.container(border=True):
            st.markdown('<span class="pill pill-blue">📄 Full Transcript</span>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="transcript-box">{html.escape(result["transcript"])}</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download transcript (.txt)",
                data=result["transcript"],
                file_name="transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )