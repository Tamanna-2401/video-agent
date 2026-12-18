import os
import re
import uuid
import shutil
import tempfile
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# 1. Page config MUST be the first Streamlit command
st.set_page_config(
    page_title="AI Video Agent — Turn Videos into Knowledge",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Load .env locally and sync Streamlit Cloud secrets BEFORE importing core modules
load_dotenv()
try:
    for key, value in st.secrets.items():
        if isinstance(value, str) and key not in os.environ:
            os.environ[key] = value
except Exception:
    pass

from utils.exporter import (
    format_chat_history,
    generate_full_report_pdf,
    generate_section_pdf,
    generate_txt_export,
)


# 3. Cache heavy local models (lazy-imported so the UI opens instantly)
@st.cache_resource(show_spinner=False)
def warm_embeddings():
    from core.vector import get_embedings
    return get_embedings()


@st.cache_resource(show_spinner=False)
def warm_whisper():
    from core.transcriber import load_model
    return load_model()


# 4. Premium Dark AI SaaS CSS
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 15% 15%, rgba(139, 92, 246, 0.14), transparent 35%),
                radial-gradient(circle at 85% 20%, rgba(6, 182, 212, 0.12), transparent 35%),
                radial-gradient(circle at 50% 90%, rgba(59, 130, 246, 0.10), transparent 40%),
                #070B14;
            color: #F8FAFC;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1120 0%, #070B14 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }

        .glass-card {
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
            transition: transform 0.2s ease, border-color 0.2s ease;
            margin-bottom: 1rem;
        }
        .glass-card:hover {
            border-color: rgba(139, 92, 246, 0.45);
            transform: translateY(-2px);
        }

        .stat-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            text-align: left;
            transition: all 0.2s ease;
        }
        .stat-card:hover {
            border-color: rgba(6, 182, 212, 0.5);
            box-shadow: 0 0 20px rgba(6, 182, 212, 0.12);
        }
        .stat-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }
        .stat-value {
            font-size: 1.55rem;
            font-weight: 700;
            background: linear-gradient(90deg, #F8FAFC, #93C5FD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-box {
            position: relative;
            padding: 2.2rem 2rem;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(139, 92, 246, 0.25);
            overflow: hidden;
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2.6rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 0.6rem;
            background: linear-gradient(90deg, #FFFFFF 0%, #A78BFA 50%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            font-size: 1.05rem;
            color: #CBD5E1;
            max-width: 680px;
            line-height: 1.6;
        }

        .floating-icon {
            position: absolute;
            font-size: 2.2rem;
            opacity: 0.14;
            pointer-events: none;
            animation: floatY 6s ease-in-out infinite;
        }
        .fi-1 { top: 18px; right: 42px; animation-delay: 0s; }
        .fi-2 { bottom: 20px; right: 120px; animation-delay: 2s; font-size: 1.8rem; }
        .fi-3 { top: 55%; right: 24px; animation-delay: 4s; font-size: 1.5rem; }

        @keyframes floatY {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-10px); }
        }

        .accent-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-left: 4px solid #8B5CF6;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            color: #E2E8F0;
            line-height: 1.55;
        }
        .accent-card.cyan {
            border-left-color: #06B6D4;
        }

        .transcript-box {
            max-height: 460px;
            overflow-y: auto;
            background: rgba(7, 11, 20, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.4rem;
            line-height: 1.75;
            color: #E2E8F0;
            font-size: 0.96rem;
            white-space: pre-wrap;
        }

        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #7C3AED 0%, #3B82F6 100%);
            border: none;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 12px;
            padding: 0.65rem 1.4rem;
            transition: all 0.2s ease;
            box-shadow: 0 4px 18px rgba(124, 58, 237, 0.35);
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 24px rgba(59, 130, 246, 0.45);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.55);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.12);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 8px 14px;
            color: #94A3B8;
            font-weight: 500;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(139, 92, 246, 0.28), rgba(59, 130, 246, 0.28));
            color: #FFFFFF !important;
            border: 1px solid rgba(139, 92, 246, 0.45);
        }

        .brand-box {
            padding: 0.9rem 1rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.18), rgba(6, 182, 212, 0.12));
            border: 1px solid rgba(139, 92, 246, 0.3);
            margin-bottom: 1.2rem;
        }
        .brand-name {
            font-size: 1.15rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .brand-tag {
            font-size: 0.75rem;
            color: #94A3B8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# 5. Helper Utilities
def init_session_state():
    defaults = {
        "page": "New Analysis",
        "history": {},
        "current_video_id": None,
        "pending_question": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def format_duration(seconds: float) -> str:
    if not seconds or seconds <= 0:
        return "N/A"
    total_sec = int(seconds)
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


def parse_list_items(raw_text: str) -> list[str]:
    if not raw_text:
        return []
    lowered = raw_text.strip().lower()
    if any(
        phrase in lowered
        for phrase in [
            "no action items found",
            "no key decisions found",
            "no open questions found",
        ]
    ):
        return []

    lines = raw_text.strip().splitlines()
    items = []
    current = []
    pattern = re.compile(r"^\s*(\d+[\.\)]|[-*•])\s+")

    for line in lines:
        if pattern.match(line):
            if current:
                items.append("\n".join(current).strip())
            current = [pattern.sub("", line).strip()]
        elif line.strip():
            if current:
                current.append(line.strip())
            else:
                current = [line.strip()]

    if current:
        items.append("\n".join(current).strip())

    return [item for item in items if item]


def is_valid_youtube_url(url: str) -> bool:
    pattern = re.compile(
        r"^(https?://)?(www\.)?(youtube\.com|youtu\.be)/.+$", re.IGNORECASE
    )
    return bool(pattern.match(url.strip()))


def safe_remove(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# 6. Real 9-Stage Processing Pipeline (Lazy-imports backend modules here)
def run_analysis_pipeline(
    source_type: str,
    youtube_url: str | None,
    uploaded_file,
    language: str,
):
    temp_files_to_clean = []
    wav_path = None
    chunks = []
    duration_seconds = None
    source_label = ""

    progress_bar = st.progress(0, text="Starting pipeline...")
    status_box = st.status("Initializing AI Video Agent...", expanded=True)

    try:
        # Stage 1: Validate source & credentials
        status_box.write("1/9 — Validating video source and API configuration...")
        if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError(
                "Google Gemini API key not found. Add GOOGLE_API_KEY to your .env file or Streamlit Secrets."
            )

        if source_type == "YouTube URL":
            if not youtube_url or not is_valid_youtube_url(youtube_url):
                raise ValueError("Please enter a valid YouTube URL.")
            source_label = youtube_url.strip()
        else:
            if uploaded_file is None:
                raise ValueError("Please upload a video or audio file.")
            source_label = uploaded_file.name

        # Lazy import backend modules only when analysis starts
        from pydub import AudioSegment
        from utils.audio_processing import (
            download_youtube_audio,
            convert_to_wav,
            chunk_audio,
        )
        from core.transcriber import transcribe_all
        from core.summarize import generate_title, summarize
        from core.extractor import (
            extract_action_items,
            extract_key_decisions,
            extract_questions,
        )
        from core.ragengine import build_rag_chain

        progress_bar.progress(10, text="Stage 1/9 complete")

        # Stage 2 & 3: Download/Read and Convert to 16kHz Mono WAV
        if source_type == "YouTube URL":
            status_box.write("2/9 — Downloading audio from YouTube via yt-dlp...")
            raw_wav = download_youtube_audio(source_label)
            temp_files_to_clean.append(raw_wav)
            progress_bar.progress(22, text="Stage 2/9 complete")

            status_box.write("3/9 — Converting audio to mono 16 kHz WAV...")
            wav_path = convert_to_wav(raw_wav)
            temp_files_to_clean.append(wav_path)
        else:
            status_box.write("2/9 — Reading uploaded media file...")
            suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                local_input_path = tmp.name
            temp_files_to_clean.append(local_input_path)
            progress_bar.progress(22, text="Stage 2/9 complete")

            status_box.write("3/9 — Converting audio to mono 16 kHz WAV...")
            wav_path = convert_to_wav(local_input_path)
            temp_files_to_clean.append(wav_path)

        try:
            audio_seg = AudioSegment.from_wav(wav_path)
            duration_seconds = len(audio_seg) / 1000.0
        except Exception:
            duration_seconds = None

        progress_bar.progress(33, text="Stage 3/9 complete")

        # Stage 4: Split audio into chunks
        status_box.write("4/9 — Splitting audio into manageable chunks...")
        chunks = chunk_audio(wav_path)
        temp_files_to_clean.extend(chunks)
        status_box.write(f"   ↳ Created {len(chunks)} audio chunk(s).")
        progress_bar.progress(44, text="Stage 4/9 complete")

        # Stage 5: Transcribe audio (Hindi & Hinglish -> Sarvam AI with Whisper fallback)
        use_sarvam = language.lower() in ("hindi", "hinglish")
        engine_label = (
            "Sarvam AI (with Whisper fallback)"
            if use_sarvam
            else "Local OpenAI Whisper"
        )
        status_box.write(f"5/9 — Transcribing audio using {engine_label}...")
        if not use_sarvam:
            warm_whisper()
        transcript = transcribe_all(chunks, language=language.lower())
        if not transcript or not transcript.strip():
            raise RuntimeError("Transcription returned empty text. Please check the audio quality.")
        progress_bar.progress(62, text="Stage 5/9 complete")

        # Stage 6: Generate Title & Summary
        status_box.write("6/9 — Generating video title and structured AI summary...")
        title = generate_title(transcript).strip().strip('"')
        summary = summarize(transcript)
        progress_bar.progress(74, text="Stage 6/9 complete")

        # Stage 7: Extract Action Items, Key Decisions, Open Questions
        status_box.write("7/9 — Extracting action items, key decisions, and open questions...")
        action_items = extract_action_items(transcript)
        key_decisions = extract_key_decisions(transcript)
        open_questions = extract_questions(transcript)
        progress_bar.progress(85, text="Stage 7/9 complete")

        # Stage 8: Build isolated ChromaDB vector database & language-aware RAG chain
        status_box.write("8/9 — Building ChromaDB vector database for this video...")
        warm_embeddings()
        video_id = f"video_{uuid.uuid4().hex[:10]}"
        rag_chain = build_rag_chain(
            transcript,
            collection_name=video_id,
            language=language.lower(),
        )
        progress_bar.progress(94, text="Stage 8/9 complete")

        # Stage 9: Prepare AI Chat & save to session state
        status_box.write("9/9 — Preparing AI Chat workspace...")
        parsed_actions = parse_list_items(action_items)
        parsed_decisions = parse_list_items(key_decisions)
        parsed_questions = parse_list_items(open_questions)

        record = {
            "id": video_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "result": {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": key_decisions,
                "open_questions": open_questions,
                "rag_chain": rag_chain,
            },
            "metadata": {
                "source": source_label,
                "source_type": source_type,
                "language": language,
                "duration_seconds": duration_seconds,
                "duration_str": format_duration(duration_seconds) if duration_seconds else None,
                "word_count": len(transcript.split()),
                "chunk_count": len(chunks),
                "action_count": len(parsed_actions),
                "decision_count": len(parsed_decisions),
                "question_count": len(parsed_questions),
            },
            "parsed": {
                "actions": parsed_actions,
                "decisions": parsed_decisions,
                "questions": parsed_questions,
            },
            "action_states": {i: False for i in range(len(parsed_actions))},
            "chat_history": [],
        }

        st.session_state.history[video_id] = record
        st.session_state.current_video_id = video_id
        st.session_state.page = "Dashboard"

        progress_bar.progress(100, text="Analysis complete!")
        status_box.update(label="Analysis complete! Opening Dashboard...", state="complete")
        st.toast("Video analyzed successfully!", icon="✨")
        st.rerun()

    except Exception as e:
        status_box.update(label="Analysis failed", state="error")
        st.error(f"Could not complete analysis: {e}")
    finally:
        for path in temp_files_to_clean:
            safe_remove(path)


# 7. Sidebar Navigation
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-name">🎬 AI Video Agent</div>
                <div class="brand-tag">Video Intelligence & RAG Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = [
            "New Analysis",
            "Dashboard",
            "Video History",
            "Settings",
            "About Project",
        ]
        icons = {
            "New Analysis": "✨",
            "Dashboard": "📊",
            "Video History": "🗂️",
            "Settings": "⚙️",
            "About Project": "ℹ️",
        }

        for option in nav_options:
            is_active = st.session_state.page == option
            btn_type = "primary" if is_active else "secondary"
            if st.button(
                f"{icons[option]}  {option}",
                key=f"nav_{option}",
                use_container_width=True,
                type=btn_type,
            ):
                st.session_state.page = option
                st.rerun()

        st.divider()

        vid = st.session_state.current_video_id
        if vid and vid in st.session_state.history:
            active_title = st.session_state.history[vid]["result"]["title"]
            st.caption("ACTIVE VIDEO")
            st.markdown(f"**{active_title}**")
            st.caption(
                f"Language: {st.session_state.history[vid]['metadata']['language']}"
            )
        else:
            st.caption("No active video yet.")


# 8. Page: New Analysis
def render_new_analysis():
    st.markdown(
        """
        <div class="hero-box">
            <div class="floating-icon fi-1">✨</div>
            <div class="floating-icon fi-2">🧠</div>
            <div class="floating-icon fi-3">🎙️</div>
            <div class="hero-title">Turn Videos into Knowledge.</div>
            <div class="hero-subtitle">
                Paste a YouTube link or upload any video/audio file. AI Video Agent transcribes,
                summarizes, extracts action items &amp; decisions, and builds a private RAG assistant
                grounded strictly in your video.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_main, col_side = st.columns([2.2, 1], gap="large")

    with col_main:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        source_type = st.radio(
            "Choose Video Source",
            ["YouTube URL", "Upload Local Video / Audio"],
            horizontal=True,
        )

        youtube_url = None
        uploaded_file = None

        if source_type == "YouTube URL":
            youtube_url = st.text_input(
                "YouTube Video URL",
                placeholder="https://www.youtube.com/watch?v=...",
                help="Paste any public YouTube video link.",
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload Video or Audio File",
                type=["mp4", "mkv", "mov", "avi", "mp3", "wav", "m4a", "webm"],
                help="Supports common video and audio formats. Converted locally to 16 kHz mono WAV.",
            )

        language = st.selectbox(
            "Transcription Language",
            ["English", "Hindi", "Hinglish"],
            index=0,
            help="English uses local Whisper. Hindi & Hinglish use Sarvam AI with automatic Whisper fallback.",
        )

        if language in ("Hindi", "Hinglish"):
            st.caption(
                "💡 Uses Sarvam AI free-tier credits (billed per second). Automatically falls back to local Whisper if credits run out or rate limits hit."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        analyze_clicked = st.button(
            "🚀 Analyze Video",
            type="primary",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if analyze_clicked:
            run_analysis_pipeline(source_type, youtube_url, uploaded_file, language)

    with col_side:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0; color:#F8FAFC;">⚡ What You Get</h4>
                <ul style="color:#CBD5E1; line-height:1.8; padding-left:1.1rem; font-size:0.92rem;">
                    <li><strong>Full Transcript</strong> with TXT &amp; PDF export</li>
                    <li><strong>Structured AI Summary</strong> via Gemini</li>
                    <li><strong>Interactive Action Items</strong> checklist</li>
                    <li><strong>Key Decisions</strong> &amp; <strong>Open Questions</strong></li>
                    <li><strong>Grounded RAG Chat</strong> over your video</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# 9. Page: 7-Tab Results Dashboard
def render_dashboard():
    vid = st.session_state.current_video_id
    if not vid or vid not in st.session_state.history:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:3rem 2rem;">
                <div style="font-size:2.5rem; margin-bottom:0.5rem;">📭</div>
                <h3 style="margin-bottom:0.4rem;">No Video Analyzed Yet</h3>
                <p style="color:#94A3B8; max-width:460px; margin:0 auto 1.2rem auto;">
                    Head over to <strong>New Analysis</strong> to paste a YouTube URL or upload a local video file.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("✨ Start New Analysis", type="primary"):
            st.session_state.page = "New Analysis"
            st.rerun()
        return

    record = st.session_state.history[vid]
    res = record["result"]
    meta = record["metadata"]
    parsed = record["parsed"]

    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.markdown(f"## {res['title']}")
        st.caption(
            f"Source: {meta['source']}  •  Language: {meta['language']}  •  Analyzed: {record['created_at']}"
        )
    with h_col2:
        full_pdf = generate_full_report_pdf(res, meta, record["chat_history"])
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", res["title"])[:40] or "video_report"
        st.download_button(
            "📄 Full Report (PDF)",
            data=full_pdf,
            file_name=f"{safe_slug}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )

    tabs = st.tabs(
        [
            "📌 Overview",
            "📝 Transcript",
            "✨ AI Summary",
            "✅ Action Items",
            "🔑 Key Decisions",
            "❓ Open Questions",
            "💬 AI Chat",
        ]
    )

    with tabs[0]:
        stats = [
            ("Words", f"{meta['word_count']:,}"),
            ("Audio Chunks", str(meta["chunk_count"])),
            ("Action Items", str(meta["action_count"])),
            ("Key Decisions", str(meta["decision_count"])),
            ("Open Questions", str(meta["question_count"])),
            ("Language", meta["language"]),
        ]
        if meta.get("duration_str"):
            stats.insert(0, ("Duration", meta["duration_str"]))

        cols = st.columns(min(len(stats), 4))
        for idx, (label, val) in enumerate(stats):
            with cols[idx % len(cols)]:
                st.markdown(
                    f"""
                    <div class="stat-card" style="margin-bottom:0.8rem;">
                        <div class="stat-label">{label}</div>
                        <div class="stat-value">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Executive Summary")
        st.markdown(res["summary"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            txt_data = generate_txt_export(res["title"], "Transcript", res["transcript"])
            st.download_button(
                "⬇️ Download TXT",
                data=txt_data,
                file_name=f"{safe_slug}_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c2:
            pdf_data = generate_section_pdf(
                "Full Transcript", res["transcript"], res["title"], meta["language"]
            )
            st.download_button(
                "⬇️ Download PDF",
                data=pdf_data,
                file_name=f"{safe_slug}_transcript.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        st.markdown(
            f'<div class="transcript-box">{res["transcript"]}</div>',
            unsafe_allow_html=True,
        )

        with st.expander("📋 Copy-Ready Transcript Block"):
            st.code(res["transcript"], language=None)

    with tabs[2]:
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            st.download_button(
                "⬇️ Summary (TXT)",
                data=generate_txt_export(res["title"], "AI Summary", res["summary"]),
                file_name=f"{safe_slug}_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "⬇️ Summary (PDF)",
                data=generate_section_pdf(
                    "AI Summary", res["summary"], res["title"], meta["language"]
                ),
                file_name=f"{safe_slug}_summary.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(res["summary"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[3]:
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            st.download_button(
                "⬇️ Action Items (TXT)",
                data=generate_txt_export(res["title"], "Action Items", res["action_items"]),
                file_name=f"{safe_slug}_action_items.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "⬇️ Action Items (PDF)",
                data=generate_section_pdf(
                    "Action Items", res["action_items"], res["title"], meta["language"]
                ),
                file_name=f"{safe_slug}_action_items.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        actions = parsed["actions"]
        if not actions:
            st.info("No action items were detected in this video.")
        else:
            completed = sum(1 for v in record["action_states"].values() if v)
            st.caption(f"Completed {completed} of {len(actions)} tasks")
            for idx, item in enumerate(actions):
                checked = st.checkbox(
                    item,
                    value=record["action_states"].get(idx, False),
                    key=f"action_{vid}_{idx}",
                )
                record["action_states"][idx] = checked

    with tabs[4]:
        decisions = parsed["decisions"]
        if not decisions:
            st.info("No key decisions were detected in this video.")
        else:
            for idx, dec in enumerate(decisions, start=1):
                st.markdown(
                    f'<div class="accent-card"><strong>Decision {idx}:</strong> {dec}</div>',
                    unsafe_allow_html=True,
                )

    with tabs[5]:
        questions = parsed["questions"]
        if not questions:
            st.info("No open questions were detected in this video.")
        else:
            for idx, q in enumerate(questions, start=1):
                st.markdown(
                    f'<div class="accent-card cyan"><strong>Q{idx}:</strong> {q}</div>',
                    unsafe_allow_html=True,
                )
            with st.expander("📋 Copy All Open Questions"):
                st.code(res["open_questions"], language=None)

    with tabs[6]:
        from core.ragengine import ask_question

        chat_top1, chat_top2 = st.columns([4, 1])
        with chat_top1:
            st.caption(
                "Answers are grounded strictly in this video's transcript via your ChromaDB RAG chain."
            )
        with chat_top2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                record["chat_history"] = []
                st.rerun()

        if record["chat_history"]:
            chat_text = format_chat_history(record["chat_history"])
            dl1, dl2, _ = st.columns([1, 1, 2])
            with dl1:
                st.download_button(
                    "⬇️ Chat Q&A (TXT)",
                    data=generate_txt_export(res["title"], "AI Chat Q&A", chat_text),
                    file_name=f"{safe_slug}_chat_qa.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "⬇️ Chat Q&A (PDF)",
                    data=generate_section_pdf(
                        "AI Chat Q&A (RAG)", chat_text, res["title"], meta["language"]
                    ),
                    file_name=f"{safe_slug}_chat_qa.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        starters = [
            "What is this video about?",
            "Explain the main concepts.",
            "What are the key takeaways?",
            "What action items were discussed?",
            "Explain a topic with an example.",
        ]
        st.caption("Suggested questions:")
        s_cols = st.columns(len(starters))
        for i, q_text in enumerate(starters):
            if s_cols[i].button(q_text, key=f"starter_{vid}_{i}", use_container_width=True):
                st.session_state.pending_question = q_text

        for msg in record["chat_history"]:
            avatar = "🧑" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("Ask anything about this video...")
        active_question = user_prompt or st.session_state.pending_question
        if st.session_state.pending_question:
            st.session_state.pending_question = None

        if active_question:
            record["chat_history"].append({"role": "user", "content": active_question})
            with st.chat_message("user", avatar="🧑"):
                st.markdown(active_question)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Searching transcript and generating answer..."):
                    try:
                        answer = ask_question(res["rag_chain"], active_question)
                    except Exception as e:
                        answer = f"Error generating answer: {e}"
                st.markdown(answer)

            record["chat_history"].append({"role": "assistant", "content": answer})
            st.rerun()


# 10. Page: Video History
def render_history():
    st.markdown("## 🗂️ Video History")
    st.caption("Videos analyzed during this session. Click any item to reopen its isolated dashboard and RAG chat.")

    if not st.session_state.history:
        st.info("No videos in history yet. Analyze a video to see it here.")
        return

    for vid, rec in reversed(list(st.session_state.history.items())):
        meta = rec["metadata"]
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div style="font-size:1.1rem; font-weight:700; color:#F8FAFC;">{rec['result']['title']}</div>
                    <div style="font-size:0.85rem; color:#94A3B8; margin-top:0.25rem;">
                        {meta['source']} • {meta['language']} • {meta['word_count']:,} words • {rec['created_at']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Open Dashboard", key=f"open_{vid}", use_container_width=True, type="primary"):
                st.session_state.current_video_id = vid
                st.session_state.page = "Dashboard"
                st.rerun()


# 11. Page: Settings
def render_settings():
    st.markdown("## ⚙️ Settings & Environment Status")
    st.caption("Read-only system diagnostics. API keys are loaded from `.env` or Streamlit Secrets and are never exposed here.")

    gemini_ok = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    sarvam_ok = bool(os.getenv("SARVAM_API_KEY"))
    whisper_model = os.getenv("WHISPER_MODEL", "base")
    ffmpeg_ok = bool(shutil.which("ffmpeg") or os.path.exists(os.path.expanduser("~/bin/ffmpeg")))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("API Credentials")
        st.write(f"**Google Gemini API:** {'✅ Configured' if gemini_ok else '❌ Missing'}")
        st.write(f"**Sarvam AI (Hindi / Hinglish):** {'✅ Configured' if sarvam_ok else '⚠️ Not set (Whisper fallback active)'}")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Local Runtime")
        st.write(f"**Whisper Model:** `{whisper_model}`")
        st.write(f"**FFmpeg Binary:** {'✅ Detected' if ffmpeg_ok else '❌ Not found in PATH'}")
        st.markdown("</div>", unsafe_allow_html=True)


# 12. Page: About Project
def render_about():
    st.markdown("## ℹ️ About AI Video Agent")
    st.markdown(
        """
        <div class="glass-card">
            <p style="color:#CBD5E1; line-height:1.7;">
                <strong>AI Video Agent</strong> converts YouTube videos and local media files into searchable,
                structured knowledge. It combines local &amp; cloud speech-to-text, Google Gemini summarization
                and extraction, Hugging Face embeddings, and ChromaDB retrieval-augmented generation (RAG).
            </p>
            <h4 style="color:#F8FAFC; margin-top:1rem;">Pipeline Flow</h4>
            <p style="color:#93C5FD; font-weight:600;">
                Upload / URL → Audio Extraction (yt-dlp &amp; FFmpeg) → 10-Min Chunking → Transcription (Whisper / Sarvam AI)
                → Gemini Summary &amp; Extraction → ChromaDB Vector Store → Grounded RAG Chat → PDF / TXT Export
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# 13. App Entrypoint
def main():
    inject_custom_css()
    init_session_state()
    render_sidebar()

    page = st.session_state.page
    if page == "New Analysis":
        render_new_analysis()
    elif page == "Dashboard":
        render_dashboard()
    elif page == "Video History":
        render_history()
    elif page == "Settings":
        render_settings()
    elif page == "About Project":
        render_about()


if __name__ == "__main__":
    main()