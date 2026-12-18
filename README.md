# AI Video Agent

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **Streamlit** that extracts, transcribes, summarizes, and enables interactive Q&A over YouTube videos and local media files—with native support for **English, Hindi, and Hinglish**.

## Key Features
- **Multi-Source Input:** Analyze any YouTube URL or upload local `.mp4`, `.mp3`, `.wav`, or `.m4a` files.
- **Multilingual & Code-Mixed Transcription:** Uses **OpenAI Whisper** for English/Hindi and **Sarvam AI (`saaras:v4`)** for accurate Hinglish transcription with automatic fallback.
- **Structured AI Analysis:** Generates video overviews, key summaries, action items, decisions, and starter questions using **Google Gemini**.
- **Grounded RAG Chat:** Ask follow-up questions in English, Hindi, or Hinglish powered by **ChromaDB** and **LangChain** (`k=8` retrieval), with isolated vector collections per video.
- **Exportable Reports:** Download full reports, transcripts, summaries, and action items as **PDF** (via ReportLab) or **TXT**.

## Tech Stack
- **Frontend:** Streamlit
- **Audio & Video Processing:** `yt-dlp`, FFmpeg
- **Speech-to-Text:** OpenAI Whisper, Sarvam AI
- **LLM & RAG:** Google Gemini, LangChain, ChromaDB
- **Export:** ReportLab

## Project Structure
```text
video-agent/
├── app.py                # Main Streamlit application
├── core/                 # Extraction, transcription, vector store, summarization & RAG engine
├── utils/                # Audio processing & PDF/TXT export utilities
├── requirements.txt      # Python dependencies
└── .gitignore            # Excludes .env, virtual environments, and local vector DBs
