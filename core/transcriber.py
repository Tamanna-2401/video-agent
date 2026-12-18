import os
import requests
import whisper
from pydub import AudioSegment
from dotenv import load_dotenv

load_dotenv()

# Sarvam accepts audio pieces of up to 30 seconds.
SARVAM_PIECE_SECONDS = 25

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")

_model = None


def load_model():
    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")

    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()

    print("Using local Whisper for transcription...")
    result = model.transcribe(chunk_path, task="transcribe")

    return result["text"]


def _send_to_sarvam(piece_path: str, language: str = "hinglish") -> str:
    """Send one audio piece to Sarvam STT (codemix for Hinglish, transcribe for Hindi)."""
    api_key = os.getenv("SARVAM_API_KEY") or SARVAM_API_KEY
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set.")

    headers = {"api-subscription-key": api_key}
    mode = "codemix" if language.lower() == "hinglish" else "transcribe"

    with open(piece_path, "rb") as f:
        files = {
            "file": (os.path.basename(piece_path), f, "audio/wav")
        }

        data = {
            "model": SARVAM_MODEL,
            "mode": mode,
            "with_diarization": "false",
        }

        response = requests.post(
            SARVAM_STT_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\nSarvam returned HTTP {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str, language: str = "hinglish") -> str:
    """
    Split audio into 25-second pieces,
    send them to Sarvam and combine transcripts.
    """
    api_key = os.getenv("SARVAM_API_KEY") or SARVAM_API_KEY
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set.")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"

        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ({language}) ...")
            full_text += _send_to_sarvam(piece_path, language=language) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route transcription to Sarvam or Whisper.

    English          → Whisper
    Hindi / Hinglish → Sarvam, with automatic Whisper fallback.
    """
    if language.lower() in ("hindi", "hinglish"):
        try:
            print(f"Trying Sarvam AI ({language})...")
            return transcribe_chunk_sarvam(chunk_path, language=language)
        except (requests.RequestException, RuntimeError, ValueError) as e:
            print("\n⚠️ Sarvam transcription failed.")
            print(f"Reason: {e}")
            print("Switching to local Whisper automatically...\n")
            return transcribe_chunk_whisper(chunk_path)

    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = ""

    engine = (
        "Sarvam AI (with Whisper fallback)"
        if language.lower() in ("hindi", "hinglish")
        else "Whisper"
    )

    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"\nTranscribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("\nTranscription complete.")
    return full_transcript.strip()