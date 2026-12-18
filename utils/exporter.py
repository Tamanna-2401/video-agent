from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
)


def _safe_text(text: str) -> str:
    """Escape XML special characters and preserve line breaks for ReportLab."""
    if not text:
        return "Not available."
    cleaned = escape(str(text).strip())
    return cleaned.replace("\n", "<br/>")


def format_chat_history(chat_history: list | None) -> str:
    """Convert session chat_history messages into a readable Q&A string."""
    if not chat_history:
        return ""

    blocks = []
    q_num = 0
    for msg in chat_history:
        role = msg.get("role", "")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            q_num += 1
            blocks.append(f"Q{q_num}: {content}")
        else:
            blocks.append(f"AI: {content}")
    return "\n\n".join(blocks)


def _build_pdf_document(
    doc_title: str,
    video_title: str,
    metadata_lines: list[str],
    sections: list[tuple[str, str]],
) -> bytes:
    """Build a styled PDF report in memory and return raw bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=doc_title,
    )

    styles = getSampleStyleSheet()

    brand_style = ParagraphStyle(
        "BrandHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        textColor=colors.HexColor("#6366F1"),
        spaceAfter=4,
    )

    title_style = ParagraphStyle(
        "VideoTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=8,
    )

    meta_style = ParagraphStyle(
        "MetaInfo",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=2,
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=14,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "BodyContent",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#334155"),
        spaceAfter=8,
    )

    story = []
    story.append(Paragraph("AI VIDEO AGENT — INTELLIGENCE REPORT", brand_style))
    story.append(Paragraph(_safe_text(video_title or "Untitled Video"), title_style))

    for line in metadata_lines:
        story.append(Paragraph(_safe_text(line), meta_style))

    story.append(Spacer(1, 8))
    story.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.HexColor("#CBD5E1"),
            spaceAfter=10,
        )
    )

    for heading, content in sections:
        story.append(Paragraph(_safe_text(heading), section_style))
        paragraphs = str(content or "Not available.").split("\n\n")
        for para in paragraphs:
            if para.strip():
                story.append(Paragraph(_safe_text(para), body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def generate_full_report_pdf(
    result: dict,
    metadata: dict,
    chat_history: list | None = None,
) -> bytes:
    """Generate a complete branded PDF report including RAG Q&A history."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta_lines = [
        f"Source: {metadata.get('source', 'N/A')}",
        f"Language: {metadata.get('language', 'English').title()} | Generated: {generated_at}",
    ]
    if metadata.get("duration_str"):
        meta_lines.append(
            f"Duration: {metadata['duration_str']} | Words: {metadata.get('word_count', 0):,}"
        )

    sections = [
        ("AI Summary", result.get("summary", "")),
        ("Action Items", result.get("action_items", "")),
        ("Key Decisions", result.get("key_decisions", "")),
        ("Open Questions", result.get("open_questions", "")),
    ]

    formatted_chat = format_chat_history(chat_history)
    if formatted_chat:
        sections.append(("AI Chat Q&A (RAG)", formatted_chat))

    sections.append(("Full Transcript", result.get("transcript", "")))

    return _build_pdf_document(
        doc_title=f"AI Video Agent - {result.get('title', 'Report')}",
        video_title=result.get("title", "Video Analysis Report"),
        metadata_lines=meta_lines,
        sections=sections,
    )


def generate_section_pdf(
    section_name: str,
    content: str,
    video_title: str,
    language: str = "English",
) -> bytes:
    """Generate a clean PDF for a single section (Transcript, Summary, Action Items, or Chat)."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta_lines = [
        f"Section: {section_name} | Language: {language.title()} | Generated: {generated_at}"
    ]
    return _build_pdf_document(
        doc_title=f"{section_name} - {video_title}",
        video_title=video_title,
        metadata_lines=meta_lines,
        sections=[(section_name, content)],
    )


def generate_txt_export(title: str, section_name: str, content: str) -> str:
    """Format a clean plain-text export for TXT downloads."""
    header = (
        f"AI VIDEO AGENT — {section_name.upper()}\n"
        f"Title: {title}\n"
        f"{'=' * 60}\n\n"
    )
    return header + (content or "Not available.")