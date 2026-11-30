"""Token analysis and optimization for uploaded photos, videos, audio, code, and documents."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from app.optimizer.compressor import compress
from app.optimizer.tokens import count_tokens

_TEXT_EXTS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".csv",
        ".log",
        ".yaml",
        ".yml",
        ".html",
        ".htm",
        ".xml",
        ".sql",
        ".css",
        ".env",
        ".ini",
        ".toml",
    }
)
_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})
_AUDIO_EXTS: frozenset[str] = frozenset({".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac"})
_DOC_EXTS: frozenset[str] = frozenset({".pdf", ".docx", ".doc", ".pptx", ".xlsx"})


@dataclass(frozen=True)
class AttachmentAnalysis:
    """Token estimate, optimized size, and actionable tip for a single uploaded file."""

    filename: str
    category: str
    size_bytes: int
    tokens_before: int
    tokens_after: int
    saving_pct: float
    detail: str
    tip: str
    optimized_preview: str | None = None


def _parse_image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Extract (width, height) from PNG, GIF, or JPEG headers using stdlib only."""
    try:
        if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", data[16:24])
            return (w, h) if w > 0 and h > 0 else None

        if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", data[6:10])
            return (w, h) if w > 0 and h > 0 else None

        if len(data) >= 4 and data[:2] == b"\xff\xd8":
            idx = 2
            while idx + 4 < len(data):
                if data[idx] != 0xFF:
                    break
                marker = data[idx + 1]
                idx += 2
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                    continue
                if idx + 2 > len(data):
                    break
                seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
                    if idx + 7 <= len(data):
                        h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                        return (w, h) if w > 0 and h > 0 else None
                    break
                if seg_len < 2:
                    break
                idx += seg_len
    except struct.error:
        return None
    return None


def _estimate_vision_tokens(width: int, height: int) -> int:
    """Estimate high-detail vision token usage using standard 512px tile scaling."""
    w, h = float(width), float(height)
    if max(w, h) > 2048:
        scale = 2048.0 / max(w, h)
        w, h = w * scale, h * scale
    if min(w, h) > 768:
        scale = 768.0 / min(w, h)
        w, h = w * scale, h * scale
    tiles = max(1, math.ceil(w / 512.0) * math.ceil(h / 512.0))
    return 85 + 170 * tiles


def _compress_text_file(text: str, ext: str) -> tuple[str, str]:
    """Compress text, JSON, markup, CSV, or code/log files cleanly without dropping logic."""
    if ext == ".json":
        try:
            parsed = json.loads(text)
            minified = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
            return minified, "Minified JSON whitespace and indentation"
        except json.JSONDecodeError:
            pass

    if ext in {".txt", ".md", ".markdown"}:
        res = compress(text)
        return res.compressed_text, "Removed filler phrases, duplicate sentences, and extra spaces"

    if ext in {".html", ".htm", ".xml"}:
        stripped = re.sub(r"<!--[\s\S]*?-->", "", text)
        stripped = re.sub(r">\s+<", "><", stripped)
        stripped = re.sub(r"[ \t]+", " ", stripped).strip()
        return stripped, "Stripped HTML/XML comments and collapsed inter-tag whitespace"

    if ext == ".csv":
        csv_lines = [
            re.sub(r"[ \t]*,[ \t]*", ",", line.strip())
            for line in text.splitlines()
            if line.strip()
        ]
        return "\n".join(csv_lines), "Trimmed CSV column padding and blank rows"

    lines = [line.rstrip() for line in text.splitlines()]
    deduped: list[str] = []
    blank_run = 0
    prev_line: str | None = None
    hash_comment_exts = {".py", ".yaml", ".yml", ".toml", ".ini", ".env"}
    slash_comment_exts = {".js", ".ts", ".tsx", ".jsx", ".css"}
    for line in lines:
        s = line.strip()
        if not s:
            blank_run += 1
            if blank_run <= 1:
                deduped.append("")
            continue
        if ext in hash_comment_exts and s.startswith("#") and not s.startswith("#!"):
            continue
        if ext in slash_comment_exts and s.startswith("//"):
            continue
        blank_run = 0
        if ext == ".log" and line == prev_line:
            continue
        prev_line = line
        deduped.append(line)

    compressed = "\n".join(deduped).strip()
    return compressed, "Removed standalone comments, trailing spaces, extra blank lines, and log duplicates"


def _saving_pct(before: int, after: int) -> float:
    if before <= 0:
        return 0.0
    return round(((before - after) / before) * 100.0, 1)


def analyze_attachment(
    filename: str,
    content: bytes,
    content_type: str = "",
    encoding_name: str = "cl100k_base",
    width: int | None = None,
    height: int | None = None,
    duration_seconds: float | None = None,
) -> AttachmentAnalysis:
    """Analyze and estimate token savings for an uploaded photo, video, audio, or text file."""
    ext = Path(filename).suffix.lower()
    size_bytes = len(content)
    mime = content_type.lower()

    # 1. Text / Code / Structured Data
    if ext in _TEXT_EXTS or mime.startswith("text/") or mime == "application/json":
        decoded = content.decode("utf-8", errors="replace")
        tokens_before = count_tokens(decoded, encoding_name=encoding_name)
        optimized_text, tip = _compress_text_file(decoded, ext)
        tokens_after = count_tokens(optimized_text, encoding_name=encoding_name)
        preview = optimized_text[:600] + ("..." if len(optimized_text) > 600 else "")
        return AttachmentAnalysis(
            filename=filename,
            category="text",
            size_bytes=size_bytes,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=_saving_pct(tokens_before, tokens_after),
            detail=f"{len(decoded.splitlines())} lines · {size_bytes} bytes",
            tip=tip,
            optimized_preview=preview,
        )

    # 2. Photos / Images
    if ext in _IMAGE_EXTS or mime.startswith("image/"):
        dims = (width, height) if (width and height) else _parse_image_dimensions(content)
        if dims is not None:
            w, h = dims
            tokens_before = _estimate_vision_tokens(w, h)
            detail = f"{w}x{h}px · {size_bytes // 1024 or 1} KB"
        else:
            tokens_before = 765
            detail = f"Image · {size_bytes // 1024 or 1} KB"
        tokens_after = 85  # Low-detail vision mode / 512px thumbnail mode
        return AttachmentAnalysis(
            filename=filename,
            category="image",
            size_bytes=size_bytes,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=_saving_pct(tokens_before, tokens_after),
            detail=detail,
            tip="Use low-detail mode or resize below 512px when fine text OCR is not needed.",
        )

    # 3. Videos
    if ext in _VIDEO_EXTS or mime.startswith("video/"):
        est_duration = (
            float(duration_seconds)
            if duration_seconds and duration_seconds > 0
            else max(2.0, round(size_bytes / 750_000.0, 1))
        )
        tokens_before = max(295, round(est_duration * 295))
        tokens_after = max(75, round(est_duration * 75))
        return AttachmentAnalysis(
            filename=filename,
            category="video",
            size_bytes=size_bytes,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=_saving_pct(tokens_before, tokens_after),
            detail=f"~{est_duration:.1f}s video · {size_bytes / (1024 * 1024):.2f} MB",
            tip="Sample keyframes (0.25 FPS) or extract transcript + key frames instead of full 1 FPS video.",
        )

    # 4. Audio
    if ext in _AUDIO_EXTS or mime.startswith("audio/"):
        est_duration = (
            float(duration_seconds)
            if duration_seconds and duration_seconds > 0
            else max(2.0, round(size_bytes / 24_000.0, 1))
        )
        tokens_before = max(64, round(est_duration * 32))
        tokens_after = max(16, round(est_duration * 3))
        return AttachmentAnalysis(
            filename=filename,
            category="audio",
            size_bytes=size_bytes,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=_saving_pct(tokens_before, tokens_after),
            detail=f"~{est_duration:.1f}s audio · {size_bytes // 1024 or 1} KB",
            tip="Transcribe speech to text locally before prompting to cut audio token cost by ~90%.",
        )

    # 5. PDFs / Office Documents / Other files
    if ext == ".pdf" or mime == "application/pdf":
        page_hits = len(re.findall(rb"/Type\s*/Page\b", content))
        pages = max(1, page_hits)
        tokens_before = pages * 500
        tokens_after = pages * 220
        return AttachmentAnalysis(
            filename=filename,
            category="document",
            size_bytes=size_bytes,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            saving_pct=_saving_pct(tokens_before, tokens_after),
            detail=f"~{pages} PDF page(s) · {size_bytes // 1024 or 1} KB",
            tip="Extract plain text from PDF pages and strip headers/footers before sending.",
        )

    if ext in _DOC_EXTS:
        est_tokens = max(200, size_bytes // 12)
        opt_tokens = max(100, round(est_tokens * 0.55))
        return AttachmentAnalysis(
            filename=filename,
            category="document",
            size_bytes=size_bytes,
            tokens_before=est_tokens,
            tokens_after=opt_tokens,
            saving_pct=_saving_pct(est_tokens, opt_tokens),
            detail=f"Document ({ext}) · {size_bytes // 1024 or 1} KB",
            tip="Convert document to plain Markdown/CSV before sending to avoid binary overhead.",
        )

    est_tokens = max(50, size_bytes // 8)
    return AttachmentAnalysis(
        filename=filename,
        category="other",
        size_bytes=size_bytes,
        tokens_before=est_tokens,
        tokens_after=est_tokens,
        saving_pct=0.0,
        detail=f"Binary/Other · {size_bytes // 1024 or 1} KB",
        tip="Extract relevant text or metadata before sending binary files to an LLM.",
    )
