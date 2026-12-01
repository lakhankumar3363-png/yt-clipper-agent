"""Shared utility helpers for FFmpeg discovery and filename sanitization."""

import re
import shutil
from pathlib import Path
import imageio_ffmpeg


def get_ffmpeg_exe() -> str:
    """Return path to an ffmpeg executable (system PATH first, then imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def sanitize_filename(name: str, max_length: int = 80) -> str:
    """Convert an arbitrary title into a safe Windows/POSIX filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name)
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    cleaned = cleaned.strip("._")
    if not cleaned:
        cleaned = "clip"
    return cleaned[:max_length]


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
