"""YouTube video downloader and transcript extractor."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Callable, Optional
import numpy as np
from pydantic import BaseModel
import yt_dlp

from src.utils import get_ffmpeg_exe


def _load_audio_16k_mono(media_path: Path) -> np.ndarray:
    """Decode any audio/video file to 16kHz mono float32 PCM via FFmpeg (bypasses PyAV)."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-i",
        str(media_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        "16000",
        "-",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return np.frombuffer(proc.stdout, dtype=np.float32)


class VideoMetadata(BaseModel):
    """Metadata and local file path for a downloaded YouTube video."""

    video_id: str
    title: str
    channel: str
    duration: float
    description: str = ""
    video_path: Path


class TranscriptSegment(BaseModel):
    """A single timestamped transcript segment."""

    start: float
    end: float
    text: str


class WordTimestamp(BaseModel):
    """Word-level timestamp from Whisper transcription."""

    start: float
    end: float
    word: str


def extract_video_id(url: str) -> str:
    """Extract the 11-character YouTube video ID from standard, short, or Shorts URLs."""
    patterns = [
        r"(?:v=|/v/|youtu\.be/|/shorts/|/embed/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract a valid YouTube video ID from URL: {url}")


def download_video(
    url: str,
    workspace_dir: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
    cookies_file: Optional[str | Path] = None,
) -> VideoMetadata:
    """Download a YouTube video (up to 1080p MP4) into workspace_dir/<video_id>/source.mp4."""
    video_id = extract_video_id(url)
    video_dir = workspace_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(video_dir / "source.%(ext)s")
    final_mp4 = video_dir / "source.mp4"

    ffmpeg_exe = get_ffmpeg_exe()

    def _hook(d: dict) -> None:
        if progress_cb and d.get("status") == "downloading":
            pct = d.get("_percent_str", "").strip()
            if pct:
                progress_cb(f"Downloading video... {pct}")

    ydl_opts: dict = {
        "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_exe,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "progress_hooks": [_hook],
    }

    if cookies_file:
        cookies_path = Path(cookies_file)
        if not cookies_path.exists():
            env_cookies = os.getenv("YOUTUBE_COOKIES_TXT", "").strip()
            if env_cookies:
                cookies_path.parent.mkdir(parents=True, exist_ok=True)
                cookies_path.write_text(env_cookies, encoding="utf-8")
        if cookies_path.exists():
            ydl_opts["cookiefile"] = str(cookies_path)
        else:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": ["android", "web"]}}
    else:
        ydl_opts["extractor_args"] = {"youtube": {"player_client": ["android", "web"]}}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    if not final_mp4.exists():
        # Fallback if yt-dlp wrote a different extension
        candidates = list(video_dir.glob("source.*"))
        if not candidates:
            raise FileNotFoundError(f"Downloaded video not found in {video_dir}")
        final_mp4 = candidates[0]

    return VideoMetadata(
        video_id=video_id,
        title=info.get("title", video_id),
        channel=info.get("uploader") or info.get("channel") or "Unknown",
        duration=float(info.get("duration") or 0.0),
        description=info.get("description") or "",
        video_path=final_mp4,
    )


def _fetch_youtube_transcript(video_id: str) -> Optional[list[TranscriptSegment]]:
    """Attempt to fetch an existing transcript via youtube-transcript-api."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            raw = YouTubeTranscriptApi.get_transcript(video_id)
            return [
                TranscriptSegment(
                    start=float(item["start"]),
                    end=float(item["start"]) + float(item.get("duration", 2.0)),
                    text=str(item["text"]).replace("\n", " ").strip(),
                )
                for item in raw
                if str(item.get("text", "")).strip()
            ]
        # youtube-transcript-api >= 1.0 API
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id)
        return [
            TranscriptSegment(
                start=float(item.start),
                end=float(item.start) + float(item.duration),
                text=str(item.text).replace("\n", " ").strip(),
            )
            for item in fetched
            if str(item.text).strip()
        ]
    except Exception:
        return None


def fetch_transcript(
    video_id: str,
    video_path: Path,
    whisper_model: str = "base",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[TranscriptSegment]:
    """Fetch transcript from YouTube captions, falling back to local faster-whisper."""
    if progress_cb:
        progress_cb("Fetching YouTube transcript...")

    yt_segments = _fetch_youtube_transcript(video_id)
    if yt_segments:
        if progress_cb:
            progress_cb(f"Loaded {len(yt_segments)} YouTube caption segments.")
        return yt_segments

    if progress_cb:
        progress_cb(f"No YouTube captions found. Transcribing audio with Whisper ({whisper_model})...")

    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    audio_np = _load_audio_16k_mono(video_path)
    segments_iter, _ = model.transcribe(audio_np, beam_size=5)
    segments = [
        TranscriptSegment(
            start=float(seg.start),
            end=float(seg.end),
            text=seg.text.strip(),
        )
        for seg in segments_iter
        if seg.text.strip()
    ]
    if progress_cb:
        progress_cb(f"Transcribed {len(segments)} segments with Whisper.")
    return segments


def transcribe_clip_words(
    clip_path: Path,
    whisper_model: str = "base",
) -> list[WordTimestamp]:
    """Generate word-level timestamps for a short extracted clip using faster-whisper."""
    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    audio_np = _load_audio_16k_mono(clip_path)
    segments_iter, _ = model.transcribe(
        audio_np,
        beam_size=5,
        word_timestamps=True,
    )
    words: list[WordTimestamp] = []
    for seg in segments_iter:
        if seg.words:
            for w in seg.words:
                token = w.word.strip()
                if token:
                    words.append(
                        WordTimestamp(
                            start=float(w.start),
                            end=float(w.end),
                            word=token,
                        )
                    )
    return words
