"""FFmpeg video clipping, aspect-ratio formatting, audio polish, and ASS caption burning."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from src.config import CaptionStyle
from src.downloader import WordTimestamp
from src.utils import get_ffmpeg_exe


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc (centiseconds)."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        secs += 1
        centis -= 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX path for use inside FFmpeg's ass=/subtitles= filter."""
    resolved = str(path.resolve()).replace("\\", "/")
    # Escape drive colon e.g. C:/ -> C\:/
    if len(resolved) >= 2 and resolved[1] == ":":
        resolved = resolved[0] + "\\:" + resolved[2:]
    resolved = resolved.replace("'", "\\'")
    return resolved


def extract_raw_clip(
    source_video: Path,
    start_time: float,
    end_time: float,
    raw_clip_path: Path,
) -> Path:
    """Cut a frame-accurate raw clip from source_video."""
    raw_clip_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    duration = max(1.0, end_time - start_time)

    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_time:.3f}",
        "-i",
        str(source_video),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(raw_clip_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return raw_clip_path


def _group_words_into_chunks(
    words: list[WordTimestamp],
    max_words: int = 5,
) -> list[list[WordTimestamp]]:
    """Group word timestamps into readable subtitle chunks."""
    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []

    for w in words:
        current.append(w)
        ends_sentence = w.word.endswith((".", "!", "?", ","))
        if len(current) >= max_words or (ends_sentence and len(current) >= 2):
            chunks.append(current)
            current = []

    if current:
        chunks.append(current)
    return chunks


def generate_ass_subtitles(
    words: list[WordTimestamp],
    ass_path: Path,
    play_res_x: int,
    play_res_y: int,
    style: CaptionStyle,
) -> Path:
    """Create an Advanced SubStation Alpha (.ass) file with optional active-word highlight."""
    ass_path.parent.mkdir(parents=True, exist_ok=True)

    header = f"""[Script Info]
Title: AI Generated Captions
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style.font_name},{style.font_size},{style.primary_color},{style.highlight_color},{style.outline_color},&H80000000,-1,0,0,0,100,100,0,0,1,{style.outline_width},2,2,40,40,{style.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    chunks = _group_words_into_chunks(words, max_words=style.words_per_line)

    for chunk in chunks:
        if not chunk:
            continue
        if style.karaoke_highlight:
            for idx, active_word in enumerate(chunk):
                seg_start = _format_ass_time(active_word.start)
                next_start = (
                    chunk[idx + 1].start if idx + 1 < len(chunk) else active_word.end
                )
                seg_end = _format_ass_time(max(active_word.end, next_start))

                parts: list[str] = []
                for j, w in enumerate(chunk):
                    safe_w = w.word.replace("{", "").replace("}", "")
                    if j == idx:
                        parts.append(
                            f"{{\\c{style.highlight_color}\\fscx108\\fscy108}}{safe_w}{{\\c{style.primary_color}\\fscx100\\fscy100}}"
                        )
                    else:
                        parts.append(safe_w)
                line_text = " ".join(parts)
                events.append(
                    f"Dialogue: 0,{seg_start},{seg_end},Default,,0,0,0,,{line_text}"
                )
        else:
            seg_start = _format_ass_time(chunk[0].start)
            seg_end = _format_ass_time(chunk[-1].end)
            line_text = " ".join(
                w.word.replace("{", "").replace("}", "") for w in chunk
            )
            events.append(
                f"Dialogue: 0,{seg_start},{seg_end},Default,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def render_final_clip(
    raw_clip_path: Path,
    final_path: Path,
    duration: float,
    ass_path: Optional[Path] = None,
    aspect_ratio: str = "16:9",
    vertical_mode: str = "blur_bg",
    normalize_audio: bool = True,
    fade_seconds: float = 0.3,
) -> Path:
    """Apply aspect-ratio formatting, burned-in ASS captions, fades, and audio normalization."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()

    vf_steps: list[str] = []

    if aspect_ratio == "9:16":
        if vertical_mode == "center_crop":
            vf_steps.append("scale=-2:1920,crop=1080:1920")
        else:
            # Blurred background + centered 16:9 foreground
            filter_complex = (
                "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,boxblur=20:5[bg];"
                "[0:v]scale=1080:-2[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2"
            )
            vf_steps.append(filter_complex)
    else:
        vf_steps.append("scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2")

    post_filters: list[str] = []
    if ass_path and ass_path.exists():
        escaped_ass = _escape_ffmpeg_filter_path(ass_path)
        post_filters.append(f"ass='{escaped_ass}'")

    if fade_seconds > 0 and duration > fade_seconds * 2.5:
        fade_out_start = max(0.0, duration - fade_seconds)
        post_filters.append(f"fade=t=in:st=0:d={fade_seconds:.2f}")
        post_filters.append(
            f"fade=t=out:st={fade_out_start:.2f}:d={fade_seconds:.2f}"
        )

    af_filters: list[str] = []
    if normalize_audio:
        af_filters.append("loudnorm=I=-14:TP=-1.5:LRA=11")
    if fade_seconds > 0 and duration > fade_seconds * 2.5:
        fade_out_start = max(0.0, duration - fade_seconds)
        af_filters.append(f"afade=t=in:st=0:d={fade_seconds:.2f}")
        af_filters.append(
            f"afade=t=out:st={fade_out_start:.2f}:d={fade_seconds:.2f}"
        )

    cmd = [ffmpeg, "-y", "-i", str(raw_clip_path)]

    if aspect_ratio == "9:16" and vertical_mode == "blur_bg":
        full_complex = vf_steps[0]
        if post_filters:
            full_complex = f"{full_complex},{','.join(post_filters)}"
        cmd.extend(["-filter_complex", full_complex])
    else:
        all_vf = vf_steps + post_filters
        cmd.extend(["-vf", ",".join(all_vf)])

    if af_filters:
        cmd.extend(["-af", ",".join(af_filters)])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(final_path),
        ]
    )

    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return final_path
