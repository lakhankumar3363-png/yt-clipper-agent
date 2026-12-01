"""Smoke tests for URL parsing, ASS caption generation, and FFmpeg rendering."""

import subprocess
from pathlib import Path
import tempfile

from src.config import CaptionStyle
from src.downloader import WordTimestamp, extract_video_id
from src.utils import get_ffmpeg_exe
from src.video_editor import extract_raw_clip, generate_ass_subtitles, render_final_clip


def test_extract_video_id() -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=10") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_ffmpeg_clip_and_captions() -> None:
    ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        source = tmp_dir / "source.mp4"
        raw_clip = tmp_dir / "raw.mp4"
        ass_file = tmp_dir / "captions.ass"
        final_clip = tmp_dir / "final.mp4"

        # Generate a 4-second synthetic test video with audio
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=4:size=1280x720:rate=30",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=4",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(source),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        extract_raw_clip(source, 0.5, 3.5, raw_clip)
        assert raw_clip.exists() and raw_clip.stat().st_size > 0

        words = [
            WordTimestamp(start=0.1, end=0.5, word="Hello"),
            WordTimestamp(start=0.5, end=1.0, word="world!"),
            WordTimestamp(start=1.1, end=1.8, word="Testing"),
            WordTimestamp(start=1.8, end=2.5, word="captions."),
        ]
        generate_ass_subtitles(words, ass_file, 1920, 1080, CaptionStyle())
        assert ass_file.exists()

        render_final_clip(
            raw_clip_path=raw_clip,
            final_path=final_clip,
            duration=3.0,
            ass_path=ass_file,
            aspect_ratio="16:9",
            normalize_audio=True,
            fade_seconds=0.3,
        )
        assert final_clip.exists() and final_clip.stat().st_size > 0


if __name__ == "__main__":
    test_extract_video_id()
    test_ffmpeg_clip_and_captions()
    print("ALL SMOKE TESTS PASSED!")
