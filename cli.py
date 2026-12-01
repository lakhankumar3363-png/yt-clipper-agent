"""CLI entrypoint for the YouTube AI Clipper & Uploader Agent."""

from __future__ import annotations

import argparse
import sys
from dotenv import load_dotenv

from src.config import CaptionStyle, PipelineConfig
from src.pipeline import run_clipping_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Agent that turns a YouTube video into captioned clips and uploads them."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--clips", type=int, default=3, help="Number of clips to generate (default: 3)")
    parser.add_argument("--min-sec", type=int, default=25, help="Minimum clip duration in seconds (default: 25)")
    parser.add_argument("--max-sec", type=int, default=60, help="Maximum clip duration in seconds (default: 60)")
    parser.add_argument(
        "--aspect",
        choices=["16:9", "9:16"],
        default="16:9",
        help="Output aspect ratio (default: 16:9)",
    )
    parser.add_argument(
        "--vertical-mode",
        choices=["blur_bg", "center_crop"],
        default="blur_bg",
        help="Framing mode when --aspect 9:16 is used (default: blur_bg)",
    )
    parser.add_argument(
        "--privacy",
        choices=["public", "unlisted", "private"],
        default="public",
        help="YouTube upload privacy status (default: public)",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Generate clips locally without uploading to YouTube",
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Disable burned-in captions",
    )
    parser.add_argument(
        "--no-karaoke",
        action="store_true",
        help="Use plain phrase captions instead of word-by-word highlight",
    )
    parser.add_argument(
        "--instructions",
        default="",
        help="Extra instructions for Gemini clip selection (e.g. 'Focus on coding tips')",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    config = PipelineConfig(
        youtube_url=args.url,
        num_clips=args.clips,
        min_clip_seconds=args.min_sec,
        max_clip_seconds=args.max_sec,
        aspect_ratio=args.aspect,
        vertical_mode=args.vertical_mode,
        auto_upload=not args.no_upload,
        privacy_status=args.privacy,
        custom_prompt_instructions=args.instructions,
        caption_style=CaptionStyle(
            enabled=not args.no_captions,
            karaoke_highlight=not args.no_karaoke,
        ),
    )

    try:
        result = run_clipping_pipeline(config, status_cb=lambda m: print(f"[AGENT] {m}"))
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n=== SUMMARY ===")
    print(f"Source: {result.metadata.title} ({result.metadata.video_id})")
    for clip in result.clips:
        print(f"\nClip {clip.index}: {clip.plan.title}")
        print(f"  Range : {clip.plan.start_time:.1f}s - {clip.plan.end_time:.1f}s (Score: {clip.plan.virality_score}/10)")
        print(f"  File  : {clip.final_path}")
        if clip.upload_result:
            print(f"  YouTube: {clip.upload_result.url} ({clip.upload_result.privacy_status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
