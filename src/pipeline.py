"""End-to-end AI agent pipeline: Download -> Transcribe -> AI Clip -> Edit -> Upload."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional
from pydantic import BaseModel

from src.ai_clipper import ClipPlan, select_viral_clips
from src.config import PipelineConfig
from src.downloader import (
    VideoMetadata,
    download_video,
    fetch_transcript,
    transcribe_clip_words,
)
from src.utils import sanitize_filename
from src.video_editor import (
    extract_raw_clip,
    generate_ass_subtitles,
    render_final_clip,
)
from src.youtube_uploader import UploadResult, upload_video_to_youtube


class GeneratedClip(BaseModel):
    """Represents a finished local clip ready for preview or YouTube upload."""

    index: int
    plan: ClipPlan
    raw_path: Path
    final_path: Path
    ass_path: Optional[Path] = None
    upload_result: Optional[UploadResult] = None


class PipelineResult(BaseModel):
    """Full output of a pipeline run."""

    metadata: VideoMetadata
    clips: list[GeneratedClip]


def run_clipping_pipeline(
    config: PipelineConfig,
    status_cb: Optional[Callable[[str], None]] = None,
) -> PipelineResult:
    """Execute the full clipping, editing, and optional YouTube upload pipeline."""

    def _log(msg: str) -> None:
        if status_cb:
            status_cb(msg)

    _log("Step 1/5: Downloading source YouTube video...")
    metadata = download_video(
        config.youtube_url,
        config.workspace_dir,
        progress_cb=_log,
        cookies_file=config.cookies_file,
    )

    _log("Step 2/5: Extracting transcript...")
    transcript = fetch_transcript(
        metadata.video_id,
        metadata.video_path,
        whisper_model=config.whisper_model,
        progress_cb=_log,
    )

    _log("Step 3/5: Asking Gemini AI to pick the best viral clips...")
    plans = select_viral_clips(
        metadata=metadata,
        transcript=transcript,
        api_key=config.gemini_api_key,
        model_name=config.gemini_model,
        num_clips=config.num_clips,
        min_seconds=config.min_clip_seconds,
        max_seconds=config.max_clip_seconds,
        custom_instructions=config.custom_prompt_instructions,
    )

    video_out_dir = config.output_dir / metadata.video_id
    video_work_dir = config.workspace_dir / metadata.video_id / "raw_clips"
    video_out_dir.mkdir(parents=True, exist_ok=True)
    video_work_dir.mkdir(parents=True, exist_ok=True)

    play_res_x, play_res_y = (1080, 1920) if config.aspect_ratio == "9:16" else (1920, 1080)
    generated_clips: list[GeneratedClip] = []

    for idx, plan in enumerate(plans, start=1):
        safe_title = sanitize_filename(plan.title, max_length=60)
        raw_path = video_work_dir / f"clip_{idx:02d}_{safe_title}_raw.mp4"
        ass_path = video_work_dir / f"clip_{idx:02d}_{safe_title}.ass"
        final_path = video_out_dir / f"clip_{idx:02d}_{safe_title}.mp4"

        _log(
            f"Step 4/5: Cutting & editing clip {idx}/{len(plans)} "
            f"({plan.start_time:.1f}s - {plan.end_time:.1f}s): {plan.title}"
        )
        extract_raw_clip(metadata.video_path, plan.start_time, plan.end_time, raw_path)

        active_ass: Optional[Path] = None
        if config.caption_style.enabled:
            _log(f"Generating word-level captions for clip {idx}/{len(plans)}...")
            words = transcribe_clip_words(raw_path, whisper_model=config.whisper_model)
            if words:
                generate_ass_subtitles(
                    words=words,
                    ass_path=ass_path,
                    play_res_x=play_res_x,
                    play_res_y=play_res_y,
                    style=config.caption_style,
                )
                active_ass = ass_path

        clip_duration = max(1.0, plan.end_time - plan.start_time)
        _log(f"Rendering final video for clip {idx}/{len(plans)}...")
        render_final_clip(
            raw_clip_path=raw_path,
            final_path=final_path,
            duration=clip_duration,
            ass_path=active_ass,
            aspect_ratio=config.aspect_ratio,
            vertical_mode=config.vertical_mode,
            normalize_audio=config.normalize_audio,
            fade_seconds=config.fade_seconds,
        )

        upload_res: Optional[UploadResult] = None
        if config.auto_upload:
            _log(f"Step 5/5: Uploading clip {idx}/{len(plans)} to YouTube ({config.privacy_status})...")
            upload_res = upload_video_to_youtube(
                video_path=final_path,
                title=plan.title,
                description=plan.description,
                tags=plan.tags,
                privacy_status=config.privacy_status,
                category_id=config.category_id,
                client_secrets_file=config.client_secrets_file,
                token_file=config.token_file,
            )
            _log(f"Uploaded clip {idx}: {upload_res.url}")

        generated_clips.append(
            GeneratedClip(
                index=idx,
                plan=plan,
                raw_path=raw_path,
                final_path=final_path,
                ass_path=active_ass,
                upload_result=upload_res,
            )
        )

    _log("All clips processed successfully!")
    return PipelineResult(metadata=metadata, clips=generated_clips)
