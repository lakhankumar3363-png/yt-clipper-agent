"""Gemini AI clip selection and YouTube metadata generation."""

from __future__ import annotations

import time
from typing import Optional
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.downloader import TranscriptSegment, VideoMetadata


class ClipPlan(BaseModel):
    """A single AI-selected video clip with timestamps and YouTube metadata."""

    start_time: float = Field(description="Clip start timestamp in seconds.")
    end_time: float = Field(description="Clip end timestamp in seconds.")
    title: str = Field(description="Catchy YouTube video title (max 95 characters).")
    description: str = Field(
        description="Engaging YouTube description with 3-5 relevant hashtags."
    )
    tags: list[str] = Field(description="5-10 relevant YouTube SEO tags.")
    hook_reason: str = Field(
        description="Brief explanation of why this segment is engaging or viral-worthy."
    )
    virality_score: int = Field(
        ge=1, le=10, description="Estimated engagement score from 1 to 10."
    )


class ClipSelectionResponse(BaseModel):
    """Structured response containing all selected clips."""

    clips: list[ClipPlan]


def _format_transcript_for_prompt(segments: list[TranscriptSegment]) -> str:
    """Format transcript segments into compact timestamped lines."""
    lines = []
    for seg in segments:
        lines.append(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text}")
    return "\n".join(lines)


def select_viral_clips(
    metadata: VideoMetadata,
    transcript: list[TranscriptSegment],
    api_key: str,
    model_name: str = "gemini-3.8-flash",
    num_clips: int = 3,
    min_seconds: int = 25,
    max_seconds: int = 60,
    custom_instructions: str = "",
) -> list[ClipPlan]:
    """Use Gemini to identify the best self-contained clips and generate metadata."""
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Set it in .env or in the Streamlit sidebar."
        )
    if not transcript:
        raise ValueError("Transcript is empty; cannot select clips.")

    client = genai.Client(api_key=api_key)
    transcript_text = _format_transcript_for_prompt(transcript)

    extra = (
        f"\nAdditional user instructions:\n{custom_instructions.strip()}\n"
        if custom_instructions.strip()
        else ""
    )

    prompt = f"""You are an expert YouTube video editor and viral content strategist.
Analyze the following video metadata and timestamped transcript, then select exactly {num_clips} non-overlapping, self-contained clips that would perform great as standalone YouTube clips.

Video Title: {metadata.title}
Channel: {metadata.channel}
Total Duration: {metadata.duration:.1f} seconds

Requirements for every clip:
1. Duration must be between {min_seconds} and {max_seconds} seconds (unless the whole video is shorter).
2. Start at the beginning of a natural sentence or strong hook, and end at a complete thought or punchline.
3. Timestamps must be within 0.0 and {metadata.duration:.1f} seconds.
4. Clips must not overlap with each other.
5. Write a punchy, curiosity-inducing YouTube title (max 95 characters, no clickbait lies).
6. Write a concise YouTube description with 3-5 relevant hashtags.
7. Provide 5-10 relevant SEO tags.
{extra}
Timestamped Transcript:
{transcript_text}
"""

    candidate_models = [model_name]
    for fallback in ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.8-pro"):
        if fallback not in candidate_models:
            candidate_models.append(fallback)

    response = None
    last_exc: Optional[Exception] = None
    for candidate in candidate_models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClipSelectionResponse,
                        temperature=0.4,
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                if any(code in err_str for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    time.sleep(2 * (attempt + 1))
                    continue
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                raise
        if response is not None:
            break

    if response is None:
        raise RuntimeError(f"Gemini API failed across fallback models: {last_exc}")

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    parsed = ClipSelectionResponse.model_validate_json(response.text)
    validated: list[ClipPlan] = []
    max_dur = metadata.duration if metadata.duration > 0 else 10_000.0

    for clip in parsed.clips[:num_clips]:
        start = max(0.0, min(clip.start_time, max_dur - 5.0))
        end = max(start + 5.0, min(clip.end_time, max_dur))
        title = clip.title.strip()[:95] or f"{metadata.title[:80]} Clip"
        validated.append(
            clip.model_copy(
                update={
                    "start_time": round(start, 2),
                    "end_time": round(end, 2),
                    "title": title,
                }
            )
        )

    return validated
