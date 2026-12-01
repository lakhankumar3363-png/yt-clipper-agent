"""Configuration models for the YouTube Clipper AI Agent."""

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CaptionStyle(BaseModel):
    """Styling options for burned-in ASS captions."""

    enabled: bool = True
    font_name: str = "Arial"
    font_size: int = 52
    primary_color: str = "&H00FFFFFF"  # White (ASS BGR hex)
    highlight_color: str = "&H0000FFFF"  # Yellow (ASS BGR hex)
    outline_color: str = "&H00000000"  # Black
    outline_width: int = 3
    margin_v: int = 45
    words_per_line: int = 5
    karaoke_highlight: bool = True


class PipelineConfig(BaseModel):
    """End-to-end configuration for clipping and uploading a YouTube video."""

    youtube_url: str
    num_clips: int = Field(default=3, ge=1, le=15)
    min_clip_seconds: int = Field(default=25, ge=10, le=180)
    max_clip_seconds: int = Field(default=60, ge=15, le=300)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    vertical_mode: Literal["blur_bg", "center_crop"] = "blur_bg"
    normalize_audio: bool = True
    fade_seconds: float = Field(default=0.3, ge=0.0, le=2.0)
    caption_style: CaptionStyle = Field(default_factory=CaptionStyle)

    # AI & Transcription
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    )
    whisper_model: str = Field(
        default_factory=lambda: os.getenv("WHISPER_MODEL", "base")
    )
    custom_prompt_instructions: str = ""

    # YouTube Upload
    auto_upload: bool = True
    privacy_status: Literal["public", "unlisted", "private"] = Field(
        default_factory=lambda: os.getenv("DEFAULT_PRIVACY_STATUS", "public")  # type: ignore[arg-type]
    )
    category_id: str = "22"  # 22 = People & Blogs
    client_secrets_file: str = Field(
        default_factory=lambda: os.getenv("YOUTUBE_CLIENT_SECRETS_FILE", "client_secrets.json")
    )
    token_file: str = "token.json"

    # Paths
    cookies_file: str = str(PROJECT_ROOT / "cookies.txt")
    workspace_dir: Path = PROJECT_ROOT / "workspace"
    output_dir: Path = PROJECT_ROOT / "output"
