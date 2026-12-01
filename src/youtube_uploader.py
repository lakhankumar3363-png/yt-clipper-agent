"""YouTube Data API v3 OAuth2 authentication and resumable video uploader."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional
from pydantic import BaseModel

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


class UploadResult(BaseModel):
    """Result of uploading a single video to YouTube."""

    video_id: str
    url: str
    title: str
    privacy_status: str


def get_youtube_service(
    client_secrets_file: str | Path,
    token_file: str | Path = "token.json",
):
    """Authenticate via OAuth2 and return a YouTube Data API v3 service client."""
    secrets_path = Path(client_secrets_file)
    token_path = Path(token_file)

    creds: Optional[Credentials] = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not secrets_path.exists():
                raise FileNotFoundError(
                    f"OAuth client secrets file not found at '{secrets_path}'. "
                    "Download it from Google Cloud Console (YouTube Data API v3 -> OAuth 2.0 Client ID)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
            creds = flow.run_local_server(port=0)

        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=creds)


def upload_video_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    privacy_status: str = "public",
    category_id: str = "22",
    client_secrets_file: str | Path = "client_secrets.json",
    token_file: str | Path = "token.json",
    progress_cb: Optional[Callable[[int], None]] = None,
) -> UploadResult:
    """Upload a video file to the authenticated user's YouTube channel."""
    if not video_path.exists():
        raise FileNotFoundError(f"Clip file does not exist: {video_path}")

    youtube = get_youtube_service(client_secrets_file, token_file)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:30],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=1024 * 1024 * 4,
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status and progress_cb:
            progress_cb(int(status.progress() * 100))

    if progress_cb:
        progress_cb(100)

    video_id = response["id"]
    return UploadResult(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=title[:100],
        privacy_status=privacy_status,
    )
