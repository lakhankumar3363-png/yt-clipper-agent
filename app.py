"""Streamlit Web Dashboard for the YouTube AI Clipper & Uploader Agent."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

from src.config import PROJECT_ROOT, CaptionStyle, PipelineConfig
from src.pipeline import PipelineResult, run_clipping_pipeline
from src.youtube_uploader import get_youtube_service, upload_video_to_youtube

load_dotenv()

st.set_page_config(
    page_title="YouTube AI Clipper Agent",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 YouTube AI Clipper & Uploader Agent")
st.caption(
    "Paste a YouTube link → Gemini AI finds the best moments → FFmpeg edits & burns captions → Auto-upload to your YouTube channel."
)

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

def _get_default_gemini_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        return ""


with st.sidebar:
    st.header("⚙️ Configuration")

    gemini_key = st.text_input(
        "Gemini API Key",
        value=_get_default_gemini_key(),
        type="password",
        help="Get your key at https://aistudio.google.com/apikey",
    )

    gemini_model = st.selectbox(
        "Gemini Model",
        options=["gemini-3.8-flash", "gemini-3.8-pro", "gemini-3.5-flash"],
        index=0,
    )

    whisper_model = st.selectbox(
        "Whisper Caption Model",
        options=["tiny", "base", "small"],
        index=1,
        help="Used for word-level caption timestamps.",
    )

    st.divider()
    st.subheader("✂️ Clip & Edit Settings")
    num_clips = st.slider("Number of Clips", min_value=1, max_value=10, value=3)
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        min_sec = st.number_input("Min Sec", min_value=10, max_value=120, value=25)
    with col_d2:
        max_sec = st.number_input("Max Sec", min_value=15, max_value=300, value=60)

    aspect_ratio = st.selectbox(
        "Aspect Ratio",
        options=["16:9", "9:16"],
        index=0,
        help="16:9 for standard landscape clips, 9:16 for YouTube Shorts.",
    )
    vertical_mode = "blur_bg"
    if aspect_ratio == "9:16":
        vertical_mode = st.selectbox(
            "9:16 Framing",
            options=["blur_bg", "center_crop"],
            index=0,
        )

    enable_captions = st.checkbox("Burn-in AI Captions", value=True)
    karaoke_highlight = st.checkbox(
        "Active Word Highlight (Karaoke)",
        value=True,
        disabled=not enable_captions,
    )
    normalize_audio = st.checkbox("Normalize Audio (-14 LUFS)", value=True)

    st.divider()
    st.subheader("📤 YouTube Channel Upload")
    auto_upload = st.checkbox("Auto-upload clips after editing", value=True)
    privacy_status = st.selectbox(
        "Privacy Status",
        options=["public", "unlisted", "private"],
        index=0,
    )

    secrets_path = PROJECT_ROOT / "client_secrets.json"
    token_path = PROJECT_ROOT / "token.json"
    cookies_path = PROJECT_ROOT / "cookies.txt"

    if not cookies_path.exists() and os.getenv("YOUTUBE_COOKIES_TXT", "").strip():
        cookies_path.write_text(os.getenv("YOUTUBE_COOKIES_TXT", "").strip(), encoding="utf-8")

    uploaded_cookies = st.file_uploader(
        "Upload YouTube cookies.txt (for cloud download)",
        type=["txt"],
        help="Required on cloud servers (Railway) if YouTube blocks datacenter IPs. Export Netscape cookies.txt from your browser.",
    )
    if uploaded_cookies is not None:
        cookies_path.write_bytes(uploaded_cookies.getvalue())
        st.success("Saved cookies.txt!")
    if cookies_path.exists():
        st.caption("✅ `cookies.txt` loaded")

    uploaded_secrets = st.file_uploader(
        "Upload client_secrets.json",
        type=["json"],
        help="OAuth 2.0 Desktop Client JSON from Google Cloud Console.",
    )
    if uploaded_secrets is not None:
        secrets_path.write_bytes(uploaded_secrets.getvalue())
        st.success("Saved client_secrets.json!")

    if secrets_path.exists():
        st.caption("✅ `client_secrets.json` found")
    else:
        st.caption("⚠️ `client_secrets.json` missing (needed for upload)")

    if token_path.exists():
        st.caption("✅ YouTube account connected (`token.json`)")
    else:
        uploaded_token = st.file_uploader(
            "Upload token.json (for cloud deploy)",
            type=["json"],
            help="Generate token.json locally once, then upload it here when deployed online.",
        )
        if uploaded_token is not None:
            token_path.write_bytes(uploaded_token.getvalue())
            st.success("Saved token.json!")
            st.rerun()

        if secrets_path.exists():
            if st.button("🔐 Connect YouTube Account (Local Only)"):
                try:
                    get_youtube_service(secrets_path, token_path)
                    st.success("YouTube account connected!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"OAuth failed: {exc}")

youtube_url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=...",
)

custom_instructions = st.text_input(
    "Optional AI Instructions",
    placeholder="e.g., Focus on funny moments, tutorials, or key takeaways",
)

run_clicked = st.button("🚀 Run AI Clipping Agent", type="primary", use_container_width=True)

if run_clicked:
    if not youtube_url.strip():
        st.error("Please enter a YouTube video URL.")
    elif not gemini_key.strip():
        st.error("Please enter your Gemini API Key in the sidebar.")
    else:
        config = PipelineConfig(
            youtube_url=youtube_url.strip(),
            num_clips=num_clips,
            min_clip_seconds=int(min_sec),
            max_clip_seconds=int(max_sec),
            aspect_ratio=aspect_ratio,
            vertical_mode=vertical_mode,
            normalize_audio=normalize_audio,
            gemini_api_key=gemini_key.strip(),
            gemini_model=gemini_model,
            whisper_model=whisper_model,
            custom_prompt_instructions=custom_instructions,
            auto_upload=auto_upload,
            privacy_status=privacy_status,
            client_secrets_file=str(secrets_path),
            token_file=str(token_path),
            caption_style=CaptionStyle(
                enabled=enable_captions,
                karaoke_highlight=karaoke_highlight,
            ),
        )

        status_box = st.status("Starting AI Clipping Agent...", expanded=True)
        try:
            def _update(msg: str) -> None:
                status_box.write(msg)

            result = run_clipping_pipeline(config, status_cb=_update)
            st.session_state.pipeline_result = result
            status_box.update(label="✅ Done!", state="complete", expanded=False)
        except Exception as exc:
            status_box.update(label="❌ Failed", state="error", expanded=True)
            st.error(f"Pipeline error: {exc}")

result: PipelineResult | None = st.session_state.pipeline_result
if result is not None:
    st.divider()
    st.subheader(f"Generated Clips for: {result.metadata.title}")

    for clip in result.clips:
        with st.container(border=True):
            c1, c2 = st.columns([1, 1.3])
            with c1:
                if Path(clip.final_path).exists():
                    st.video(str(clip.final_path))
                st.caption(
                    f"⏱️ {clip.plan.start_time:.1f}s – {clip.plan.end_time:.1f}s | "
                    f"🔥 Virality Score: {clip.plan.virality_score}/10"
                )
            with c2:
                title_val = st.text_input(
                    "Title", value=clip.plan.title, key=f"title_{clip.index}"
                )
                desc_val = st.text_area(
                    "Description",
                    value=clip.plan.description,
                    height=100,
                    key=f"desc_{clip.index}",
                )
                tags_val = st.text_input(
                    "Tags (comma-separated)",
                    value=", ".join(clip.plan.tags),
                    key=f"tags_{clip.index}",
                )
                st.info(f"**Why Gemini picked this:** {clip.plan.hook_reason}")

                if clip.upload_result:
                    st.success(
                        f"Uploaded ({clip.upload_result.privacy_status}): {clip.upload_result.url}"
                    )
                else:
                    if st.button(
                        f"📤 Upload Clip {clip.index} to YouTube ({privacy_status})",
                        key=f"upload_btn_{clip.index}",
                    ):
                        try:
                            with st.spinner("Uploading to YouTube..."):
                                parsed_tags = [
                                    t.strip() for t in tags_val.split(",") if t.strip()
                                ]
                                res = upload_video_to_youtube(
                                    video_path=clip.final_path,
                                    title=title_val,
                                    description=desc_val,
                                    tags=parsed_tags,
                                    privacy_status=privacy_status,
                                    client_secrets_file=PROJECT_ROOT / "client_secrets.json",
                                    token_file=PROJECT_ROOT / "token.json",
                                )
                                clip.upload_result = res
                            st.success(f"Uploaded: {res.url}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Upload failed: {exc}")
