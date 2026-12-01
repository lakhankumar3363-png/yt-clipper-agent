# YouTube AI Clipper & Uploader Agent

An automated AI agent that takes a **YouTube video link**, finds the most engaging moments using **Gemini AI**, cuts and edits multiple clips with **burned-in word-level captions** (via `faster-whisper` + `FFmpeg`), and **uploads them directly to your YouTube channel**.

## Features
- **One-Link Input**: Paste any YouTube URL.
- **AI Clip Selection**: Uses Gemini (`gemini-3.8-flash` by default) to pick non-overlapping, high-retention segments and generate titles, descriptions, hashtags, and tags.
- **Automated Editing**:
  - 16:9 landscape (1080p) or 9:16 vertical Shorts (`blur_bg` or `center_crop`).
  - Word-level karaoke-highlighted or phrase-by-phrase burned-in `.ass` captions.
  - Audio loudness normalization (`-14 LUFS`) and smooth fade-in/out.
- **Direct YouTube Upload**: Resumable OAuth2 upload via YouTube Data API v3 (`public`, `unlisted`, or `private`).
- **Web UI & CLI**: Run via the Streamlit dashboard (`app.py`) or command line (`cli.py`).

## Setup

### 1. API Keys & OAuth Credentials
1. **Gemini API Key**:
   - Get a free/paid key from [Google AI Studio](https://aistudio.google.com/apikey).
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_key`, or paste it in the Streamlit sidebar.
2. **YouTube Upload OAuth (`client_secrets.json`)**:
   - Go to [Google Cloud Console](https://console.cloud.google.com/).
   - Create a project and enable **YouTube Data API v3**.
   - Configure the **OAuth consent screen** (External, add your Google account as a Test User while in testing mode).
   - Create **Credentials → OAuth client ID → Desktop app**.
   - Download the JSON file, rename it to `client_secrets.json`, and place it in the project root (or upload it in the Streamlit sidebar).

### 2. Run the Web Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 3. Run via CLI
```powershell
# Clip, caption, and auto-upload as public
.\.venv\Scripts\python.exe cli.py "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3 --privacy public

# Clip and edit locally without uploading
.\.venv\Scripts\python.exe cli.py "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3 --no-upload
```
