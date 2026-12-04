# GRADUFMCUVIDEO

Comic Book Pop-Art & 2.5D Parallax Video Generator Web Studio for **The Future of FamilyMart Indonesia** graduation videos.

## Features
- Multi-photo drag-and-drop upload with automatic duplicate skipping & ordering
- Automatic HD clear & bright photo enhancement preserving authentic poses and faces
- AI-powered 2.5D foreground/background parallax separation (`rembg` + OpenCV inpainting)
- Beat-synced dynamic comic storyboard & transitions (supports built-in graduation anthem, official jingle, or any custom MP3/WAV)
- Live interactive 16:9 in-browser preview synced to audio
- Optional extended Closing Title & Debriefing backdrop (30s / 60s / 90s) with smooth audio ducking
- Full HD 1080p 30fps MP4 export (parallel headless Chrome + FFmpeg)

## Quick Start (Windows)
1. Install [uv](https://docs.astral.sh/uv/) and ensure Google Chrome or Microsoft Edge is installed.
2. Double-click `START_WEB_GENERATOR.bat` (or run `uv run python app.py`).
3. Open `http://127.0.0.1:8765` in your browser.
