# Local Automated 9:16 Video Maker

A lightweight, 100% free, zero-credit Python pipeline that generates customizable vertical (1080×1920) videos for YouTube Shorts and Instagram Reels entirely locally—optimized to run smoothly on an 8GB RAM Windows laptop.

## Features
- **Zero Credits / Unlimited Use:** Runs locally with no paid APIs or subscriptions.
- **Studio-Quality Voiceover:** Powered by `edge-tts`.
- **Auto-Synced Word Captions:** Uses `faster-whisper` (`tiny`, `int8`) with FFmpeg audio decoding for minimal RAM usage.
- **Smart Aspect Ratio Cropping:** Automatically formats clips and images into 9:16 (1080×1920) at 30 fps.
- **Fast Caption Burning:** Uses FFmpeg directly instead of heavy MoviePy text overlays.

## Setup
1. Install [Python](https://www.python.org/) and [FFmpeg](https://ffmpeg.org/) (`winget install Gyan.FFmpeg`).
2. Clone this repository and enter the folder:
   ```powershell
   git clone <YOUR_GITHUB_REPO_URL>
   cd <REPO_NAME>
   ```
3. Create and activate a virtual environment (run on separate lines):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
4. Install the Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage
1. Add at least one background video (`.mp4`, `.mov`, `.mkv`) or image (`.jpg`, `.jpeg`, `.png`) to `backgrounds/`.
2. *(Optional)* Add background music (`.mp3`, `.wav`) to `music/`.
3. Edit the configuration at the top of `make_video.py`:
   - `SCRIPT_TEXT`: The narration script.
   - `VOICE`: Any `edge-tts` voice (default: `en-US-ChristopherNeural`).
   - `TARGET_SIZE`: Output resolution (default: `(1080, 1920)`).
   - `MAX_DURATION`: Maximum length in seconds (default: `60`).
   - `BG_MUSIC_VOLUME`: Background music volume multiplier (default: `0.12`).
4. Run the script:
   ```powershell
   python make_video.py
   ```
5. Find your generated video at `output/final_reel.mp4` (along with `voiceover.mp3` and `captions.srt`).

## Folder Structure
```text
.
├── backgrounds/      # Input background videos/images (gitignored)
├── music/            # Optional background music tracks (gitignored)
├── models/           # Cached faster-whisper model files (gitignored)
├── output/           # Generated voiceover, captions, and final MP4 (gitignored)
├── make_video.py     # Main pipeline script
├── requirements.txt  # Python dependencies
└── README.md
```

## Notes
- `edge-tts` requires an internet connection to synthesize speech; transcription and video rendering run locally.
- The first run downloads the `faster-whisper` `tiny` model into `models/`.
