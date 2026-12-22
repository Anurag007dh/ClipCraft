import asyncio
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path
import edge_tts
import numpy as np
from faster_whisper import WhisperModel
from moviepy import (
    VideoFileClip,
    ImageClip,
    AudioFileClip,
    CompositeAudioClip,
    concatenate_videoclips,
)

# ================= CONFIGURATION =================
DEFAULT_VOICE = "en-US-ChristopherNeural"  # Options: "en-IN-PrabhatNeural", "en-US-AriaNeural"
TARGET_SIZE = (1080, 1920)                 # 9:16 Vertical for Reels / Shorts
MAX_DURATION = 60                          # Cap at 60 seconds
BG_MUSIC_VOLUME = 0.12                     # Keeps music quiet under voiceover

BASE_DIR = Path(__file__).parent
BG_DIR = BASE_DIR / "backgrounds"
MUSIC_DIR = BASE_DIR / "music"
OUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"

OUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
AUDIO_PATH = OUT_DIR / "temp_voiceover.mp3"
SRT_PATH = OUT_DIR / "temp_captions.srt"
TEMP_VIDEO = OUT_DIR / "temp_no_subs.mp4"
OUTPUT_VIDEO = OUT_DIR / f"clipcraft_{TIMESTAMP}.mp4"
# =================================================


def get_script_from_user() -> str:
    print("\n=== ClipCraft — Paste your script below ===")
    print("When finished, type DONE on a new line and press Enter:\n")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "DONE":
            break
        lines.append(line)
    script = "\n".join(lines).strip()
    if not script:
        raise ValueError("Script cannot be empty. Please enter at least one sentence.")
    return script


async def generate_voiceover(text: str, voice: str, out_path: Path):
    print("\n1/4 Generating voiceover...")
    communicate = edge_tts.Communicate(text.strip(), voice)
    await communicate.save(str(out_path))


def format_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def generate_captions(audio_path: Path, srt_path: Path):
    print("2/4 Transcribing word-timed captions (local FFmpeg decode)...")
    model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8",
        download_root=str(MODELS_DIR),
    )
    raw = subprocess.check_output(
        ["ffmpeg", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        stderr=subprocess.DEVNULL,
    )
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    segments, _ = model.transcribe(audio, word_timestamps=True)

    lines = []
    idx = 1
    chunk = []
    chunk_start = None
    last_end = 0.0

    for segment in segments:
        for word in segment.words:
            if chunk_start is None:
                chunk_start = word.start
            chunk.append(word.word.strip())
            last_end = word.end
            if len(chunk) >= 3:
                lines.append(
                    f"{idx}\n{format_timestamp(chunk_start)} --> {format_timestamp(word.end)}\n{' '.join(chunk).upper()}\n"
                )
                idx += 1
                chunk = []
                chunk_start = None

    if chunk and chunk_start is not None:
        lines.append(
            f"{idx}\n{format_timestamp(chunk_start)} --> {format_timestamp(last_end)}\n{' '.join(chunk).upper()}\n"
        )

    srt_path.write_text("\n".join(lines), encoding="utf-8")


def resize_and_crop(clip, target_w, target_h):
    w, h = clip.size
    target_ratio = target_w / target_h
    clip_ratio = w / h

    if clip_ratio > target_ratio:
        new_h = target_h
        new_w = int(w * (target_h / h))
        clip = clip.resized((new_w, new_h))
        x_center = new_w / 2
        clip = clip.cropped(x1=x_center - target_w / 2, x2=x_center + target_w / 2, y1=0, y2=target_h)
    else:
        new_w = target_w
        new_h = int(h * (target_w / w))
        clip = clip.resized((new_w, new_h))
        y_center = new_h / 2
        clip = clip.cropped(x1=0, x2=target_w, y1=y_center - target_h / 2, y2=y_center + target_h / 2)
    return clip


def build_video():
    print("3/4 Assembling background visuals...")
    voice_clip = AudioFileClip(str(AUDIO_PATH))
    duration = min(voice_clip.duration, MAX_DURATION)
    voice_clip = voice_clip.subclipped(0, duration)

    media_files = [
        p for p in BG_DIR.iterdir()
        if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".jpg", ".jpeg", ".png"}
    ]
    if not media_files:
        raise FileNotFoundError(
            "Put at least one video (.mp4) or image (.jpg/.png) inside D:\\video maker\\backgrounds"
        )

    random.shuffle(media_files)
    clips = []
    total_len = 0.0
    i = 0

    while total_len < duration:
        f = media_files[i % len(media_files)]
        if f.suffix.lower() in {".mp4", ".mov", ".mkv"}:
            c = VideoFileClip(str(f)).without_audio()
            needed = duration - total_len
            if c.duration > needed:
                c = c.subclipped(0, needed)
        else:
            seg_len = min(4.0, duration - total_len)
            c = ImageClip(str(f)).with_duration(seg_len)

        c = resize_and_crop(c, TARGET_SIZE[0], TARGET_SIZE[1])
        clips.append(c)
        total_len += c.duration
        i += 1

    final_video = concatenate_videoclips(clips, method="compose").subclipped(0, duration)

    music_files = [p for p in MUSIC_DIR.iterdir() if p.suffix.lower() in {".mp3", ".wav"}]
    if music_files:
        bg_music = AudioFileClip(str(random.choice(music_files))).with_volume_scaled(BG_MUSIC_VOLUME)
        bg_music = bg_music.subclipped(0, min(bg_music.duration, duration))
        final_audio = CompositeAudioClip([voice_clip, bg_music])
    else:
        final_audio = voice_clip

    final_video = final_video.with_audio(final_audio)

    print("4/4 Rendering final MP4 & burning captions...")
    final_video.write_videofile(
        str(TEMP_VIDEO),
        fps=30,
        codec="libx264",
        audio_codec="aac",
        threads=4,
        preset="ultrafast",
        logger=None,
    )

    srt_escaped = str(SRT_PATH).replace("\\", "/").replace(":", "\\:")
    style = "FontName=Arial,FontSize=22,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,Outline=3,Alignment=2,MarginV=140"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(TEMP_VIDEO),
            "-vf", f"subtitles='{srt_escaped}':force_style='{style}'",
            "-c:a", "copy", str(OUTPUT_VIDEO),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    # Clean up temporary files
    for temp_file in (AUDIO_PATH, SRT_PATH, TEMP_VIDEO):
        if temp_file.exists():
            temp_file.unlink()

    print(f"\nDONE! Your video is ready at: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    script_text = get_script_from_user()
    asyncio.run(generate_voiceover(script_text, DEFAULT_VOICE, AUDIO_PATH))
    generate_captions(AUDIO_PATH, SRT_PATH)
    build_video()
