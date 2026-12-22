import asyncio
import os
import random
import subprocess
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
SCRIPT_TEXT = """
Here is the truth about staying consistent online.
Most people quit after two weeks because they chase perfection instead of volume.
When you automate the boring parts like editing, captions, and voiceovers, you can focus purely on better ideas and hooks.
Drop a follow if you want to build smarter systems.
"""

VOICE = "en-US-ChristopherNeural"
TARGET_SIZE = (1080, 1920)
MAX_DURATION = 60
BG_MUSIC_VOLUME = 0.12

BASE_DIR = Path(__file__).parent
BG_DIR = BASE_DIR / "backgrounds"
MUSIC_DIR = BASE_DIR / "music"
OUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"

OUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

AUDIO_PATH = OUT_DIR / "voiceover.mp3"
SRT_PATH = OUT_DIR / "captions.srt"
OUTPUT_VIDEO = OUT_DIR / "final_reel.mp4"
# =================================================


async def generate_voiceover(text: str, voice: str, out_path: Path):
    print("1/4 Generating voiceover...")
    communicate = edge_tts.Communicate(text.strip(), voice)
    await communicate.save(str(out_path))


def format_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def generate_captions(audio_path: Path, srt_path: Path):
    print("2/4 Transcribing word-timed captions (saving model to D:\\video maker\\models)...")
    model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8",
        download_root=str(MODELS_DIR),
    )
    raw = subprocess.check_output(["ffmpeg", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], stderr=subprocess.DEVNULL)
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
    print(f"    Saved captions to {srt_path.name}")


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

    temp_video = OUT_DIR / "temp_no_subs.mp4"
    print("4/4 Rendering final MP4...")
    final_video.write_videofile(
        str(temp_video),
        fps=30,
        codec="libx264",
        audio_codec="aac",
        threads=4,
        preset="ultrafast",
        logger=None,
    )

    srt_escaped = str(SRT_PATH).replace("\\", "/").replace(":", "\\:")
    style = "FontName=Arial,FontSize=20,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=120"
    cmd = (
        f'ffmpeg -y -i "{temp_video}" -vf "subtitles=\'{srt_escaped}\':force_style=\'{style}\'" '
        f'-c:a copy "{OUTPUT_VIDEO}"'
    )
    os.system(cmd)
    print(f"\nDONE! Your video is ready at: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    asyncio.run(generate_voiceover(SCRIPT_TEXT, VOICE, AUDIO_PATH))
    generate_captions(AUDIO_PATH, SRT_PATH)
    build_video()
