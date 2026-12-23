import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import numpy as np

# ================= CONFIGURATION =================
NUM_CLIPS = 25                # 25 punchy viral clips per stream
CLIP_DURATION = 45            # Fallback length (when DYNAMIC_CLIP_LENGTH = False)
DYNAMIC_CLIP_LENGTH = True    # Extend clips until the ongoing hype topic naturally stops
MIN_CLIP_DURATION = 18        # Tight minimum so fast funny moments stay punchy
MAX_CLIP_DURATION = 58        # Under 60s sweet spot for max YouTube Shorts completion rate
TOPIC_CONTINUE_RATIO = 1.18   # Slightly tighter so dead air gets cut out faster
TOPIC_QUIET_GAP_SECONDS = 3   # Cut quickly once the hype moment ends (was 5s)
MIN_HYPE_RATIO = 1.30         # Only keep genuine high-energy spikes
LEAD_IN_SECONDS = 3           # Fast 3s hook before the spike (was 8s — prevents swipe-away)
TAIL_OUT_SECONDS = 1.5        # Snappy ending for clean loops (was 3s)
MIN_GAP_SECONDS = 15          # Minimum gap between non-overlapping clips
ENABLE_CAPTIONS = False       # Auto-burn 2-word hype captions via local faster-whisper

# Layout & Visuals (9:16 True YouTube Shorts)
LAYOUT_MODE = "blur"          # "blur" = full gameplay visible over blurred 9:16 bg | "crop" = center-crop
TARGET_WIDTH = 1080           # 9:16 vertical width
TARGET_HEIGHT = 1080          # 9:16 vertical height (fills full phone screen)
TARGET_FPS = 60               # Output frame rate
VIDEO_PRESET = "veryfast"     # libx264 preset (fast, low RAM)
VIDEO_CRF = 22                # H.264 quality (18-28; lower = sharper, larger file)

# URL Download Settings (used when pasting a livestream link)
MAX_DOWNLOAD_HEIGHT = 1080    # Cap downloaded segment height (saves disk & RAM)
SECTION_PADDING_SECONDS = 3   # Extra buffer around each downloaded segment for exact cuts

# Audio & Hype Detection
SAMPLE_RATE = 16000           # Lightweight mono PCM sample rate for audio analysis
AUDIO_BITRATE = "128k"        # AAC audio bitrate
NORMALIZE_AUDIO = True        # Level clip audio to -14 LUFS (Shorts/Reels standard)
AUDIO_FADE_SECONDS = 0.10     # Ultra-fast fade so hooks hit immediately (was 0.25s)
SMOOTH_WINDOW_SECONDS = 2     # Tighter peak detection for sudden screams/laughs (was 3s)
BASELINE_WINDOW_SECONDS = 60  # Rolling local baseline window for surge detection

# Captions (used when ENABLE_CAPTIONS = True)
WHISPER_MODEL_SIZE = "tiny"   # "tiny" (fastest, lowest RAM) or "base"
CAPTION_WORDS_PER_LINE = 2    # 2 words at a time = fast, readable Shorts pacing


# Paths & Formats
SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".mov"}
MIN_FREE_DISK_GB = 1.0        # Warn if output drive free space is below this
BASE_DIR = Path(__file__).resolve().parent
STREAMS_DIR = BASE_DIR / "streams"
OUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
# =================================================


def ensure_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found in PATH. Install it with: winget install Gyan.FFmpeg"
        )


def is_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def sanitize_name(name: str, max_len: int = 60) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._")
    return cleaned or "livestream"


def get_ytdlp_cmd() -> list[str]:
    which = shutil.which("yt-dlp")
    if which:
        return [which]
    for candidate in (
        Path(sys.executable).with_name("yt-dlp.exe"),
        Path(sys.executable).with_name("yt-dlp"),
    ):
        if candidate.is_file():
            return [str(candidate)]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    raise RuntimeError(
        "yt-dlp is required for livestream URLs but is not installed.\n"
        "Install it in your venv with: pip install yt-dlp"
    )


def format_hhmmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_hhmmss_precise(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_bar(fraction: float, width: int = 20) -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = int(round(clamped * width))
    return "#" * filled + "-" * (width - filled)


def probe_media_info(video_path: Path) -> dict[str, Any]:
    """Read duration, dimensions, and audio stream presence via ffprobe."""
    info: dict[str, Any] = {"duration": None, "has_audio": True, "width": None, "height": None}
    if shutil.which("ffprobe") is None:
        return info

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,width,height",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return info

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return info

    raw_dur = data.get("format", {}).get("duration")
    if raw_dur is not None:
        try:
            dur = float(raw_dur)
            if dur > 0:
                info["duration"] = dur
        except (TypeError, ValueError):
            pass

    streams = data.get("streams", [])
    info["has_audio"] = any(s.get("codec_type") == "audio" for s in streams)
    for s in streams:
        if s.get("codec_type") == "video":
            info["width"] = s.get("width")
            info["height"] = s.get("height")
            break
    return info


def check_disk_space(target_dir: Path) -> None:
    try:
        free_gb = shutil.disk_usage(target_dir).free / (1024 ** 3)
        if free_gb < MIN_FREE_DISK_GB:
            print(f"    Warning: Low disk space ({free_gb:.2f} GB free) on {target_dir.drive or target_dir}.")
    except OSError:
        pass


def _read_exact(stream, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            break
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast O(N) centered moving average using cumulative sums."""
    n = arr.size
    if n == 0 or window <= 1:
        return arr.copy()
    w = min(window, n)
    left = w // 2
    right = w - left - 1
    padded = np.pad(arr.astype(np.float64), (left, right), mode="edge")
    csum = np.empty(padded.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    return ((csum[w:] - csum[:-w]) / w).astype(np.float32)


def extract_rms_energy(video_path: Path, expected_duration: float | None = None) -> tuple[np.ndarray, float]:
    """Stream mono 16kHz s16le PCM from FFmpeg and compute 1-second RMS energy."""
    print("1/3 Extracting audio...")
    bytes_per_sec = SAMPLE_RATE * 2  # 16-bit mono = 2 bytes per sample
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "s16le",
        "pipe:1",
    ]

    rms_values: list[float] = []
    total_samples = 0
    is_tty = sys.stdout.isatty()
    last_print = 0.0
    start_time = time.monotonic()

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            bufsize=bytes_per_sec,
        )
        assert proc.stdout is not None
        try:
            while True:
                raw = _read_exact(proc.stdout, bytes_per_sec)
                if not raw:
                    break
                usable_len = len(raw) - (len(raw) % 2)
                if usable_len == 0:
                    continue
                if usable_len != len(raw):
                    raw = raw[:usable_len]

                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                rms_values.append(float(np.sqrt(np.mean(samples * samples))))
                total_samples += samples.size

                now = time.monotonic()
                if is_tty and now - last_print >= 0.25:
                    elapsed_audio = total_samples / SAMPLE_RATE
                    if expected_duration and expected_duration > 0:
                        pct = min(100.0, (elapsed_audio / expected_duration) * 100.0)
                        line = (
                            f"\r    Scanning audio [{format_bar(pct / 100.0)}] "
                            f"{pct:5.1f}%  {format_hhmmss(elapsed_audio)} / {format_hhmmss(expected_duration)}"
                        )
                    else:
                        line = f"\r    Scanning audio... {format_hhmmss(elapsed_audio)}"
                    print(line, end="", flush=True)
                    last_print = now
        except BaseException:
            proc.kill()
            proc.wait()
            if is_tty:
                print()
            raise
        finally:
            proc.stdout.close()

        return_code = proc.wait()
        if return_code != 0:
            if is_tty:
                print()
            stderr_file.seek(0)
            err_msg = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"FFmpeg audio extraction failed (exit {return_code}): {err_msg or 'No audio stream found.'}"
            )

    audio_duration = total_samples / SAMPLE_RATE
    scan_secs = time.monotonic() - start_time
    if is_tty:
        print(
            f"\r    Scanned {format_hhmmss(audio_duration)} of audio in {scan_secs:.1f}s "
            f"({len(rms_values)} windows).{' ' * 20}"
        )
    else:
        print(f"    Scanned {format_hhmmss(audio_duration)} of audio in {scan_secs:.1f}s ({len(rms_values)} windows).")

    return np.asarray(rms_values, dtype=np.float32), audio_duration


def _find_topic_bounds(
    rms_values: np.ndarray,
    smooth_rms: np.ndarray,
    peak_idx: int,
    total_duration: float,
    baseline_rms: float,
    min_duration: float,
    max_duration: float,
    lead_in: float,
    tail_out: float,
    continue_ratio: float,
    quiet_gap_seconds: int,
) -> tuple[float, float]:
    """Expand backward and forward around a hype peak until the ongoing topic stops."""
    n = rms_values.size
    if baseline_rms <= 1e-6 or n <= 1:
        eff_dur = min(max(min_duration, 1.0), total_duration)
        start = max(0.0, min(float(peak_idx) - lead_in, total_duration - eff_dur))
        return start, min(total_duration, start + eff_dur)

    threshold = baseline_rms * continue_ratio
    quiet_patience = max(1, int(quiet_gap_seconds))

    # 1) Expand backward to catch the full buildup/topic start (at least lead_in seconds).
    anchor_start = max(0, peak_idx - int(round(lead_in)))
    last_active_start = anchor_start
    quiet_run = 0
    cursor = anchor_start - 1
    while cursor >= 0 and (peak_idx - cursor) < max_duration:
        if smooth_rms[cursor] >= threshold:
            last_active_start = cursor
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= quiet_patience:
                break
        cursor -= 1

    start_idx = max(0, last_active_start - 2) if last_active_start < anchor_start else anchor_start
    start_idx = min(start_idx, anchor_start)

    # 2) Expand forward until the hype topic stays quiet for quiet_patience seconds.
    last_active_end = peak_idx
    quiet_run = 0
    cursor = peak_idx + 1
    while cursor < n and (cursor - start_idx) < max_duration:
        if smooth_rms[cursor] >= threshold:
            last_active_end = cursor
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= quiet_patience:
                break
        cursor += 1

    start_sec = float(start_idx)
    end_sec = min(total_duration, float(last_active_end) + tail_out)

    # 3) Snap start/end gently to nearby quiet pauses so cuts feel natural (never mid-scream).
    start_lo = max(0, int(start_sec) - 2)
    start_hi = min(n - 1, max(start_lo, min(int(start_sec) + 2, max(0, peak_idx - 2))))
    if start_hi > start_lo:
        start_sec = float(start_lo + int(np.argmin(rms_values[start_lo : start_hi + 1])))

    end_lo = min(n - 1, max(peak_idx + 2, last_active_end))
    end_hi = min(n - 1, max(end_lo, min(int(end_sec) + 2, int(total_duration))))
    if end_hi > end_lo:
        snapped_end = float(end_lo + int(np.argmin(rms_values[end_lo : end_hi + 1]))) + 1.0
        end_sec = min(total_duration, snapped_end)

    # 4) Enforce min_duration and max_duration guardrails while keeping peak_idx inside.
    min_dur = min(float(min_duration), total_duration)
    max_dur = min(float(max_duration), total_duration)

    if end_sec - start_sec < min_dur:
        needed = min_dur - (end_sec - start_sec)
        add_after = min(needed, max(0.0, total_duration - end_sec))
        end_sec += add_after
        needed -= add_after
        if needed > 0:
            start_sec = max(0.0, start_sec - needed)

    if end_sec - start_sec > max_dur:
        end_sec = min(total_duration, start_sec + max_dur)
        if peak_idx >= end_sec:
            end_sec = min(total_duration, float(peak_idx) + tail_out)
            start_sec = max(0.0, end_sec - max_dur)

    return max(0.0, start_sec), min(total_duration, end_sec)


def find_hype_moments(
    rms_values: np.ndarray,
    total_duration: float,
    num_clips: int,
    clip_duration: float,
    lead_in: float,
    min_gap: float,
    dynamic_length: bool = DYNAMIC_CLIP_LENGTH,
    min_duration: float = MIN_CLIP_DURATION,
    max_duration: float = MAX_CLIP_DURATION,
    quiet_gap_seconds: int = TOPIC_QUIET_GAP_SECONDS,
) -> tuple[list[dict], float]:
    """Select top non-overlapping hype moments, extending until ongoing topics stop."""
    print("2/3 Finding top hype moments...")
    if rms_values.size == 0 or total_duration <= 0:
        raise ValueError("No audio energy data available to detect hype moments.")

    effective_duration = min(float(clip_duration), float(total_duration))
    max_start = max(0.0, float(total_duration) - effective_duration)

    active = rms_values[rms_values > 1e-6]
    baseline_rms = float(np.median(active)) if active.size > 0 else 0.0
    denom = baseline_rms if baseline_rms > 1e-6 else 1.0

    # Sustained energy reduces false positives from tiny 1-frame mic bumps/clicks.
    smooth_w = max(1, min(SMOOTH_WINDOW_SECONDS, rms_values.size))
    smooth_rms = _moving_average(rms_values, smooth_w)

    # Local surge boosts sudden excitement spikes relative to the surrounding minute.
    local_w = max(smooth_w, min(BASELINE_WINDOW_SECONDS, rms_values.size))
    local_baseline = _moving_average(rms_values, local_w)
    local_denom = np.maximum(local_baseline, denom * 0.5)
    local_surge = np.maximum(0.0, smooth_rms - local_baseline) / local_denom

    global_ratio = smooth_rms / denom
    hype_scores = (0.65 * global_ratio) + (0.35 * (1.0 + local_surge))
    ranked_indices = np.argsort(hype_scores)[::-1]

    half_w = smooth_w // 2
    selected: list[dict] = []

    for idx in ranked_indices:
        center = int(idx)
        # Skip flat/dead-air sections once all genuine hype moments are captured.
        if baseline_rms > 1e-6 and smooth_rms[center] < baseline_rms * MIN_HYPE_RATIO:
            if selected:
                continue

        win_lo = max(0, center - half_w)
        win_hi = min(rms_values.size, center + half_w + 1)
        peak_sec = float(win_lo + int(np.argmax(rms_values[win_lo:win_hi])))
        peak_idx = int(peak_sec)

        if dynamic_length:
            start_sec, end_sec = _find_topic_bounds(
                rms_values=rms_values,
                smooth_rms=smooth_rms,
                peak_idx=peak_idx,
                total_duration=total_duration,
                baseline_rms=baseline_rms,
                min_duration=min_duration,
                max_duration=max(min_duration, max_duration),
                lead_in=lead_in,
                tail_out=TAIL_OUT_SECONDS,
                continue_ratio=TOPIC_CONTINUE_RATIO,
                quiet_gap_seconds=quiet_gap_seconds,
            )
            clip_len = end_sec - start_sec
        else:
            start_sec = max(0.0, min(peak_sec - lead_in, max_start))
            end_sec = start_sec + effective_duration
            clip_len = effective_duration

        overlaps = any(
            not (end_sec + min_gap <= clip["start_seconds"] or start_sec >= clip["end_seconds"] + min_gap)
            for clip in selected
        )
        if overlaps:
            continue

        peak_rms = float(rms_values[peak_idx])
        peak_ratio = peak_rms / denom
        surge_db = 20.0 * float(np.log10(max(peak_rms, 1e-6) / denom)) if baseline_rms > 1e-6 else 0.0

        selected.append(
            {
                "rank_by_hype": len(selected) + 1,
                "start_seconds": round(start_sec, 2),
                "end_seconds": round(end_sec, 2),
                "duration_seconds": round(clip_len, 2),
                "peak_seconds": round(peak_sec, 2),
                "rms_energy": round(peak_rms, 6),
                "hype_ratio": round(peak_ratio, 2),
                "hype_score": round(float(hype_scores[center]), 2),
                "surge_db": round(surge_db, 1),
            }
        )
        if len(selected) >= num_clips:
            break

    selected.sort(key=lambda c: c["start_seconds"])
    for clip_num, clip in enumerate(selected, start=1):
        clip["clip_number"] = clip_num
        clip["filename"] = f"clip_{clip_num:02d}.mp4"
        clip["start_timestamp"] = format_hhmmss(clip["start_seconds"])
        clip["end_timestamp"] = format_hhmmss(clip["end_seconds"])
        clip["peak_timestamp"] = format_hhmmss(clip["peak_seconds"])

    return selected, baseline_rms


def load_whisper_model():
    """Lazily load faster-whisper once so all clips reuse the same model in RAM."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "ENABLE_CAPTIONS is True, but faster-whisper is not installed. "
            "Run: pip install faster-whisper"
        ) from exc

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"    Loading faster-whisper '{WHISPER_MODEL_SIZE}' model (CPU int8)...")
    return WhisperModel(
        WHISPER_MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        download_root=str(MODELS_DIR),
    )


def generate_segment_srt(
    whisper_model: Any,
    video_path: Path,
    start_seconds: float,
    duration_seconds: float,
    srt_path: Path,
) -> bool:
    """Transcribe only the clip's audio window (~1.4 MB in RAM) to an SRT file."""
    raw = subprocess.check_output(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{start_seconds:.3f}",
            "-i", str(video_path),
            "-t", f"{duration_seconds:.3f}",
            "-vn", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-",
        ],
        stderr=subprocess.DEVNULL,
    )
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        return False

    segments, _ = whisper_model.transcribe(audio, word_timestamps=True)
    lines: list[str] = []
    idx = 1
    chunk: list[str] = []
    chunk_start: float | None = None
    last_end = 0.0

    for segment in segments:
        words = getattr(segment, "words", None)
        if not words:
            continue
        for word in words:
            token = (word.word or "").strip()
            if not token or word.start is None or word.end is None:
                continue
            w_start = float(word.start)
            w_end = max(w_start, float(word.end))
            if chunk_start is None:
                chunk_start = w_start
            chunk.append(token)
            last_end = w_end
            if len(chunk) >= CAPTION_WORDS_PER_LINE and chunk_start is not None:
                lines.append(
                    f"{idx}\n{format_srt_timestamp(chunk_start)} --> {format_srt_timestamp(w_end)}\n{' '.join(chunk).upper()}\n"
                )
                idx += 1
                chunk = []
                chunk_start = None

    if chunk and chunk_start is not None:
        end_ts = max(chunk_start, last_end)
        lines.append(
            f"{idx}\n{format_srt_timestamp(chunk_start)} --> {format_srt_timestamp(end_ts)}\n{' '.join(chunk).upper()}\n"
        )

    if not lines:
        return False

    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def _build_subtitle_filter(srt_path: Path) -> str:
    srt_escaped = (
        str(srt_path)
        .replace("\\", "/")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )
    style = (
        "FontName=Arial,FontSize=24,Bold=1,"
        "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,"
        "BackColour=&H80000000,Outline=3,Shadow=1,Alignment=2,MarginV=90"
    )
    return f"subtitles='{srt_escaped}':force_style='{style}'"


def _build_audio_filter(duration_seconds: float, normalize_audio: bool) -> str | None:
    filters: list[str] = []
    if normalize_audio:
        filters.append("loudnorm=I=-14:TP=-1.5:LRA=11")
    fade_len = min(AUDIO_FADE_SECONDS, duration_seconds / 4.0)
    if fade_len >= 0.05:
        fade_out_start = max(0.0, duration_seconds - fade_len)
        filters.append(f"afade=t=in:st=0:d={fade_len:.3f}")
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_len:.3f}")
    return ",".join(filters) if filters else None


def export_clip(
    video_path: Path,
    output_path: Path,
    start_seconds: float,
    duration_seconds: float,
    layout_mode: str,
    normalize_audio: bool,
    srt_path: Path | None = None,
    progress_prefix: str = "",
) -> None:
    """Export a single square 1080x1080 clip in one atomic FFmpeg pass with live progress."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-ss", f"{start_seconds:.3f}",
        "-i", str(video_path),
        "-t", f"{duration_seconds:.3f}",
        "-progress", "pipe:1",
        "-nostats",
    ]

    if layout_mode == "blur":
        bg_w = max(2, (TARGET_WIDTH // 4) & ~1)
        bg_h = max(2, (TARGET_HEIGHT // 4) & ~1)
        fc = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
            f"crop={bg_w}:{bg_h},boxblur=8:2,"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=bilinear,"
            f"eq=brightness=-0.12[bg_out];"
            f"[fg]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease:flags=lanczos[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
        if srt_path is not None:
            fc += f",{_build_subtitle_filter(srt_path)}"
        fc += "[vout]"
        cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-map", "0:a:0"])
    else:
        vf = (
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},setsar=1"
        )
        if srt_path is not None:
            vf += f",{_build_subtitle_filter(srt_path)}"
        cmd.extend(["-vf", vf, "-map", "0:v:0", "-map", "0:a:0"])

    af = _build_audio_filter(duration_seconds, normalize_audio)
    if af:
        cmd.extend(["-af", af])

    temp_output = output_path.with_name(f"{output_path.stem}.tmp.mp4")
    cmd.extend(
        [
            "-r", str(TARGET_FPS),
            "-c:v", "libx264",
            "-preset", VIDEO_PRESET,
            "-crf", str(VIDEO_CRF),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", AUDIO_BITRATE,
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            str(temp_output),
        ]
    )

    is_tty = sys.stdout.isatty()
    duration_us = max(1.0, duration_seconds * 1_000_000.0)
    last_print = 0.0
    speed_str = ""

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key == "speed":
                    speed_str = val.strip()
                elif key == "out_time_us":
                    try:
                        pct = min(100.0, (float(val) / duration_us) * 100.0)
                    except ValueError:
                        continue
                    now = time.monotonic()
                    if is_tty and now - last_print >= 0.2:
                        extra = f" ({speed_str})" if speed_str and speed_str != "N/A" else ""
                        print(f"\r{progress_prefix} [{format_bar(pct / 100.0, 14)}] {pct:5.1f}%{extra}", end="", flush=True)
                        last_print = now
        except BaseException:
            proc.kill()
            proc.wait()
            if temp_output.exists():
                temp_output.unlink()
            if is_tty:
                print()
            raise
        finally:
            proc.stdout.close()

        return_code = proc.wait()
        if return_code != 0:
            if temp_output.exists():
                temp_output.unlink()
            if is_tty:
                print()
            stderr_file.seek(0)
            err_msg = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg clip export failed for {output_path.name}: {err_msg}")

    temp_output.replace(output_path)
    if is_tty:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"\r{progress_prefix} [{format_bar(1.0, 14)}] 100.0%  ({size_mb:.1f} MB){' ' * 8}")


def fetch_url_metadata(url: str, ytdlp_cmd: list[str]) -> dict:
    """Fetch basic stream info without downloading video."""
    result = subprocess.run(
        [
            *ytdlp_cmd,
            "--no-playlist",
            "--dump-single-json",
            "--skip-download",
            url,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        err = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Could not fetch stream info for URL:\n{err}")
    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("yt-dlp returned invalid metadata JSON.") from exc

    if info.get("is_live"):
        raise RuntimeError(
            "This link is a currently active live broadcast. Wait until the stream ends "
            "and paste the finished VOD / replay link."
        )
    return info


def download_url_audio(url: str, ytdlp_cmd: list[str], temp_dir: Path) -> Path:
    """Download only the lightweight audio track (~100-250 MB instead of 10-20 GB)."""
    print("    Downloading audio-only track for fast low-RAM analysis...")
    output_template = temp_dir / "source_audio.%(ext)s"
    cmd = [
        *ytdlp_cmd,
        "--no-playlist",
        "-f", "bestaudio[ext=m4a]/bestaudio/best",
        "--newline",
        "-o", str(output_template),
        url,
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError("Failed to download audio track via yt-dlp.")

    matches = [
        p for p in temp_dir.glob("source_audio.*")
        if p.is_file() and p.suffix.lower() not in {".part", ".ytdl"}
    ]
    if not matches:
        raise RuntimeError("Audio download completed, but no audio file was found.")
    return matches[0]


def download_url_section(
    url: str,
    ytdlp_cmd: list[str],
    section_start: float,
    section_end: float,
    temp_dir: Path,
    clip_index: int,
) -> Path:
    """Download only a single short video window directly from the livestream URL."""
    stem = f"seg_{clip_index:02d}"
    for stale in temp_dir.glob(f"{stem}.*"):
        if stale.is_file():
            stale.unlink()

    section_spec = f"*{format_hhmmss_precise(section_start)}-{format_hhmmss_precise(section_end)}"
    output_template = temp_dir / f"{stem}.%(ext)s"
    fmt = f"bestvideo[height<={MAX_DOWNLOAD_HEIGHT}]+bestaudio/best[height<={MAX_DOWNLOAD_HEIGHT}]/best"
    cmd = [
        *ytdlp_cmd,
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--download-sections", section_spec,
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", str(output_template),
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"yt-dlp section download failed ({section_spec}).")

    matches = [
        p for p in temp_dir.glob(f"{stem}.*")
        if p.is_file() and p.suffix.lower() not in {".part", ".ytdl"}
    ]
    if not matches:
        raise RuntimeError(f"Segment download finished, but no file was created for {section_spec}.")
    return matches[0]


def _write_metadata_and_summary(
    clips_dir: Path,
    clips: list[dict],
    total_duration: float,
    baseline_rms: float,
    source_meta: dict,
    config_meta: dict,
    exported_count: int,
    skipped_count: int,
    failed_count: int = 0,
) -> None:
    log_path = clips_dir / "timestamps.json"
    metadata = {
        **source_meta,
        "stream_duration_seconds": round(total_duration, 2),
        "stream_duration_timestamp": format_hhmmss(total_duration),
        "baseline_rms": round(baseline_rms, 6),
        "config": config_meta,
        "clips": clips,
    }
    log_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n--- Summary ---")
    for clip in clips:
        status = f"  {clip['filename']}"
        if clip.get("error"):
            print(f"{status}  FAILED ({clip['error'][:60]})")
            continue
        print(
            f"{status}  {clip['start_timestamp']}-{clip['end_timestamp']} ({clip['duration_seconds']:>5.1f}s)  "
            f"peak {clip['peak_timestamp']}  {clip['hype_ratio']:>5.2f}x (+{clip['surge_db']:>4.1f} dB)  "
            f"{clip.get('file_size_mb', 0):>5.1f} MB  [#{clip['rank_by_hype']} hype]"
        )
    parts = [f"{exported_count} exported", f"{skipped_count} skipped"]
    if failed_count:
        parts.append(f"{failed_count} failed")
    print(f"\nDONE! {', '.join(parts)} -> {clips_dir}")
    print(f"Timestamps saved to: {log_path}")


def _export_selected_clips_local(
    video_path: Path,
    clips_dir: Path,
    clips: list[dict],
    layout_mode: str,
    normalize_audio: bool,
    enable_captions: bool,
    overwrite: bool,
    whisper_model,
) -> tuple[int, int, object]:
    if enable_captions and whisper_model is None:
        whisper_model = load_whisper_model()

    total = len(clips)
    exported_count = 0
    skipped_count = 0

    for i, clip in enumerate(clips, start=1):
        out_path = clips_dir / clip["filename"]
        prefix = f"3/3 Exporting clip {i}/{total} -> {clip['filename']}"
        range_info = (
            f"[{clip['start_timestamp']} - {clip['end_timestamp']}, "
            f"peak {clip['peak_timestamp']}, {clip['hype_ratio']}x / +{clip['surge_db']} dB]"
        )

        if out_path.exists() and not overwrite:
            clip["file_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
            print(f"{prefix} (already exists, skipping — use --overwrite to rebuild)")
            skipped_count += 1
            continue

        if not sys.stdout.isatty():
            print(f"{prefix} {range_info}")

        srt_path: Path | None = None
        try:
            if enable_captions and whisper_model is not None:
                candidate_srt = out_path.with_suffix(".srt")
                if generate_segment_srt(
                    whisper_model,
                    video_path,
                    clip["start_seconds"],
                    clip["duration_seconds"],
                    candidate_srt,
                ):
                    srt_path = candidate_srt

            export_clip(
                video_path=video_path,
                output_path=out_path,
                start_seconds=clip["start_seconds"],
                duration_seconds=clip["duration_seconds"],
                layout_mode=layout_mode,
                normalize_audio=normalize_audio,
                srt_path=srt_path,
                progress_prefix=prefix,
            )
            clip["file_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
            exported_count += 1
        finally:
            if srt_path is not None and srt_path.exists():
                srt_path.unlink()

    return exported_count, skipped_count, whisper_model


def process_stream(
    video_path: Path,
    num_clips: int,
    clip_duration: float,
    lead_in: float,
    min_gap: float,
    layout_mode: str,
    normalize_audio: bool,
    enable_captions: bool,
    overwrite: bool,
    dynamic_length: bool = DYNAMIC_CLIP_LENGTH,
    min_duration: float = MIN_CLIP_DURATION,
    max_duration: float = MAX_CLIP_DURATION,
    quiet_gap_seconds: int = TOPIC_QUIET_GAP_SECONDS,
    whisper_model=None,
):
    clips_dir = OUT_DIR / f"{video_path.stem}_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(clips_dir)

    size_gb = video_path.stat().st_size / (1024 ** 3)
    mode_label = f"dynamic ({min_duration:.0f}-{max_duration:.0f}s)" if dynamic_length else f"fixed ({clip_duration:.0f}s)"
    print(f"\n=== ClipCraft — {video_path.name} ({size_gb:.2f} GB) ===")
    print(f"    Output folder: {clips_dir}")
    print(f"    Layout: {layout_mode} ({TARGET_WIDTH}x{TARGET_HEIGHT} @ {TARGET_FPS}fps) | Length: {mode_label} | Audio norm: {normalize_audio} | Captions: {enable_captions}")

    media_info = probe_media_info(video_path)
    if not media_info["has_audio"]:
        raise RuntimeError(f"No audio track found in {video_path.name}; hype detection requires audio.")

    rms_values, audio_duration = extract_rms_energy(video_path, media_info["duration"])
    total_duration = (
        min(media_info["duration"], audio_duration)
        if media_info["duration"]
        else audio_duration
    )

    clips, baseline_rms = find_hype_moments(
        rms_values=rms_values,
        total_duration=total_duration,
        num_clips=num_clips,
        clip_duration=clip_duration,
        lead_in=lead_in,
        min_gap=min_gap,
        dynamic_length=dynamic_length,
        min_duration=min_duration,
        max_duration=max_duration,
        quiet_gap_seconds=quiet_gap_seconds,
    )
    print(
        f"    Selected {len(clips)} clip(s) "
        f"(baseline RMS: {baseline_rms:.5f}, target: {num_clips})."
    )
    if len(clips) < num_clips:
        print(
            f"    Note: Only {len(clips)} non-overlapping hype topic(s) fit with "
            f"{min_gap:.0f}s minimum gap."
        )

    exported_count, skipped_count, whisper_model = _export_selected_clips_local(
        video_path=video_path,
        clips_dir=clips_dir,
        clips=clips,
        layout_mode=layout_mode,
        normalize_audio=normalize_audio,
        enable_captions=enable_captions,
        overwrite=overwrite,
        whisper_model=whisper_model,
    )

    _write_metadata_and_summary(
        clips_dir=clips_dir,
        clips=clips,
        total_duration=total_duration,
        baseline_rms=baseline_rms,
        source_meta={
            "source_video": str(video_path),
            "source_resolution": (
                f"{media_info['width']}x{media_info['height']}"
                if media_info["width"] and media_info["height"]
                else None
            ),
        },
        config_meta={
            "num_clips_requested": num_clips,
            "num_clips_exported": len(clips),
            "dynamic_clip_length": dynamic_length,
            "clip_duration_seconds": clip_duration,
            "min_clip_duration_seconds": min_duration,
            "max_clip_duration_seconds": max_duration,
            "topic_continue_ratio": TOPIC_CONTINUE_RATIO,
            "topic_quiet_gap_seconds": quiet_gap_seconds,
            "lead_in_seconds": lead_in,
            "tail_out_seconds": TAIL_OUT_SECONDS,
            "min_gap_seconds": min_gap,
            "layout_mode": layout_mode,
            "target_resolution": f"{TARGET_WIDTH}x{TARGET_HEIGHT}",
            "target_fps": TARGET_FPS,
            "audio_normalized": normalize_audio,
            "audio_fade_seconds": AUDIO_FADE_SECONDS,
            "smooth_window_seconds": SMOOTH_WINDOW_SECONDS,
            "baseline_window_seconds": BASELINE_WINDOW_SECONDS,
            "captions_enabled": enable_captions,
        },
        exported_count=exported_count,
        skipped_count=skipped_count,
    )
    return whisper_model


def process_url(
    url: str,
    num_clips: int,
    clip_duration: float,
    lead_in: float,
    min_gap: float,
    layout_mode: str,
    normalize_audio: bool,
    enable_captions: bool,
    overwrite: bool,
    dynamic_length: bool = DYNAMIC_CLIP_LENGTH,
    min_duration: float = MIN_CLIP_DURATION,
    max_duration: float = MAX_CLIP_DURATION,
    quiet_gap_seconds: int = TOPIC_QUIET_GAP_SECONDS,
    whisper_model=None,
):
    ytdlp_cmd = get_ytdlp_cmd()
    print(f"\n=== ClipCraft — Fetching stream info ===")
    info = fetch_url_metadata(url, ytdlp_cmd)
    title = info.get("title") or info.get("id") or "livestream"
    folder_name = sanitize_name(title)
    reported_duration = info.get("duration")

    clips_dir = OUT_DIR / f"{folder_name}_clips"
    temp_dir = clips_dir / "_tmp"
    clips_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(clips_dir)

    mode_label = f"dynamic ({min_duration:.0f}-{max_duration:.0f}s)" if dynamic_length else f"fixed ({clip_duration:.0f}s)"
    print(f"    Title: {title}")
    if reported_duration:
        print(f"    Duration: {format_hhmmss(float(reported_duration))}")
    print(f"    Output folder: {clips_dir}")
    print(f"    Layout: {layout_mode} ({TARGET_WIDTH}x{TARGET_HEIGHT} @ {TARGET_FPS}fps) | Length: {mode_label} | Audio norm: {normalize_audio} | Captions: {enable_captions}")

    exported_count = 0
    skipped_count = 0
    failed_count = 0

    try:
        audio_path = download_url_audio(url, ytdlp_cmd, temp_dir)
        audio_mb = audio_path.stat().st_size / (1024 * 1024)
        print(f"    Audio track downloaded ({audio_mb:.1f} MB).")

        rms_values, audio_duration = extract_rms_energy(
            audio_path,
            float(reported_duration) if reported_duration else None,
        )
        total_duration = (
            min(float(reported_duration), audio_duration)
            if reported_duration
            else audio_duration
        )

        # Free disk space right away before downloading video segments.
        audio_path.unlink(missing_ok=True)

        clips, baseline_rms = find_hype_moments(
            rms_values=rms_values,
            total_duration=total_duration,
            num_clips=num_clips,
            clip_duration=clip_duration,
            lead_in=lead_in,
            min_gap=min_gap,
            dynamic_length=dynamic_length,
            min_duration=min_duration,
            max_duration=max_duration,
            quiet_gap_seconds=quiet_gap_seconds,
        )
        print(
            f"    Selected {len(clips)} clip(s) "
            f"(baseline RMS: {baseline_rms:.5f}, target: {num_clips})."
        )
        if len(clips) < num_clips:
            print(
                f"    Note: Only {len(clips)} non-overlapping hype topic(s) fit with "
                f"{min_gap:.0f}s minimum gap."
            )

        if enable_captions and whisper_model is None:
            whisper_model = load_whisper_model()

        total = len(clips)
        for i, clip in enumerate(clips, start=1):
            out_path = clips_dir / clip["filename"]
            prefix = f"3/3 Exporting clip {i}/{total} -> {clip['filename']} ({clip['duration_seconds']:.0f}s)"

            if out_path.exists() and not overwrite:
                clip["file_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
                print(f"{prefix} (already exists, skipping — use --overwrite to rebuild)")
                skipped_count += 1
                continue

            sec_start = max(0.0, clip["start_seconds"] - SECTION_PADDING_SECONDS)
            sec_end = min(total_duration, clip["end_seconds"] + SECTION_PADDING_SECONDS)
            trim_start = clip["start_seconds"] - sec_start

            seg_path: Path | None = None
            srt_path: Path | None = None
            try:
                print(
                    f"    Downloading segment {i}/{total} "
                    f"({format_hhmmss(sec_start)} - {format_hhmmss(sec_end)})..."
                )
                seg_path = download_url_section(
                    url=url,
                    ytdlp_cmd=ytdlp_cmd,
                    section_start=sec_start,
                    section_end=sec_end,
                    temp_dir=temp_dir,
                    clip_index=i,
                )

                if enable_captions and whisper_model is not None:
                    candidate_srt = temp_dir / f"seg_{i:02d}.srt"
                    if generate_segment_srt(
                        whisper_model,
                        seg_path,
                        trim_start,
                        clip["duration_seconds"],
                        candidate_srt,
                    ):
                        srt_path = candidate_srt

                export_clip(
                    video_path=seg_path,
                    output_path=out_path,
                    start_seconds=trim_start,
                    duration_seconds=clip["duration_seconds"],
                    layout_mode=layout_mode,
                    normalize_audio=normalize_audio,
                    srt_path=srt_path,
                    progress_prefix=prefix,
                )
                clip["file_size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
                exported_count += 1
            except Exception as exc:
                clip["error"] = str(exc)
                failed_count += 1
                print(f"    Warning: Clip {i}/{total} failed: {exc}")
            finally:
                if seg_path is not None and seg_path.exists():
                    seg_path.unlink(missing_ok=True)
                if srt_path is not None and srt_path.exists():
                    srt_path.unlink(missing_ok=True)

        _write_metadata_and_summary(
            clips_dir=clips_dir,
            clips=clips,
            total_duration=total_duration,
            baseline_rms=baseline_rms,
            source_meta={
                "source_url": info.get("webpage_url") or url,
                "stream_title": title,
            },
            config_meta={
                "num_clips_requested": num_clips,
                "num_clips_exported": exported_count,
                "dynamic_clip_length": dynamic_length,
                "clip_duration_seconds": clip_duration,
                "min_clip_duration_seconds": min_duration,
                "max_clip_duration_seconds": max_duration,
                "topic_continue_ratio": TOPIC_CONTINUE_RATIO,
                "topic_quiet_gap_seconds": quiet_gap_seconds,
                "lead_in_seconds": lead_in,
                "tail_out_seconds": TAIL_OUT_SECONDS,
                "min_gap_seconds": min_gap,
                "layout_mode": layout_mode,
                "target_resolution": f"{TARGET_WIDTH}x{TARGET_HEIGHT}",
                "target_fps": TARGET_FPS,
                "max_download_height": MAX_DOWNLOAD_HEIGHT,
                "audio_normalized": normalize_audio,
                "audio_fade_seconds": AUDIO_FADE_SECONDS,
                "smooth_window_seconds": SMOOTH_WINDOW_SECONDS,
                "baseline_window_seconds": BASELINE_WINDOW_SECONDS,
                "captions_enabled": enable_captions,
            },
            exported_count=exported_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return whisper_model


def discover_streams(cli_input: str | None) -> list[Path]:
    STREAMS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if cli_input:
        path = Path(cli_input).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        return [path]

    files = sorted(
        p for p in STREAMS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No video files (.mp4, .mkv, .mov) found in: {STREAMS_DIR}")
        print("Paste a livestream URL when prompted, drop a video into streams/, or run:")
        print('  python make_video.py "https://www.youtube.com/watch?v=VIDEO_ID"')
    return files


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass

    parser = argparse.ArgumentParser(
        description="ClipCraft — Paste a livestream link (or local video) to extract 15-20 square 1080x1080 clips."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Livestream URL (YouTube/Twitch/etc.) or local video path. Prompts if omitted.",
    )
    parser.add_argument("--num-clips", type=int, default=NUM_CLIPS, help="Number of clips to extract (default: 18).")
    parser.add_argument("--duration", type=float, default=CLIP_DURATION, help="Fallback fixed length in seconds (with --fixed-duration).")
    parser.add_argument("--min-duration", type=float, default=MIN_CLIP_DURATION, help="Minimum dynamic clip length in seconds.")
    parser.add_argument("--max-duration", type=float, default=MAX_CLIP_DURATION, help="Maximum dynamic clip length in seconds.")
    parser.add_argument("--quiet-gap", type=int, default=TOPIC_QUIET_GAP_SECONDS, help="Quiet seconds needed to end an ongoing topic.")
    parser.add_argument(
        "--fixed-duration",
        action="store_true",
        help="Disable dynamic topic-length clipping and use exact --duration.",
    )
    parser.add_argument("--lead-in", type=float, default=LEAD_IN_SECONDS, help="Minimum seconds before peak.")
    parser.add_argument("--min-gap", type=float, default=MIN_GAP_SECONDS, help="Minimum gap between clips.")
    parser.add_argument(
        "--layout",
        choices=("crop", "blur"),
        default=LAYOUT_MODE,
        help="1:1 framing: 'blur' (full visual over blurred background) or 'crop' (center-crop).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable -14 LUFS audio normalization.",
    )
    parser.add_argument(
        "--captions",
        action="store_true",
        default=ENABLE_CAPTIONS,
        help="Enable single-pass faster-whisper word-timed captions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-export clips even if clip_XX.mp4 already exists.",
    )
    args = parser.parse_args()

    if (
        args.num_clips < 1
        or args.duration <= 0
        or args.min_duration <= 0
        or args.max_duration < args.min_duration
        or args.quiet_gap < 1
        or args.lead_in < 0
        or args.min_gap < 0
    ):
        parser.error("Invalid duration/gap options (check num-clips >= 1, min-duration <= max-duration, quiet-gap >= 1).")

    ensure_ffmpeg_available()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STREAMS_DIR.mkdir(parents=True, exist_ok=True)

    user_input = args.input
    if not user_input and sys.stdin.isatty():
        entered = input(
            "\nPaste livestream URL (or press Enter to scan streams/ folder): "
        ).strip().strip('"').strip("'")
        user_input = entered or None

    dynamic_length = DYNAMIC_CLIP_LENGTH and not args.fixed_duration
    whisper_model = None
    try:
        if user_input and is_url(user_input):
            process_url(
                url=user_input,
                num_clips=args.num_clips,
                clip_duration=args.duration,
                lead_in=args.lead_in,
                min_gap=args.min_gap,
                layout_mode=args.layout,
                normalize_audio=NORMALIZE_AUDIO and not args.no_normalize,
                enable_captions=args.captions,
                overwrite=args.overwrite,
                dynamic_length=dynamic_length,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                quiet_gap_seconds=args.quiet_gap,
                whisper_model=whisper_model,
            )
            return 0

        streams = discover_streams(user_input)
        if not streams:
            return 0

        for stream in streams:
            whisper_model = process_stream(
                video_path=stream,
                num_clips=args.num_clips,
                clip_duration=args.duration,
                lead_in=args.lead_in,
                min_gap=args.min_gap,
                layout_mode=args.layout,
                normalize_audio=NORMALIZE_AUDIO and not args.no_normalize,
                enable_captions=args.captions,
                overwrite=args.overwrite,
                dynamic_length=dynamic_length,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                quiet_gap_seconds=args.quiet_gap,
                whisper_model=whisper_model,
            )
    except KeyboardInterrupt:
        print("\nInterrupted by user. Partial clips were safely discarded; re-run to resume.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
