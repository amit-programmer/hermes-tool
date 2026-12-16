"""
File: services/video_analyzer.py
Lightweight CPU-safe Video & Audio Analyzer:
- Audio: Whisper-Tiny (faster-whisper CTranslate2 INT8) via ffmpeg 16kHz mono clip (capped at 60s)
- Visual: OpenCV VideoCapture sampling 1 frame every 2s, max 6 frames, resized <= 384px
- Reuse: runs services.image_analyzer.analyze_image_pil_and_bgr() on each frame
- Limits: max 50MB video, max 60s duration, max 6 frames, 384px max frame dimension
"""
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from services.image_analyzer import analyze_image_pil_and_bgr, make_media_thumbnail_b64

try:
    import cv2
except Exception:
    cv2 = None

logger = logging.getLogger("somi.video")

MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_VIDEO_SEC = 60.0
FRAME_INTERVAL_SEC = 2.0
MAX_FRAMES = 6
FRAME_MAX_DIM = 384

_MODEL_DIR = (
    "/data/models/whisper"
    if (os.path.exists("/data") and os.access("/data", os.W_OK))
    else os.path.abspath("./models/whisper")
)
_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_load_failed = False


def _get_whisper_model():
    """Lazy-load Whisper-Tiny INT8 CPU model once; returns None if library unavailable."""
    global _whisper_model, _whisper_load_failed
    if _whisper_model is not None or _whisper_load_failed:
        return _whisper_model
    with _whisper_lock:
        if _whisper_model is not None or _whisper_load_failed:
            return _whisper_model
        try:
            from faster_whisper import WhisperModel

            os.makedirs(_MODEL_DIR, exist_ok=True)
            _whisper_model = WhisperModel(
                "tiny",
                device="cpu",
                compute_type="int8",
                cpu_threads=int(os.getenv("CPU_THREADS", "2")),
                download_root=_MODEL_DIR,
            )
            logger.info("Whisper-Tiny INT8 CPU loaded for audio/video transcription.")
        except Exception as err:
            logger.warning(f"Whisper-Tiny unavailable ({err}); falling back to metadata/visual only.")
            _whisper_load_failed = True
        return _whisper_model


def _transcribe_detailed(audio_path: str) -> Dict[str, Any]:
    """Run Whisper-Tiny transcription returning transcript, language, and timestamped segments."""
    model = _get_whisper_model()
    if model is None or not audio_path or not os.path.exists(audio_path):
        return {"transcript": "", "language": "unknown", "segments": []}
    try:
        raw_segs, info = model.transcribe(audio_path, beam_size=1, vad_filter=True)
        segs_out = []
        parts = []
        for seg in raw_segs:
            txt = (getattr(seg, "text", "") or "").strip()
            if txt:
                parts.append(txt)
                segs_out.append(
                    {
                        "start": round(float(getattr(seg, "start", 0.0)), 1),
                        "end": round(float(getattr(seg, "end", 0.0)), 1),
                        "text": txt,
                    }
                )
        lang = getattr(info, "language", "unknown") or "unknown"
        return {
            "transcript": " ".join(parts).strip()[:4000],
            "language": lang,
            "segments": segs_out[:40],
        }
    except Exception as err:
        logger.warning(f"Whisper transcription warning: {err}")
        return {"transcript": "", "language": "unknown", "segments": []}


def _transcribe_wav_or_audio_file(audio_path: str) -> str:
    """Backward-compatible wrapper returning plain transcript text."""
    return _transcribe_detailed(audio_path)["transcript"]


def _extract_audio_details(video_path: str) -> Tuple[str, str, str, List[Dict[str, Any]]]:
    """Extract up to 60s mono 16kHz WAV with ffmpeg and transcribe via Whisper-Tiny."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return "", "ffmpeg missing", "unknown", []

    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            wav_path = tf.name
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            video_path,
            "-t",
            str(int(MAX_VIDEO_SEC)),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            wav_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1000:
            return "", "no audio track", "unknown", []
        det = _transcribe_detailed(wav_path)
        tr = det["transcript"]
        return tr, ("transcribed" if tr else "no speech detected"), det["language"], det["segments"]
    except Exception as err:
        logger.warning(f"Audio extract failed: {err}")
        return "", f"audio extract error: {err}", "unknown", []
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except OSError:
                pass


def _extract_audio_transcript(video_path: str) -> Tuple[str, str]:
    tr, st, _, _ = _extract_audio_details(video_path)
    return tr, st


def _resize_pil_max_dim(pil_img: Image.Image, max_dim: int = FRAME_MAX_DIM) -> Image.Image:
    w, h = pil_img.size
    if max(w, h) <= max_dim:
        return pil_img
    ratio = max_dim / float(max(w, h))
    return pil_img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)


def _sample_video_frames(video_path: str) -> Tuple[List[Dict[str, Any]], float, str]:
    """
    Sample 1 frame every 2 seconds (max 6 frames, within first 60s), resize <= 384px,
    and extract OCR + color + shape facts for each frame.
    """
    if cv2 is None:
        return [], 0.0, ""

    cap = cv2.VideoCapture(video_path)
    if not cap or not cap.isOpened():
        return [], 0.0, ""

    frames_out: List[Dict[str, Any]] = []
    rep_thumb_b64 = ""
    duration_sec = 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps > 0.1 and total_frames > 0:
            duration_sec = min(MAX_VIDEO_SEC, total_frames / fps)
        else:
            duration_sec = 10.0

        # Sample at t = 0, 2, 4, ... capped at MAX_FRAMES and duration_sec
        timestamps: List[float] = []
        t = 0.0
        while t <= max(0.0, duration_sec - 0.1) and len(timestamps) < MAX_FRAMES:
            timestamps.append(round(t, 2))
            t += FRAME_INTERVAL_SEC
        if not timestamps:
            timestamps = [0.0]

        rep_idx = len(timestamps) // 2
        for idx, ts in enumerate(timestamps, start=1):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_frame = _resize_pil_max_dim(Image.fromarray(rgb), FRAME_MAX_DIM)
            facts = analyze_image_pil_and_bgr(pil_frame, bgr)
            thumb_uri = make_media_thumbnail_b64(pil_frame, max_dim=FRAME_MAX_DIM)
            frames_out.append({"index": idx, "time_s": ts, "facts": facts, "thumb_b64": thumb_uri})
            if (idx - 1) == rep_idx or not rep_thumb_b64:
                rep_thumb_b64 = thumb_uri
    finally:
        cap.release()

    return frames_out, round(duration_sec, 1), rep_thumb_b64


def analyze_video_file(video_path: str, filename: str = "video.mp4") -> Dict[str, Any]:
    """
    Analyze a video file path into compact [VIDEO FACTS] (Whisper-Tiny audio + up to 6 OCR frames).
    Returns dict with keys: extracted_text, summary, metadata, thumbnail_b64.
    """
    if not video_path or not os.path.exists(video_path):
        return {
            "extracted_text": f"[VIDEO FACTS]\nfilename: {filename}\nerror: file not found",
            "summary": "Video file not found",
            "metadata": {"media_type": "Video", "error": "file not found"},
            "thumbnail_b64": "",
        }

    transcript, audio_status, audio_lang, audio_segments = _extract_audio_details(video_path)
    frame_records, duration_sec, rep_thumb_b64 = _sample_video_frames(video_path)

    lines = [
        "[VIDEO FACTS]",
        f"filename: {filename} | duration: {duration_sec}s (capped 60s) | frames sampled: {len(frame_records)} (max {FRAME_MAX_DIM}px)",
        f"audio text ({audio_lang}): {transcript or audio_status}",
    ]
    for rec in frame_records:
        f = rec["facts"]
        txt_val = f.get("text") or "koi text nahi"
        lines.append(
            f"frame {rec['index']} ({rec['time_s']}s): text: {txt_val} | bg: {f.get('background', 'unknown')} | "
            f"text color: {f.get('text_color', 'unknown')} | shape: {f.get('shape', 'unknown')}"
        )

    if not frame_records:
        lines.append("frames: OpenCV frame sampling unavailable or unreadable codec.")

    extracted_text = "\n".join(lines)
    summary = f"Video ({duration_sec}s, {len(frame_records)} frames, audio={audio_status})"
    return {
        "extracted_text": extracted_text,
        "summary": summary,
        "metadata": {
            "media_type": "Video",
            "duration_sec": duration_sec,
            "frames_sampled": len(frame_records),
            "audio_status": audio_status,
            "audio_language": audio_lang,
        },
        "transcript": transcript,
        "audio_language": audio_lang,
        "segments": audio_segments,
        "frame_records": frame_records,
        "thumbnail_b64": rep_thumb_b64,
    }


def analyze_video_bytes(file_bytes: bytes, filename: str = "video.mp4") -> Dict[str, Any]:
    """Analyze uploaded video bytes using a temp file and clean up immediately."""
    if len(file_bytes) > MAX_VIDEO_BYTES:
        mb = len(file_bytes) / (1024 * 1024)
        return {
            "extracted_text": f"[VIDEO FACTS]\nerror: Video 50MB limit se badi hai ({mb:.1f}MB).",
            "summary": f"Video too large ({mb:.1f}MB)",
            "metadata": {"media_type": "Video", "error": "exceeds_50mb"},
            "thumbnail_b64": "",
        }
    ext = os.path.splitext(filename)[1] or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
            tf.write(file_bytes)
            tmp_path = tf.name
        return analyze_video_file(tmp_path, filename=filename)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def analyze_audio_bytes(file_bytes: bytes, filename: str = "audio.mp3") -> Dict[str, Any]:
    """Transcribe standalone audio uploads via Whisper-Tiny when available."""
    ext = os.path.splitext(filename)[1] or ".mp3"
    tmp_path = None
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
            tf.write(file_bytes)
            tmp_path = tf.name

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wf:
                wav_path = wf.name
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-i", tmp_path, "-t", "60", "-vn", "-ac", "1", "-ar", "16000", wav_path],
                capture_output=True,
                text=True,
                timeout=30,
            )
            src = wav_path if proc.returncode == 0 and os.path.exists(wav_path) else tmp_path
        else:
            src = tmp_path

        det = _transcribe_detailed(src)
        transcript = det["transcript"]
        txt = (
            "[AUDIO FACTS]\n"
            f"filename: {filename}\n"
            f"language: {det['language']}\n"
            f"audio text: {transcript or 'audio transcription unavailable / no speech detected'}"
        )
        return {
            "extracted_text": txt,
            "summary": f"Audio ({filename}, {len(file_bytes) // 1024} KB, lang={det['language']})",
            "transcript": transcript,
            "language": det["language"],
            "segments": det["segments"],
            "metadata": {"media_type": "Audio", "transcribed": bool(transcript), "language": det["language"]},
        }
    finally:
        for p in (tmp_path, wav_path):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
