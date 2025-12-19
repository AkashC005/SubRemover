# worker/audio_transcribe.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import subprocess
import json

from faster_whisper import WhisperModel


@dataclass
class Segment:
    start: float
    end: float
    text: str


_MODEL: Optional[WhisperModel] = None

def _get_model(model_size: str = "small") -> WhisperModel:
    global _MODEL
    if _MODEL is None:
        # compute_type choices: "int8" (fast CPU), "float16" (GPU), "float32" (CPU)
        _MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _MODEL


def _to_wav_mono16k(src_audio: Path, dst_wav: Path) -> None:
    """
    Whisper works best if we normalize to 16kHz mono WAV.
    """
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_audio),
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        str(dst_wav),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg WAV convert failed:\n{p.stderr}")


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    # light normalization; step 4 will do stronger matching
    for ch in [".", ",", "!", "?", ":", ";", "\"", "'", "—", "-", "…"]:
        s = s.replace(ch, " ")
    s = " ".join(s.split())
    return s


def transcribe_audio_with_timestamps(
    audio_file: Path,
    model_size: str = "small",
    language: str = "en",
    beam_size: int = 5,
) -> List[Segment]:
    """
    Returns timestamped segments: [{start,end,text}, ...]
    """
    model = _get_model(model_size=model_size)

    # Convert to 16k mono wav for best accuracy
    wav_path = audio_file.with_suffix(".16k.wav")
    _to_wav_mono16k(audio_file, wav_path)

    segments_out: List[Segment] = []
    segments, info = model.transcribe(
        str(wav_path),
        language=language,
        beam_size=beam_size,
        vad_filter=True,   # reduces junk when silence/music
    )

    for seg in segments:
        txt = normalize_text(seg.text)
        if txt:
            segments_out.append(Segment(start=float(seg.start), end=float(seg.end), text=txt))

    # cleanup temp wav
    try:
        wav_path.unlink()
    except Exception:
        pass

    return segments_out


def save_segments_json(segments: List[Segment], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
