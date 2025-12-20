# worker/audio.py
from pathlib import Path
import subprocess


def run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{' '.join(cmd)}\n\n{p.stderr}")


def extract_audio(input_video: Path, audio_out: Path) -> bool:
    """
    Extract audio from input_video into audio_out.
    Returns False if there is no audio track.
    """
    audio_out.parent.mkdir(parents=True, exist_ok=True)

    # Try to extract audio as AAC (works for most MP4s)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_video),
        "-vn",  # no video
        "-acodec", "copy",
        str(audio_out),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if p.returncode == 0:
        return True

    # If copy fails (codec/container mismatch), transcode to AAC
    cmd2 = [
        "ffmpeg", "-y",
        "-i", str(input_video),
        "-vn",
        "-acodec", "aac",
        "-b:a", "192k",
        str(audio_out),
    ]
    p2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p2.returncode == 0


def mux_audio(video_no_audio: Path, audio_file: Path, final_out: Path) -> None:
    """
    Combine video stream from video_no_audio + audio stream from audio_file.
    """
    final_out.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y",
        "-i", str(video_no_audio),
        "-i", str(audio_file),
        "-c:v", "copy",
        "-c:a", "aac",        # safe default
        "-shortest",
        str(final_out),
    ])
