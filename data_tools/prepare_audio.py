"""Validate and prepare mono 16-bit PCM WAVs for the manifests."""

from pathlib import Path
import wave

import soundfile as sf
import soxr

from data_tools.manifest import SAMPLE_RATE_HZ, atomic_destination


def pcm16_mono_frames(source, rate: int) -> int:
    with wave.open(str(source) if isinstance(source, Path) else source, "rb") as audio:
        frames = audio.getnframes()
        if audio.getparams()[:3] != (1, 2, rate) or frames <= 0:
            raise ValueError(f"Expected a nonempty {rate} Hz mono PCM16 WAV: {source}")
        audio.setpos(frames - 1)
        if len(audio.readframes(1)) != 2:
            raise ValueError(f"Truncated last frame in {source}")
    return frames


def resample_wav(source: Path, target: Path, source_rate: int, source_frames: int, *, force_audio: bool = False) -> int:
    expected = round(source_frames * SAMPLE_RATE_HZ / source_rate)
    if not force_audio and target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        try:
            if pcm16_mono_frames(target, SAMPLE_RATE_HZ) == expected:
                return expected
        except (OSError, EOFError, ValueError, wave.Error):
            pass

    samples, rate = sf.read(source, dtype="float32")
    resampled = soxr.resample(samples, rate, SAMPLE_RATE_HZ, quality="HQ")
    if len(resampled) != expected:
        raise ValueError(f"Resampling changed the duration unexpectedly: {source}")
    with atomic_destination(target) as pending:
        sf.write(pending, resampled, SAMPLE_RATE_HZ, format="WAV", subtype="PCM_16")
        if pcm16_mono_frames(pending, SAMPLE_RATE_HZ) != expected:
            raise ValueError(f"Resampled WAV frame count differs from expected: {target}")
    return expected
