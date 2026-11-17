# Reading and writing audio without SA3, so code that doesn't run SA3 (B0, B1, eval) can use it too.
#
# Same as read_wav / save_wav in SA3's optimized/mlx/scripts/sa3_mlx.py, so files and arrays match
# SA3's byte for byte: 16-bit WAV at 44.1 kHz is read directly, anything else (mp3, 48 kHz, 24-bit ...)
# goes through ffmpeg. Needs ffmpeg on the PATH.
#
# Audio arrays are (2, samples) float32 in [-1, 1] at 44.1 kHz.

import subprocess
import wave

import numpy as np

from thirddeck.data.clips import SAMPLE_RATE


def load_audio(path):
    """Read any audio file as (2, n) float32 at 44.1 kHz. Mono gets copied to both channels."""
    path = str(path)
    try:
        with wave.open(path, "rb") as w:
            n_channels, sample_width, sample_rate, n_frames = (w.getnchannels(), w.getsampwidth(),
                                                               w.getframerate(), w.getnframes())
            if sample_rate == SAMPLE_RATE and sample_width == 2:
                raw = np.frombuffer(w.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32767.0
                if n_channels == 1:
                    return np.stack([raw, raw], axis=0)
                return raw.reshape(-1, n_channels).T[:2]
    except wave.Error:
        pass   # not a wav, or a wav format the wave module can't read

    result = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ar", str(SAMPLE_RATE),
                             "-ac", "2", "-"], capture_output=True, check=True)
    raw = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32767.0
    return raw.reshape(-1, 2).T


def save_wav(path, audio):
    """Write (channels, n) float32 audio as a 16-bit wav at 44.1 kHz. Values outside [-1, 1] get clipped."""
    if not np.isfinite(audio).all():
        raise ValueError(f"not writing {path}, the audio has NaN or inf samples")
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16).T   # (n, channels), interleaved
    with wave.open(str(path), "wb") as w:
        w.setnchannels(audio.shape[0])
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
