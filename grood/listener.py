
import io
import queue
import threading

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from config import (
    WHISPER_MODEL,
    WHISPER_DEVICE,
    WHISPER_COMPUTE,
    MIC_SAMPLE_RATE,
    MIC_CHANNELS,
)

# Load the Whisper model once at import time.
_model = WhisperModel(
    WHISPER_MODEL,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE,
)


def record_until_enter(prompt="Press Enter to start recording, then Enter again to stop...") -> np.ndarray:
    """Record microphone audio between two Enter presses.

    Returns a 1-D int16 numpy array at MIC_SAMPLE_RATE Hz.
    """
    frames = []
    stop_event = threading.Event()

    def _record():
        with sd.InputStream(
            samplerate=MIC_SAMPLE_RATE,
            channels=MIC_CHANNELS,
            dtype="int16",
        ) as stream:
            while not stop_event.is_set():
                chunk, _ = stream.read(1024)
                frames.append(chunk.copy())

    input(prompt)
    print("Recording... (press Enter to stop)")

    recorder = threading.Thread(target=_record, daemon=True)
    recorder.start()

    input()
    stop_event.set()
    recorder.join()

    if not frames:
        return np.array([], dtype="int16")

    return np.concatenate(frames, axis=0).flatten()


def transcribe(audio: np.ndarray) -> str:
    """Transcribe a 1-D int16 numpy array using faster-whisper.

    Returns the recognised text, or an empty string if nothing was heard.
    """
    if audio.size == 0:
        return ""

    # Convert int16 → float32 in [-1.0, 1.0] as Whisper expects.
    audio_f32 = audio.astype(np.float32) / 32768.0

    segments, _ = _model.transcribe(
        audio_f32,
        vad_filter=True,
    )

    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text


def listen() -> tuple[np.ndarray, str]:
    """Push-to-talk capture: record then transcribe.

    Returns:
        (audio: np.ndarray, text: str)
        audio is the raw int16 array (for speaker verification).
        text is the transcribed string, empty on silence/failure.
    """
    empty = np.array([], dtype="int16")
    try:
        audio = record_until_enter()
    except Exception as error:
        print(f"[Mic error: {error}]")
        return empty, ""

    if audio.size == 0:
        print("[No audio captured]")
        return empty, ""

    print("[Transcribing...]")
    try:
        return audio, transcribe(audio)
    except Exception as error:
        print(f"[Transcription error: {error}]")
        return audio, ""
