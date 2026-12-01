
"""Speaker verification using SpeechBrain ECAPA-TDNN.

Usage:
  - enroll(): extract and save an embedding from the reference wav.
  - verify(audio): compare live audio against the saved embedding.
  - is_enrolled(): check if an embedding file exists.

This is a soft identity check, not secure authentication.
Always require a separate confirmation for sensitive actions.
"""

import os

import numpy as np
import torch
from scipy.io import wavfile
from speechbrain.inference.speaker import EncoderClassifier

# Path to save the speaker embedding (excluded from Git via .gitignore)
EMBEDDING_PATH = "data/grood_speaker.npy"

# Cosine similarity threshold — tune between 0.70 and 0.85 based on your mic
SIMILARITY_THRESHOLD = 0.75

# SpeechBrain model — downloaded to local cache on first use
_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
_SAVE_DIR = "data/spkrec_model"

_classifier = None


def _load_model() -> EncoderClassifier:
    """Load (or reuse) the SpeechBrain speaker encoder."""
    global _classifier
    if _classifier is None:
        _classifier = EncoderClassifier.from_hparams(
            source=_MODEL_SOURCE,
            savedir=_SAVE_DIR,
            run_opts={"device": "cpu"},
        )
    return _classifier


def _audio_to_tensor(audio: np.ndarray) -> torch.Tensor:
    """Convert int16 or float32 numpy array to a normalised float32 tensor."""
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    return torch.tensor(audio).unsqueeze(0)  # shape: (1, samples)


def _embed(audio_tensor: torch.Tensor) -> np.ndarray:
    """Return a normalised L2 speaker embedding for the given audio tensor."""
    model = _load_model()
    # wav_lens is relative (0.0–1.0); 1.0 = full utterance, no padding.
    wav_lens = torch.ones(audio_tensor.shape[0])
    with torch.no_grad():
        embedding = model.encode_batch(audio_tensor, wav_lens)
    vec = embedding.squeeze().numpy()
    return vec / (np.linalg.norm(vec) + 1e-8)


def is_enrolled() -> bool:
    """Return True if a speaker embedding has been saved."""
    return os.path.isfile(EMBEDDING_PATH)


def enroll(wav_path: str = "grood_voice_test.wav") -> None:
    """Extract a speaker embedding from wav_path and save it to disk.

    Call this once to register the enrolled speaker.
    Overwrites any existing embedding.
    """
    sr, data = wavfile.read(wav_path)
    audio_tensor = _audio_to_tensor(data)
    embedding = _embed(audio_tensor)
    os.makedirs(os.path.dirname(EMBEDDING_PATH), exist_ok=True)
    np.save(EMBEDDING_PATH, embedding)
    print(f"[Speaker enrolled from {wav_path}]")


def verify(audio: np.ndarray) -> tuple[bool, float]:
    """Compare live audio against the enrolled speaker embedding.

    Returns:
        (match: bool, similarity: float)
        match is True if similarity >= SIMILARITY_THRESHOLD.
    Returns (False, 0.0) if no enrollment exists.
    """
    if not is_enrolled():
        return False, 0.0

    enrolled = np.load(EMBEDDING_PATH)
    audio_tensor = _audio_to_tensor(audio)
    live = _embed(audio_tensor)

    similarity = float(np.dot(enrolled, live))
    match = similarity >= SIMILARITY_THRESHOLD
    return match, similarity


def remove_enrollment() -> bool:
    """Delete the saved speaker embedding. Returns True if it existed."""
    if os.path.isfile(EMBEDDING_PATH):
        os.remove(EMBEDDING_PATH)
        print("[Speaker enrollment removed]")
        return True
    return False
