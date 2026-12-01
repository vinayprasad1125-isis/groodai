
from faster_whisper import WhisperModel

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

segments, info = model.transcribe(
    "grood_voice_test.wav",
    vad_filter=True
)

recognized_text = " ".join(
    segment.text.strip()
    for segment in segments
)

print("You said:", recognized_text)
