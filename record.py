
import sounddevice as sd
from scipy.io.wavfile import write

SAMPLE_RATE = 16000
DURATION = 5

input("Press Enter to record a 5-second voice sample...")

print("Listening...")
audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="int16"
)

sd.wait()

write("grood_voice_test.wav", SAMPLE_RATE, audio)

print("Recording saved.")
