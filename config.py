
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"

# macOS say voice and speaking rate (words per minute)
SAY_VOICE = "Lekha"
SAY_RATE = 175

# Number of recent messages to include in LLM context
MEMORY_CONTEXT_LIMIT = 12

# Path to the SQLite memory database
DB_PATH = "data/grood_memory.db"

# Speech-to-text (faster-whisper)
WHISPER_MODEL = "base"       # tiny / base / small / medium
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE = "int8"

# Microphone recording
MIC_SAMPLE_RATE = 16000
MIC_CHANNELS = 1
