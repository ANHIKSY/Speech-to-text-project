import os

# Model Settings
MODEL_NAME = "openai/whisper-tiny"  # Lightweight and ideal for your local hardware

# Audio Settings
SAMPLE_RATE = 16000  # Whisper strictly requires audio at 16kHz

# Path Settings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")