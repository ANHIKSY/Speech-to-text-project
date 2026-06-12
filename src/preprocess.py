import numpy as np
import librosa
from src.config import SAMPLE_RATE

def load_and_resample(file_path: str) -> np.ndarray:
    """
    Loads an audio file and forces it to resample to the target rate.
    """
    try:
        # librosa automatically converts audio to mono-channel and floats
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        return audio
    except Exception as e:
        raise RuntimeError(f"Failed to process audio file: {str(e)}")