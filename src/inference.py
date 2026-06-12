import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from src.config import MODEL_NAME
from src.preprocess import load_and_resample

class SpeechRecognizer:
    def __init__(self):
        print("Loading Whisper model into memory... (This may take a minute on first run)")
        # Processor handles converting audio arrays into features the model understands
        self.processor = WhisperProcessor.from_pretrained(MODEL_NAME)
        # The actual deep learning model
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
        
    def transcribe(self, file_path: str) -> str:
        # 1. Preprocess the audio
        audio_array = load_and_resample(file_path)
        
        # 2. Extract features from the array
        input_features = self.processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features
        
        # 3. Generate predicted token IDs (Inference)
        with torch.no_grad(): # Disable gradient calculations to save memory and CPU
            predicted_ids = self.model.generate(input_features)
            
        # 4. Decode the IDs back into readable English text
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return transcription

# This block allows you to run this file directly to test it locally
if __name__ == "__main__":
    import sys
    
    # Simple test run script
    recognizer = SpeechRecognizer()
    print("Model loaded successfully!")
    
    # Place a tiny test .wav file in your data/ folder to run this test
    # Usage: python -m src.inference

    # if __name__ == "__main__":
    # import os
    
    # recognizer = SpeechRecognizer()
    # print("Model loaded successfully!")
    
    # # Path to your test file
    # test_file = os.path.join("data", "test.wav")
    
    # if os.path.exists(test_file):
    #     print(f"Transcribing {test_file}...")
    #     result = recognizer.transcribe(test_file)
    #     print("\n--- Transcription Result ---")
    #     print(result)
    #     print("----------------------------")
    # else:
    #     print(f"\n[!] To finish testing, please drop an audio file at: {test_file}")