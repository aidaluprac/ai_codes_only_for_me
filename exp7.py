import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import librosa

# Load pre-trained model and processor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

def speech_to_text(wav_file):
    # Load audio file
    audio, sample_rate = librosa.load(wav_file, sr=16000)
    
    # Process audio
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    
    # Get predictions
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    
    # Decode predictions
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.decode(predicted_ids[0])
    
    return transcription

# Convert wav file to text
result = speech_to_text("audio.wav")
print("Transcribed Text:", result)
