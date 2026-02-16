import os
from pydub import AudioSegment
import librosa
import soundfile as sf
import numpy as np

INPUT_PATH = "input/uploaded_file"
OUTPUT_PATH = "output/processed_audio.wav"

def load_audio(file_path):
    print("[INFO] Loading audio file...")

    if file_path.endswith(".mp4"):
        audio = AudioSegment.from_file(file_path, format="mp4")
    elif file_path.endswith(".mp3"):
        audio = AudioSegment.from_file(file_path, format="mp3")
    else:
        raise ValueError("Unsupported file format")

    return audio

def convert_to_wav(audio):
    print("[INFO] Converting to WAV...")
    audio = audio.set_channels(1)      # Mono
    audio = audio.set_frame_rate(16000) # 16 kHz
    return audio

def normalize_audio(audio):
    print("[INFO] Normalizing audio...")
    return audio.normalize()

def save_temp_wav(audio, temp_path="temp.wav"):
    audio.export(temp_path, format="wav")
    return temp_path

def final_processing(temp_wav):
    print("[INFO] Final processing with librosa...")
    y, sr = librosa.load(temp_wav, sr=16000, mono=True)

    # Remove very small silence (optional but safe)
    y, _ = librosa.effects.trim(y, top_db=25)

    # Save final output
    sf.write(OUTPUT_PATH, y, sr)
    print(f"[SUCCESS] Processed audio saved at {OUTPUT_PATH}")

def main():
    os.makedirs("output", exist_ok=True)

    input_file = None
    for file in os.listdir("input"):
        if file.endswith(".mp3") or file.endswith(".mp4"):
            input_file = os.path.join("input", file)

    if input_file is None:
        raise FileNotFoundError("No MP3 or MP4 file found in input folder")

    audio = load_audio(input_file)
    audio = convert_to_wav(audio)
    audio = normalize_audio(audio)

    temp_wav = save_temp_wav(audio)
    final_processing(temp_wav)

    os.remove(temp_wav)

if __name__ == "__main__":
    main()
