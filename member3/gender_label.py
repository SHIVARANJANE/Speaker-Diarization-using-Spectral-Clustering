import json
import librosa
import numpy as np

AUDIO_PATH = "../output/processed_audio.wav"
SEGMENTS_JSON = "../member2/speaker_segments.json"
OUTPUT_FILE = "final_output.txt"


# STEP 1: Load audio
print("[INFO] Loading audio...")
y, sr = librosa.load(AUDIO_PATH, sr=16000)


# STEP 2: Load speaker segments
with open(SEGMENTS_JSON, "r") as f:
    segments = json.load(f)


# STEP 3: Collect audio per speaker
print("[INFO] Grouping segments by speaker...")

speaker_audio = {}

for seg in segments:

    start_sample = int(seg["start"] * sr)
    end_sample = int(seg["end"] * sr)

    speaker = seg["speaker"]

    if speaker not in speaker_audio:
        speaker_audio[speaker] = []

    speaker_audio[speaker].append(y[start_sample:end_sample])


# STEP 4: Detect pitch and classify gender
print("[INFO] Detecting gender...")

speaker_gender = {}

for speaker, audio_parts in speaker_audio.items():

    combined_audio = np.concatenate(audio_parts)

    # Use YIN algorithm (better F0 detection)
    f0 = librosa.yin(
        combined_audio,
        fmin=80,
        fmax=300,
        sr=sr
    )

    # Remove unvoiced frames
    f0 = f0[f0 > 0]

    if len(f0) == 0:
        avg_pitch = 0
    else:
        avg_pitch = np.mean(f0)

    # Gender decision
    if avg_pitch < 165:
        gender = "Male"
    else:
        gender = "Female"

    speaker_gender[speaker] = gender

    print(f"{speaker} → {gender} (Pitch: {avg_pitch:.1f} Hz)")



# STEP 5: Create final timeline
print("[INFO] Creating final output...")

lines = []

for seg in segments:

    start = seg["start"]
    end = seg["end"]
    speaker = seg["speaker"]
    gender = speaker_gender[speaker]

    line = f"{start:.2f}–{end:.2f} → {speaker} ({gender})"
    lines.append(line)


# Save output
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for line in lines:
        f.write(line + "\n")

print("\n[SUCCESS] Final output saved:", OUTPUT_FILE)
