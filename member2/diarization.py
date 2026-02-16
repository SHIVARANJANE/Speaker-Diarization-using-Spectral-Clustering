import librosa
import numpy as np
import json
import warnings
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")

import os
AUDIO_PATH = os.path.join(os.path.dirname(__file__), "../output/processed_audio.wav")
OUTPUT_JSON = os.path.join(os.path.dirname(__file__), "speaker_segments.json")
SEGMENT_DURATION = 2.0   
NUM_SPEAKERS = 5         

def main():
    # STEP 1: Load audio
    print("[INFO] Loading audio...")
    y, sr = librosa.load(AUDIO_PATH, sr=16000)

    # STEP 2: Segment audio (No overlap to keep boundaries sharp)
    print("[INFO] Segmenting audio...")
    segment_samples = int(SEGMENT_DURATION * sr)
    
    segments = []
    timestamps = []

    for start in range(0, len(y), segment_samples):
        end = start + segment_samples
        if end <= len(y):
            segments.append(y[start:end])
            timestamps.append((start/sr, end/sr))

    # STEP 3: Extract Rich Features
    print("[INFO] Extracting features...")
    features = []
    for seg in segments:
        mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=20)
        spec_cent = librosa.feature.spectral_centroid(y=seg, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y=seg)

        # F0 (Pitch) - Critical for distinguishing male/female (or different females)
        f0 = librosa.yin(y=seg, fmin=50, fmax=300, sr=sr)
        
        # Combine all features into one vector
        feat_vector = np.concatenate([
            np.mean(mfcc, axis=1), 
            np.mean(spec_cent, axis=1),
            np.mean(zcr, axis=1),
            [np.mean(f0)] # Add pitch mean only
        ])
        features.append(feat_vector)

    X = np.array(features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # STEP 4: Spectral Clustering (Nearest Neighbors)
    print(f"[INFO] Clustering into {NUM_SPEAKERS} speakers...")
    
    cluster = SpectralClustering(
        n_clusters=NUM_SPEAKERS,
        affinity='nearest_neighbors',
        n_neighbors=10,  
        assign_labels='kmeans',
        random_state=42
    )

    labels = cluster.fit_predict(X_scaled)

    # STEP 5: Apply Smoothing (Mode Filter)
    print("[INFO] Smoothing labels...")
    
    def smooth_labels(labels, window_size=5):
        smoothed = []
        for i in range(len(labels)):
            start = max(0, i - window_size // 2)
            end = min(len(labels), i + window_size // 2 + 1)
            window = labels[start:end]
            vals, counts = np.unique(window, return_counts=True)
            smoothed.append(vals[np.argmax(counts)])
        return np.array(smoothed)

    labels = smooth_labels(labels, window_size=5)

    # STEP 6: Save Results (Simple Merging)
    print("[INFO] Saving results...")
    results = []
    
    current_seg = {
        "start": float(f"{timestamps[0][0]:.2f}"),
        "end": float(f"{timestamps[0][1]:.2f}"),
        "speaker": f"SPEAKER_{labels[0]+1}"
    }

    for i in range(1, len(labels)):
        speaker = f"SPEAKER_{labels[i]+1}"
        start = float(f"{timestamps[i][0]:.2f}")
        end = float(f"{timestamps[i][1]:.2f}")

        if speaker == current_seg["speaker"]:
            current_seg["end"] = end 
        else:
            results.append(current_seg)
            current_seg = {
                "start": start,
                "end": end,
                "speaker": speaker
            }
    results.append(current_seg)

    # STEP 7: Merge short runs (Aggressive cleanup)
    print("[INFO] Merging short segments...")
    
    def merge_runs(segments, min_duration=5.0):
        if not segments: return []
        
        
        merged = [segments[0]]
        for i in range(1, len(segments)):
            curr = segments[i]
            prev = merged[-1]
            
            duration = curr['end'] - curr['start']
            
            if duration < min_duration:
                
                prev['end'] = curr['end']
            else:
               
                if curr['speaker'] == prev['speaker']:
                    prev['end'] = curr['end']
                else:
                    merged.append(curr)
        
        if len(merged) > 1:
            first = merged[0]
            if (first['end'] - first['start']) < min_duration:

                merged[1]['start'] = first['start']
                merged = merged[1:]

        return merged

    results = merge_runs(results, min_duration=8.0)

    # Remap labels to be contiguous (1, 2, 3, 4...)
    # We used NUM_SPEAKERS=5 to force separation, but likely only 4 remain after merging.
    unique_speakers = sorted(list(set(r["speaker"] for r in results)))
    mapping = {old: f"SPEAKER_{i+1}" for i, old in enumerate(unique_speakers)}
    
    for r in results:
        r["speaker"] = mapping[r["speaker"]]

    # STEP 8: Save Results
    print("[INFO] Saving final results...")
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=4)

    print(f"[SUCCESS] Done. Forced separation of {NUM_SPEAKERS} speakers with smoothing & merging.")
    print(json.dumps(results[:3], indent=2))

if __name__ == "__main__":
    main()