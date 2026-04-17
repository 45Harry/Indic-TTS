#!/usr/bin/env python3
"""
Preprocessing script for single-speaker TTS dataset.
Converts raw audio and transcripts to LJSpeech format for Indic-TTS training.

Usage:
    python preprocessing/prepare_single_speaker_dataset.py
"""

import os
import shutil
import csv
from pathlib import Path
from multiprocessing import Pool

import librosa
import soundfile as sf
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Configuration
RAW_AUDIO_DIR = Path("/home/harry/Documents/female_audio_80_hours_raw")
DATASET_DIR = Path("/home/harry/Documents/Indic-TTS/dataset/ne")
TARGET_SAMPLE_RATE = 22050  # Standard for TTS models
SPEAKER_NAME = "female"  # Single speaker identifier


def create_dataset_directory():
    """Create the dataset directory structure."""
    print(f"\n{'='*60}")
    print("STEP 1: Creating dataset directory structure")
    print(f"{'='*60}")
    
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "wavs").mkdir(exist_ok=True)
    (DATASET_DIR / "wavs-22k").mkdir(exist_ok=True)
    print(f"Created dataset directory: {DATASET_DIR}")


def detect_sample_rate_sample():
    """Detect sample rate from a sample audio file."""
    sample_file = list(RAW_AUDIO_DIR.rglob("*.wav"))[0]
    info = sf.info(sample_file)
    print(f"\nDetected sample rate from {sample_file.name}: {info.samplerate}Hz")
    return info.samplerate


def collect_all_audio_and_transcripts():
    """
    Walk through all subdirectories and collect audio-transcript pairs.
    Returns list of (audio_path, text) tuples.
    """
    print(f"\n{'='*60}")
    print("STEP 2: Collecting audio and transcript pairs")
    print(f"{'='*60}")
    
    pairs = []
    missing_transcripts = 0
    audio_without_transcript = 0
    
    print(f"\nScanning: {RAW_AUDIO_DIR}")
    
    # Iterate through all subdirectories
    for book_dir in sorted(RAW_AUDIO_DIR.iterdir()):
        if not book_dir.is_dir():
            continue
            
        # Look for transcriptions.csv
        transcript_file = book_dir / "transcriptions.csv"
        if not transcript_file.exists():
            missing_transcripts += 1
            continue
        
        # Read transcript CSV
        transcripts = {}
        try:
            with open(transcript_file, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    wav_name = row.get('name', '').strip()
                    text = row.get('transcription', '').strip()
                    if wav_name and text:
                        transcripts[wav_name] = text
        except Exception as e:
            print(f"  Error reading {transcript_file}: {e}")
            continue
        
        # Match with audio files
        audio_count = 0
        for audio_file in sorted(book_dir.glob("*.wav")):
            if audio_file.name in transcripts:
                pairs.append((audio_file, transcripts[audio_file.name]))
                audio_count += 1
            else:
                audio_without_transcript += 1
        
        if audio_count > 0:
            print(f"  {book_dir.name}: {audio_count} pairs")
    
    print(f"\nSummary:")
    print(f"  Total pairs collected: {len(pairs)}")
    print(f"  Folders missing transcripts: {missing_transcripts}")
    print(f"  Audio files without transcripts: {audio_without_transcript}")
    
    return pairs


def copy_audio_files(pairs):
    """Copy all audio files to dataset/wavs directory."""
    print(f"\n{'='*60}")
    print(f"STEP 3: Copying {len(pairs)} audio files")
    print(f"{'='*60}")
    
    copied = 0
    for audio_file, text in tqdm(pairs, desc="Copying"):
        dest = DATASET_DIR / "wavs" / audio_file.name
        if not dest.exists():
            shutil.copy2(audio_file, dest)
            copied += 1
    
    print(f"Copied {copied} new files ({len(pairs) - copied} already existed)")


def create_metadata(pairs):
    """Create metadata.csv in LJSpeech format."""
    print(f"\n{'='*60}")
    print("STEP 4: Creating metadata.csv")
    print(f"{'='*60}")
    
    metadata_path = DATASET_DIR / "metadata.csv"
    with open(metadata_path, 'w', encoding='utf-8', newline='') as f:
        for audio_file, text in tqdm(pairs, desc="Writing metadata"):
            audio_id = audio_file.name.replace('.wav', '')
            # Format: audio_id|transcript_text|speaker_name
            f.write(f"{audio_id}|{text}|{SPEAKER_NAME}\n")
    
    print(f"Created metadata.csv with {len(pairs)} entries")
    
    # Show sample entries
    print(f"\nSample entries:")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            parts = line.strip().split('|')
            print(f"  ID: {parts[0]}")
            print(f"  Text: {parts[1][:80]}...")
            print(f"  Speaker: {parts[2]}")
            print()
    
    return metadata_path


def resample_audio_single(args):
    """Resample a single audio file to target sample rate."""
    src_path, dst_path, target_sr = args
    try:
        y, sr = librosa.load(src_path, sr=target_sr)
        sf.write(dst_path, y, sr)
        return True
    except Exception as e:
        print(f"Error resampling {src_path}: {e}")
        return False


def resample_all_audio(num_workers=8):
    """Resample all audio files to target sample rate (22050Hz)."""
    print(f"\n{'='*60}")
    print(f"STEP 5: Resampling audio to {TARGET_SAMPLE_RATE}Hz")
    print(f"{'='*60}")
    
    wavs_dir = DATASET_DIR / "wavs"
    wavs_22k_dir = DATASET_DIR / "wavs-22k"
    
    # Get all wav files
    wav_files = sorted(wavs_dir.glob("*.wav"))
    print(f"Found {len(wav_files)} audio files to resample")
    
    # Prepare arguments for parallel processing
    resample_args = []
    for wav_file in wav_files:
        src = wav_file
        dst = wavs_22k_dir / wav_file.name
        # Skip if already exists
        if dst.exists():
            continue
        resample_args.append((str(src), str(dst), TARGET_SAMPLE_RATE))
    
    if not resample_args:
        print("All files already resampled, skipping...")
        return
    
    print(f"Resampling {len(resample_args)} files using {num_workers} workers...")
    
    # Resample in parallel
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap(resample_audio_single, resample_args),
            total=len(resample_args),
            desc="Resampling"
        ))
    
    success_count = sum(1 for r in results if r)
    print(f"Resampled {success_count}/{len(resample_args)} files")


def create_train_test_split(eval_split_size=0.01):
    """Create train/test splits."""
    print(f"\n{'='*60}")
    print("STEP 6: Creating train/test splits")
    print(f"{'='*60}")
    
    # Load metadata
    metadata_path = DATASET_DIR / "metadata.csv"
    df = pd.read_csv(metadata_path, sep='|', names=['id', 'text', 'speaker'])
    
    # Split data
    df_train, df_test = train_test_split(
        df, 
        test_size=eval_split_size,
        random_state=42,
        shuffle=True
    )
    
    print(f"  Train: {len(df_train)} samples")
    print(f"  Test: {len(df_test)} samples")
    
    # Save splits
    df_train.to_csv(DATASET_DIR / "metadata_train.csv", sep='|', index=False, header=False)
    df_test.to_csv(DATASET_DIR / "metadata_test.csv", sep='|', index=False, header=False)
    
    # Also save per-speaker metadata (required by trainer)
    df_train.to_csv(
        DATASET_DIR / f"metadata_train_{SPEAKER_NAME}.csv",
        sep='|', index=False, header=False
    )
    df_test.to_csv(
        DATASET_DIR / f"metadata_test_{SPEAKER_NAME}.csv",
        sep='|', index=False, header=False
    )
    
    print(f"Saved split files:")
    print(f"  metadata_train.csv")
    print(f"  metadata_test.csv")
    print(f"  metadata_train_{SPEAKER_NAME}.csv")
    print(f"  metadata_test_{SPEAKER_NAME}.csv")


def analyze_dataset():
    """Print dataset statistics."""
    print(f"\n{'='*60}")
    print("DATASET ANALYSIS")
    print(f"{'='*60}")
    
    metadata_path = DATASET_DIR / "metadata.csv"
    df = pd.read_csv(metadata_path, sep='|', names=['id', 'text', 'speaker'])
    
    # Text statistics
    text_lengths = df['text'].str.len()
    print(f"\nText Statistics:")
    print(f"  Total samples: {len(df)}")
    print(f"  Min text length: {text_lengths.min()} chars")
    print(f"  Max text length: {text_lengths.max()} chars")
    print(f"  Mean text length: {text_lengths.mean():.1f} chars")
    print(f"  Median text length: {text_lengths.median():.0f} chars")
    
    # Audio statistics (sample a few files)
    print(f"\nAudio Statistics (sample of 100 files):")
    sample_files = list((DATASET_DIR / "wavs-22k").glob("*.wav"))[:100]
    durations = []
    for f in tqdm(sample_files, desc="Analyzing"):
        try:
            y, sr = librosa.load(str(f), sr=None)
            durations.append(len(y) / sr)
        except:
            pass
    
    if durations:
        import numpy as np
        durations = np.array(durations)
        print(f"  Min duration: {durations.min():.2f}s")
        print(f"  Max duration: {durations.max():.2f}s")
        print(f"  Mean duration: {durations.mean():.2f}s")
        print(f"  Total duration (sample): {durations.sum() / 3600:.2f} hours")
        print(f"  Estimated total: {durations.mean() * len(df) / 3600:.2f} hours")
    
    # Character vocabulary
    print(f"\nCharacter Vocabulary:")
    all_text = "".join(df['text'].values)
    unique_chars = sorted(list(set(all_text)))
    print(f"  Unique characters: {len(unique_chars)}")
    print(f"  Sample characters: {''.join(unique_chars[:50])}...")


def verify_dataset():
    """Verify the dataset structure is correct."""
    print(f"\n{'='*60}")
    print("DATASET VERIFICATION")
    print(f"{'='*60}")
    
    required_files = [
        DATASET_DIR / "metadata.csv",
        DATASET_DIR / "metadata_train.csv",
        DATASET_DIR / "metadata_test.csv",
    ]
    
    required_dirs = [
        DATASET_DIR / "wavs",
        DATASET_DIR / "wavs-22k",
    ]
    
    print("\nDirectories:")
    all_ok = True
    for d in required_dirs:
        exists = d.exists()
        file_count = len(list(d.glob("*.wav"))) if exists else 0
        status = "OK" if exists else "MISSING"
        if not exists:
            all_ok = False
        print(f"  [{status}] {d.name}: {file_count} files")
    
    print("\nFiles:")
    for f in required_files:
        exists = f.exists()
        size = f.stat().st_size if exists else 0
        status = "OK" if exists else "MISSING"
        if not exists:
            all_ok = False
        print(f"  [{status}] {f.name}: {size/1024:.1f} KB")
    
    # Verify metadata format
    print("\nMetadata Format (first 3 lines):")
    with open(DATASET_DIR / "metadata.csv", 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            print(f"  {line.strip()}")
    
    if all_ok:
        print(f"\n  Dataset structure is VALID")
    else:
        print(f"\n  WARNING: Some files are missing!")


def main():
    """Main preprocessing pipeline."""
    print(f"\n{'='*60}")
    print("SINGLE-SPEAKER TTS DATASET PREPROCESSING")
    print(f"{'='*60}")
    print(f"\nRaw audio dir: {RAW_AUDIO_DIR}")
    print(f"Dataset output: {DATASET_DIR}")
    print(f"Target sample rate: {TARGET_SAMPLE_RATE}Hz")
    print(f"Speaker name: {SPEAKER_NAME}")
    
    # Step 1: Create directory structure
    create_dataset_directory()
    
    # Detect sample rate
    detect_sample_rate_sample()
    
    # Step 2: Collect audio and transcripts
    pairs = collect_all_audio_and_transcripts()
    
    if not pairs:
        print("\nERROR: No audio-transcript pairs found. Check your data.")
        return
    
    # Step 3: Copy audio files
    copy_audio_files(pairs)
    
    # Step 4: Create metadata
    create_metadata(pairs)
    
    # Step 5: Resample audio
    resample_all_audio(num_workers=8)
    
    # Step 6: Create train/test splits
    create_train_test_split(eval_split_size=0.01)
    
    # Step 7: Analyze dataset
    analyze_dataset()
    
    # Step 8: Verify
    verify_dataset()
    
    print(f"\n{'='*60}")
    print("PREPROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"\nDataset location: {DATASET_DIR}")
    print(f"\nNext steps:")
    print(f"1. Test with a small training run")
    print(f"2. Update your training config")
    print(f"3. Run: python main.py --dataset_path {DATASET_DIR} --speaker {SPEAKER_NAME}")


if __name__ == "__main__":
    main()
