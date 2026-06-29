import os
from collections import defaultdict

# Paths to the audio files
real_folder = r"D:\Tushar\hindi data\eval\eval\real"
fake_folder = r"D:\Tushar\hindi data\eval\eval\fake"

# Dictionary to store file information
real_audio_files = [f for f in os.listdir(real_folder) if f.endswith(('.wav', '.mp3'))]
real_wav_files = [f for f in real_audio_files if f.endswith('.wav')]
real_mp3_files = [f for f in real_audio_files if f.endswith('.mp3')]
total_real_files = len(real_audio_files)

# Analyze fake data - include both .wav and .mp3 files
fake_audio_files = [f for f in os.listdir(fake_folder) if f.endswith(('.wav', '.mp3'))]
fake_wav_files = [f for f in fake_audio_files if f.endswith('.wav')]
fake_mp3_files = [f for f in fake_audio_files if f.endswith('.mp3')]
total_fake_files = len(fake_audio_files)

# TTS Model distribution - Extract from filenames
tts_model_files = {
    "EdgeTTS": [],
    "Google TTS (GTTS)": [],
    "Cambai": [],
    "Sarvam AI": []
}

# Categorize files by TTS model based on filename
for filename in fake_audio_files:
    filename_lower = filename.lower()
    if filename.startswith('edgetts'):
        tts_model_files["EdgeTTS"].append(filename)
    elif filename.startswith('gtts'):
        tts_model_files["Google TTS (GTTS)"].append(filename)
    elif filename.startswith('cambai') or filename == 'test_cambai.mp3':
        tts_model_files["Cambai"].append(filename)
    elif filename.startswith('sarvam'):
        tts_model_files["Sarvam AI"].append(filename)

# Count files per TTS model
tts_models = {model: len(files) for model, files in tts_model_files.items()}

# Analyze gender distribution in fake files
gender_distribution = {"Male": 0, "Female": 0, "Unknown": 0}
voice_types = {"Shubh (Male)": 0, "EdgeTTS Male": 0, "EdgeTTS Female": 0, "Cambai Male": 0, "Cambai Female": 0, "Sarvam Female": 0}

for filename in fake_audio_files:
    filename_lower = filename.lower()
    
    # Count gender markers
    if '_male' in filename_lower:
        gender_distribution["Male"] += 1
        if filename.startswith('edgetts'):
            voice_types["EdgeTTS Male"] += 1
        elif filename.startswith('cambai'):
            voice_types["Cambai Male"] += 1
    elif '_female' in filename_lower:
        gender_distribution["Female"] += 1
        if filename.startswith('edgetts'):
            voice_types["EdgeTTS Female"] += 1
        elif filename.startswith('cambai'):
            voice_types["Cambai Female"] += 1
        elif filename.startswith('sarvam'):
            voice_types["Sarvam Female"] += 1
    elif '_shubh_' in filename_lower:
        gender_distribution["Male"] += 1
        voice_types["Shubh (Male)"] += 1
    else:
        gender_distribution["Unknown"] += 1

# Audio format statistics
real_audio_formats = {
    "WAV": len(real_wav_files),
    "MP3": len(real_mp3_files)
}

fake_audio_formats = {
    "WAV": len(fake_wav_files),
    "MP3": len(fake_mp3_files)
}

# Create metadata report
output_file = r"D:\Tushar\hindi data\eval\eval\speaker_metadata.txt"

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("HINDI AUDIO DATASET - COMPLETE METADATA ANALYSIS\n")
    f.write("=" * 80 + "\n\n")
    
    # ========== REAL DATA SECTION ==========
    f.write("╔" + "═" * 78 + "╗\n")
    f.write("║" + " " * 25 + "REAL SPEAKER DATA" + " " * 36 + "║\n")
    f.write("╚" + "═" * 78 + "╝\n\n")
    
    f.write("SUMMARY STATISTICS - REAL DATA\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total Real Audio Files: {total_real_files}\n")
    f.write(f"  - WAV files: {real_audio_formats['WAV']}\n")
    f.write(f"  - MP3 files: {real_audio_formats['MP3']}\n")
    f.write(f"Source: Common Voice Dataset\n")
    f.write("\n")
    
    f.write("=" * 80 + "\n")
    f.write("AUDIO FORMAT DISTRIBUTION - REAL DATA\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'Format':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for format_name, count in real_audio_formats.items():
        if count > 0:
            percentage = (count / total_real_files * 100) if total_real_files > 0 else 0
            f.write(f"{format_name:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("SAMPLE FILE NAMES\n")
    f.write("-" * 80 + "\n")
    for i, filename in enumerate(real_audio_files[:5], 1):
        f.write(f"{i}. {filename}\n")
    f.write("\n")
    
    # ========== FAKE DATA SECTION ==========
    f.write("\n")
    f.write("╔" + "═" * 78 + "╗\n")
    f.write("║" + " " * 22 + "FAKE (TTS GENERATED) DATA" + " " * 32 + "║\n")
    f.write("╚" + "═" * 78 + "╝\n\n")
    
    f.write("SUMMARY STATISTICS - FAKE DATA\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total Fake Audio Files: {total_fake_files}\n")
    f.write(f"  - WAV files: {fake_audio_formats['WAV']}\n")
    f.write(f"  - MP3 files: {fake_audio_formats['MP3']}\n")
    f.write(f"TTS Models Used: {len(tts_models)}\n")
    f.write("\n")
    
    f.write("=" * 80 + "\n")
    f.write("AUDIO FORMAT DISTRIBUTION - FAKE DATA\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'Format':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for format_name, count in fake_audio_formats.items():
        percentage = (count / total_fake_files * 100) if total_fake_files > 0 else 0
        f.write(f"{format_name:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("=" * 80 + "\n")
    f.write("TTS MODEL DISTRIBUTION\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'TTS Model':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for model, count in tts_models.items():
        if count > 0:
            percentage = (count / total_fake_files * 100) if total_fake_files > 0 else 0
            f.write(f"{model:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("TTS MODEL DETAILS (Based on Filename Analysis)\n")
    f.write("-" * 80 + "\n")
    for model, files in tts_model_files.items():
        if len(files) > 0:
            f.write(f"• {model}: {len(files)} files\n")
            # Show sample filenames
            f.write(f"  Sample: {files[0]}\n")
    
    f.write("\n")
    f.write("=" * 80 + "\n")
    f.write("GENDER DISTRIBUTION IN FAKE DATA\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'Gender':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for gender, count in gender_distribution.items():
        if count > 0:
            percentage = (count / total_fake_files * 100) if total_fake_files > 0 else 0
            f.write(f"{gender:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("VOICE TYPE BREAKDOWN\n")
    f.write("-" * 80 + "\n")
    for voice_type, count in voice_types.items():
        if count > 0:
            f.write(f"  • {voice_type}: {count} files\n")
    f.write("\n")
    
    f.write("SAMPLE FILE NAMES\n")
    f.write("-" * 80 + "\n")
    # Show samples from each TTS model
    for model, files in tts_model_files.items():
        if len(files) > 0:
            f.write(f"\n{model} samples:\n")
            for i, filename in enumerate(files[:3], 1):
                f.write(f"  {i}. {filename}\n")
    f.write("\n")
    
    # ========== OVERALL SUMMARY ==========
    f.write("\n")
    f.write("╔" + "═" * 78 + "╗\n")
    f.write("║" + " " * 27 + "OVERALL SUMMARY" + " " * 36 + "║\n")
    f.write("╚" + "═" * 78 + "╝\n\n")
    
    total_all_files = total_real_files + total_fake_files
    f.write(f"Total Dataset Files: {total_all_files}\n")
    f.write(f"  - Real Audio Files: {total_real_files} ({total_real_files/total_all_files*100:.2f}%)\n")
    f.write(f"  - Fake Audio Files: {total_fake_files} ({total_fake_files/total_all_files*100:.2f}%)\n")
    f.write("\n")
    
    total_wav = real_audio_formats['WAV'] + fake_audio_formats['WAV']
    total_mp3 = real_audio_formats['MP3'] + fake_audio_formats['MP3']
    f.write("OVERALL AUDIO FORMAT DISTRIBUTION\n")
    f.write("-" * 80 + "\n")
    f.write(f"  - Total WAV files: {total_wav} ({total_wav/total_all_files*100:.2f}%)\n")
    f.write(f"  - Total MP3 files: {total_mp3} ({total_mp3/total_all_files*100:.2f}%)\n")
    f.write("\n")
    
    f.write("=" * 80 + "\n")
    f.write("END OF REPORT\n")
    f.write("=" * 80 + "\n")

print(f"Analysis complete!")
print(f"\n=== REAL DATA ===")
print(f"Total Real Audio Files: {total_real_files}")
print(f"  - WAV files: {real_audio_formats['WAV']}")
print(f"  - MP3 files: {real_audio_formats['MP3']}")
print(f"\n=== FAKE DATA ===")
print(f"Total Fake Audio Files: {total_fake_files}")
print(f"  - WAV files: {fake_audio_formats['WAV']}")
print(f"  - MP3 files: {fake_audio_formats['MP3']}")
print(f"\nTTS Models (from filename analysis):")
for model, count in tts_models.items():
    if count > 0:
        print(f"  - {model}: {count} files")
print(f"\nGender Distribution:")
for gender, count in gender_distribution.items():
    if count > 0:
        print(f"  - {gender}: {count} files")
print(f"\nVoice Types:")
for voice_type, count in voice_types.items():
    if count > 0:
        print(f"  - {voice_type}: {count} files")
print(f"\n=== OVERALL ===")
print(f"Total Dataset Files: {total_real_files + total_fake_files}")
print(f"\nMetadata saved to: {output_file}")
