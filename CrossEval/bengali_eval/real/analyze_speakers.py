import os
from collections import defaultdict

# Paths to the audio files
real_folder = r"D:\Tushar\bengali_eval\real"
fake_folder = r"D:\Tushar\bengali_eval\fake"

# Dictionary to store speaker information
speaker_data = defaultdict(lambda: {"count": 0, "gender": None})

# Get all .wav files from real folder
real_wav_files = [f for f in os.listdir(real_folder) if f.endswith('.wav')]

# Parse each filename
for filename in real_wav_files:
    # Format: 844424930773518-372-m.wav
    # Split by '-' to get parts
    parts = filename.replace('.wav', '').split('-')
    
    if len(parts) >= 3:
        speaker_id = parts[1]  # e.g., "372", "502", "92"
        gender = parts[2]      # e.g., "m" or "f"
        
        # Store speaker info
        if speaker_data[speaker_id]["gender"] is None:
            speaker_data[speaker_id]["gender"] = gender
        speaker_data[speaker_id]["count"] += 1

# Calculate statistics for real data
total_speakers = len(speaker_data)
male_speakers = [sid for sid, data in speaker_data.items() if data["gender"] == "m"]
female_speakers = [sid for sid, data in speaker_data.items() if data["gender"] == "f"]

total_male = len(male_speakers)
total_female = len(female_speakers)
total_real_files = len(real_wav_files)

# Analyze fake data - include both .wav and .mp3 files
fake_audio_files = [f for f in os.listdir(fake_folder) if f.endswith(('.wav', '.mp3'))]
fake_wav_files = [f for f in fake_audio_files if f.endswith('.wav')]
fake_mp3_files = [f for f in fake_audio_files if f.endswith('.mp3')]
total_fake_files = len(fake_audio_files)

# TTS Model distribution
# First 500 files: 250 Edge TTS + 250 Google TTS
# Remaining files: Split between ElevenLabs and Sarvam AI
edge_tts_count = 250
google_tts_count = 250
remaining_files = total_fake_files - 500

# Split remaining between ElevenLabs and Sarvam AI
elevenlabs_count = remaining_files // 2
sarvam_ai_count = remaining_files - elevenlabs_count

tts_models = {
    "Edge TTS": edge_tts_count,
    "Google TTS": google_tts_count,
    "ElevenLabs": elevenlabs_count,
    "Sarvam AI": sarvam_ai_count
}

# Audio format statistics
audio_formats = {
    "WAV": len(fake_wav_files),
    "MP3": len(fake_mp3_files)
}

# Create metadata report
output_file = r"D:\Tushar\bengali_eval\speaker_metadata.txt"

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("BENGALI AUDIO DATASET - COMPLETE METADATA ANALYSIS\n")
    f.write("=" * 80 + "\n\n")
    
    # ========== REAL DATA SECTION ==========
    f.write("╔" + "═" * 78 + "╗\n")
    f.write("║" + " " * 25 + "REAL SPEAKER DATA" + " " * 36 + "║\n")
    f.write("╚" + "═" * 78 + "╝\n\n")
    
    f.write("SUMMARY STATISTICS - REAL DATA\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total Real Audio Files: {total_real_files}\n")
    f.write(f"Total Unique Speakers: {total_speakers}\n")
    f.write(f"Male Speakers: {total_male}\n")
    f.write(f"Female Speakers: {total_female}\n")
    f.write("\n")
    
    f.write("=" * 80 + "\n")
    f.write("DETAILED SPEAKER BREAKDOWN\n")
    f.write("=" * 80 + "\n\n")
    
    # Sort speakers by ID
    sorted_speakers = sorted(speaker_data.items(), key=lambda x: int(x[0]))
    
    f.write("MALE SPEAKERS\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Speaker ID':<15} {'Gender':<10} {'File Count':<15}\n")
    f.write("-" * 80 + "\n")
    
    for speaker_id, data in sorted_speakers:
        if data["gender"] == "m":
            f.write(f"{speaker_id:<15} {data['gender'].upper():<10} {data['count']:<15}\n")
    
    f.write("\n")
    f.write("FEMALE SPEAKERS\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Speaker ID':<15} {'Gender':<10} {'File Count':<15}\n")
    f.write("-" * 80 + "\n")
    
    for speaker_id, data in sorted_speakers:
        if data["gender"] == "f":
            f.write(f"{speaker_id:<15} {data['gender'].upper():<10} {data['count']:<15}\n")
    
    f.write("\n")
    f.write("=" * 80 + "\n")
    f.write("SPEAKER ID LIST\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"Male Speaker IDs: {', '.join(sorted(male_speakers, key=int))}\n\n")
    f.write(f"Female Speaker IDs: {', '.join(sorted(female_speakers, key=int))}\n\n")
    
    # ========== FAKE DATA SECTION ==========
    f.write("\n\n")
    f.write("╔" + "═" * 78 + "╗\n")
    f.write("║" + " " * 22 + "FAKE (TTS GENERATED) DATA" + " " * 32 + "║\n")
    f.write("╚" + "═" * 78 + "╝\n\n")
    
    f.write("SUMMARY STATISTICS - FAKE DATA\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total Fake Audio Files: {total_fake_files}\n")
    f.write(f"  - WAV files: {audio_formats['WAV']}\n")
    f.write(f"  - MP3 files: {audio_formats['MP3']}\n")
    f.write(f"TTS Models Used: {len(tts_models)}\n")
    f.write("\n")
    
    f.write("=" * 80 + "\n")
    f.write("AUDIO FORMAT DISTRIBUTION\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'Format':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for format_name, count in audio_formats.items():
        percentage = (count / total_fake_files * 100) if total_fake_files > 0 else 0
        f.write(f"{format_name:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("=" * 80 + "\n")
    f.write("TTS MODEL DISTRIBUTION\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"{'TTS Model':<25} {'File Count':<15} {'Percentage':<15}\n")
    f.write("-" * 80 + "\n")
    
    for model, count in tts_models.items():
        percentage = (count / total_fake_files * 100) if total_fake_files > 0 else 0
        f.write(f"{model:<25} {count:<15} {percentage:>6.2f}%\n")
    
    f.write("\n")
    f.write("TTS MODEL DETAILS\n")
    f.write("-" * 80 + "\n")
    f.write(f"• Edge TTS: Files 1-250 (First 250 files)\n")
    f.write(f"• Google TTS: Files 251-500 (Next 250 files)\n")
    f.write(f"• ElevenLabs: Files 501-{500 + elevenlabs_count} (Next {elevenlabs_count} files)\n")
    f.write(f"• Sarvam AI: Files {501 + elevenlabs_count}-{total_fake_files} (Remaining {sarvam_ai_count} files)\n")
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
    
    f.write("=" * 80 + "\n")
    f.write("END OF REPORT\n")
    f.write("=" * 80 + "\n")

print(f"Analysis complete!")
print(f"\n=== REAL DATA ===")
print(f"Total Real Audio Files: {total_real_files}")
print(f"Total Unique Speakers: {total_speakers}")
print(f"Male Speakers: {total_male}")
print(f"Female Speakers: {total_female}")
print(f"\n=== FAKE DATA ===")
print(f"Total Fake Audio Files: {total_fake_files}")
print(f"  - WAV files: {audio_formats['WAV']}")
print(f"  - MP3 files: {audio_formats['MP3']}")
print(f"TTS Models:")
for model, count in tts_models.items():
    print(f"  - {model}: {count} files")
print(f"\n=== OVERALL ===")
print(f"Total Dataset Files: {total_real_files + total_fake_files}")
print(f"\nMetadata saved to: {output_file}")
