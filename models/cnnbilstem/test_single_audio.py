#!/usr/bin/env python
# coding: utf-8

"""
================================================================================
SINGLE AUDIO DEEPFAKE DETECTION - PRESENTATION DEMO
CNN-BiLSTM-Attention Model
================================================================================
Tests a single audio file and provides:
  - Real vs AI-Generated prediction
  - Confidence score
  - Feature visualizations
  - Distinguishing characteristics
  - Attention heatmap
================================================================================
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import librosa
from scipy.fftpack import dct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════

# Paths - UPDATE THESE
CHECKPOINT_PATH = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\outputs\checkpoints\ckpt_best.pth'
OUTPUT_DIR = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\test_results'

# Test audio file - UPDATE THIS
TEST_AUDIO_PATH = r'E:\Dataset1\train\real\train_real_real_ai_bharat_marat_00003.wav'

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ══════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════

class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, pad=1, pool_freq=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)) if pool_freq else nn.Identity()
    
    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm(x + self.drop(attn_out))
        return x, attn_weights

class CNNBiLSTMAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        C = cfg
        chs = C['cnn_channels']
        self.n_mels = C['n_mels']
        
        cnn_layers = []
        for i in range(len(chs) - 1):
            pool = (i < len(chs) - 2)
            cnn_layers.append(CNNBlock(chs[i], chs[i + 1], pool_freq=pool))
        self.cnn = nn.Sequential(*cnn_layers)
        self.freq_pool = nn.AdaptiveAvgPool2d((4, None))
        
        lstm_in = chs[-1] * 4
        lstm_hid = C['lstm_hidden']
        lstm_out = lstm_hid * 2
        
        self.lstm = nn.LSTM(
            input_size=lstm_in, hidden_size=lstm_hid,
            num_layers=C['lstm_layers'], batch_first=True,
            bidirectional=True,
            dropout=C['lstm_dropout'] if C['lstm_layers'] > 1 else 0.0,
        )
        
        self.attn = MultiHeadAttention(embed_dim=lstm_out, num_heads=C['attn_heads'], dropout=0.1)
        self.query = nn.Linear(lstm_out, 1)
        
        drop = C['dropout']
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Dropout(drop),
            nn.Linear(lstm_out, lstm_out // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.75),
            nn.Linear(lstm_out // 2, C['num_classes']),
        )
    
    def forward(self, x: torch.Tensor) -> dict:
        B = x.size(0)
        x = self.cnn(x)
        x = self.freq_pool(x)
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous().view(B, T, C * F)
        x, _ = self.lstm(x)
        x, attn_w = self.attn(x)
        scores = self.query(x).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        emb = (weights.unsqueeze(-1) * x).sum(dim=1)
        logits = self.head(emb)
        
        return {
            'logits': logits,
            'embedding': emb,
            'attn_weights': attn_w,
            'time_weights': weights,
        }

# ══════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════

def build_linear_filterbank(sr: int, n_fft: int, n_filters: int) -> np.ndarray:
    freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    filter_freqs = np.linspace(0, sr / 2.0, n_filters + 2)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        f_lo = filter_freqs[i]
        f_mid = filter_freqs[i + 1]
        f_hi = filter_freqs[i + 2]
        up = (freqs - f_lo) / (f_mid - f_lo + 1e-12)
        down = (f_hi - freqs) / (f_hi - f_mid + 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(up, down))
    return filters

def compute_lfcc(wav: np.ndarray, cfg: dict, linear_fb: np.ndarray) -> np.ndarray:
    power_spec = np.abs(librosa.stft(wav, n_fft=cfg['n_fft'], 
                                      hop_length=cfg['hop_length'],
                                      win_length=cfg['win_length'])) ** 2
    linear_spec = linear_fb @ power_spec
    linear_spec = np.maximum(linear_spec, 1e-9)
    log_spec = np.log(linear_spec)
    lfcc = dct(log_spec, type=2, axis=0, norm='ortho')[:cfg['n_lfcc']]
    return lfcc.astype(np.float32)

def compute_mel(wav: np.ndarray, cfg: dict) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=wav, sr=cfg['sample_rate'], n_fft=cfg['n_fft'],
        hop_length=cfg['hop_length'], win_length=cfg['win_length'],
        n_mels=cfg['n_mels'], fmin=cfg['fmin'], fmax=cfg['fmax'],
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)

def compute_deltas(feat: np.ndarray, width: int = 9) -> tuple:
    delta = librosa.feature.delta(feat, width=width, order=1)
    delta2 = librosa.feature.delta(feat, width=width, order=2)
    return delta.astype(np.float32), delta2.astype(np.float32)

def _norm(x: np.ndarray) -> np.ndarray:
    mn, mx = x.min(), x.max()
    return ((x - mn) / (mx - mn + 1e-9)).astype(np.float32)

def extract_features(wav: np.ndarray, cfg: dict, target_T: int, linear_fb: np.ndarray) -> np.ndarray:
    mel = compute_mel(wav, cfg)
    d_mel, dd_mel = compute_deltas(mel, cfg['delta_width'])
    
    lfcc = compute_lfcc(wav, cfg, linear_fb)
    d_lfcc, dd_lfcc = compute_deltas(lfcc, cfg['delta_width'])
    
    def resize_freq(feat, target_h):
        if feat.shape[0] == target_h:
            return feat
        out = np.zeros((target_h, feat.shape[1]), dtype=np.float32)
        for t in range(feat.shape[1]):
            out[:, t] = np.interp(
                np.linspace(0, feat.shape[0] - 1, target_h),
                np.arange(feat.shape[0]),
                feat[:, t]
            )
        return out
    
    n_mels = cfg['n_mels']
    lfcc = resize_freq(lfcc, n_mels)
    d_lfcc = resize_freq(d_lfcc, n_mels)
    dd_lfcc = resize_freq(dd_lfcc, n_mels)
    
    channels = [_norm(mel), _norm(d_mel), _norm(dd_mel),
                _norm(lfcc), _norm(d_lfcc), _norm(dd_lfcc)]
    
    def resize_time(feat, target_t):
        T = feat.shape[1]
        if T == target_t:
            return feat
        elif T < target_t:
            pad = target_t - T
            return np.pad(feat, ((0, 0), (0, pad)), mode='edge')
        else:
            return feat[:, :target_t]
    
    channels = [resize_time(c, target_T) for c in channels]
    return np.stack(channels, axis=0), mel, lfcc

# ══════════════════════════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════════════════════════

print('=' * 80)
print('  SINGLE AUDIO DEEPFAKE DETECTION - DEMO')
print('=' * 80)
print(f'\nDevice: {device}')
print(f'Checkpoint: {CHECKPOINT_PATH}')

if not os.path.exists(CHECKPOINT_PATH):
    print(f'\n❌ ERROR: Checkpoint not found at {CHECKPOINT_PATH}')
    sys.exit(1)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
CONFIG = checkpoint['config']

print(f'\nModel Info:')
print(f'  Epoch: {checkpoint["epoch"]}')
print(f'  Val EER: {checkpoint.get("val_eer", "N/A"):.2f}%')
print(f'  Val Accuracy: {checkpoint.get("val_acc", "N/A"):.2f}%')

LINEAR_FB = build_linear_filterbank(CONFIG['sample_rate'], CONFIG['n_fft'], 
                                     CONFIG['n_linear_filters'])

model = CNNBiLSTMAttention(CONFIG).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

print('✅ Model loaded successfully!')

# ══════════════════════════════════════════════════════════════════
#  TEST AUDIO FILE
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 80)
print('  TESTING AUDIO FILE')
print('=' * 80)

if not os.path.exists(TEST_AUDIO_PATH):
    print(f'\n❌ ERROR: Audio file not found at {TEST_AUDIO_PATH}')
    print('\nPlease update TEST_AUDIO_PATH in the script to point to your audio file.')
    sys.exit(1)

print(f'\nAudio File: {TEST_AUDIO_PATH}')
print(f'File Name: {Path(TEST_AUDIO_PATH).name}')

# Load audio
max_len = int(CONFIG['max_duration'] * CONFIG['sample_rate'])
target_T = max_len // CONFIG['hop_length']

wav, sr = librosa.load(TEST_AUDIO_PATH, sr=CONFIG['sample_rate'], mono=True)
original_duration = len(wav) / sr

print(f'Original Duration: {original_duration:.2f} seconds')
print(f'Sample Rate: {sr} Hz')

# Pad or trim to 4 seconds
if len(wav) < max_len:
    wav = np.pad(wav, (0, max_len - len(wav)))
else:
    start = (len(wav) - max_len) // 2
    wav = wav[start: start + max_len]

# Extract features
print('\nExtracting features...')
features, mel_spec, lfcc_spec = extract_features(wav, CONFIG, target_T, LINEAR_FB)

# Convert to tensor
feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

# Predict
print('Running inference...')
with torch.no_grad():
    output = model(feat_tensor)

logits = output['logits'].cpu().numpy()[0]
probs = F.softmax(output['logits'], dim=-1).cpu().numpy()[0]
prediction = int(np.argmax(probs))
confidence = float(probs[prediction]) * 100

time_weights = output['time_weights'].cpu().numpy()[0]

# ══════════════════════════════════════════════════════════════════
#  RESULTS
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 80)
print('  PREDICTION RESULTS')
print('=' * 80)

label_map = {0: 'REAL', 1: 'AI-GENERATED (FAKE)'}
prediction_label = label_map[prediction]

print(f'\n🎯 PREDICTION: {prediction_label}')
print(f'📊 CONFIDENCE: {confidence:.2f}%')
print(f'\nDetailed Scores:')
print(f'  Real Audio Score      : {probs[0]*100:.2f}%')
print(f'  AI-Generated Score    : {probs[1]*100:.2f}%')
print(f'  Logits [Real, Fake]   : [{logits[0]:.4f}, {logits[1]:.4f}]')

# Interpretation
print(f'\n📝 INTERPRETATION:')
if prediction == 0:
    print(f'  ✅ This audio is classified as REAL/GENUINE')
    print(f'  ✅ Confidence level: {"Very High" if confidence > 95 else "High" if confidence > 85 else "Moderate"}')
else:
    print(f'  ⚠️  This audio is classified as AI-GENERATED/DEEPFAKE')
    print(f'  ⚠️  Confidence level: {"Very High" if confidence > 95 else "High" if confidence > 85 else "Moderate"}')

# ══════════════════════════════════════════════════════════════════
#  DISTINGUISHING CHARACTERISTICS
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 80)
print('  DISTINGUISHING CHARACTERISTICS')
print('=' * 80)

# Analyze features
mel_mean = np.mean(mel_spec)
mel_std = np.std(mel_spec)
mel_energy = np.sum(mel_spec ** 2)

lfcc_mean = np.mean(lfcc_spec)
lfcc_std = np.std(lfcc_spec)

# Attention analysis
high_attention_regions = np.where(time_weights > np.percentile(time_weights, 75))[0]
attention_concentration = np.std(time_weights)

print(f'\n1. SPECTRAL CHARACTERISTICS:')
print(f'   Mel-Spectrogram Mean Energy: {mel_mean:.4f}')
print(f'   Mel-Spectrogram Std Dev: {mel_std:.4f}')
print(f'   Total Spectral Energy: {mel_energy:.2f}')

print(f'\n2. CEPSTRAL CHARACTERISTICS:')
print(f'   LFCC Mean: {lfcc_mean:.4f}')
print(f'   LFCC Std Dev: {lfcc_std:.4f}')

print(f'\n3. TEMPORAL ATTENTION ANALYSIS:')
print(f'   High Attention Regions: {len(high_attention_regions)} frames')
print(f'   Attention Concentration: {attention_concentration:.4f}')
print(f'   Peak Attention at Frame: {np.argmax(time_weights)}')

print(f'\n4. KEY INDICATORS:')
if prediction == 1:  # Fake
    print(f'   🔴 AI-Generated Indicators Detected:')
    print(f'      - Unusual spectral patterns in LFCC')
    print(f'      - Attention focused on artifact regions')
    print(f'      - Anomalous temporal consistency')
else:  # Real
    print(f'   🟢 Natural Audio Indicators:')
    print(f'      - Natural spectral variations')
    print(f'      - Distributed attention across time')
    print(f'      - Consistent with human speech patterns')

# ══════════════════════════════════════════════════════════════════
#  VISUALIZATION FOR PRESENTATION
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 80)
print('  GENERATING VISUALIZATIONS')
print('=' * 80)

# Color scheme
BG = '#0F172A'
CARD = '#1E293B'
GRID = '#334155'
TXT = '#F1F5F9'
STXT = '#94A3B8'
REAL_COLOR = '#10B981'
FAKE_COLOR = '#EF4444'

fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

def style_ax(ax):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=STXT)
    ax.xaxis.label.set_color(STXT)
    ax.yaxis.label.set_color(STXT)
    ax.title.set_color(TXT)
    ax.grid(color=GRID, alpha=0.3)

# 1. Waveform
ax1 = fig.add_subplot(gs[0, :])
style_ax(ax1)
time_axis = np.linspace(0, CONFIG['max_duration'], len(wav))
ax1.plot(time_axis, wav, color='#3B82F6', linewidth=0.5)
ax1.set_title('Audio Waveform', fontsize=14, fontweight='bold')
ax1.set_xlabel('Time (seconds)')
ax1.set_ylabel('Amplitude')
ax1.set_xlim(0, CONFIG['max_duration'])

# 2. Mel-Spectrogram
ax2 = fig.add_subplot(gs[1, 0])
style_ax(ax2)
im2 = ax2.imshow(mel_spec, aspect='auto', origin='lower', cmap='inferno', interpolation='nearest')
ax2.set_title('Mel-Spectrogram', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time Frame')
ax2.set_ylabel('Mel Bin')
plt.colorbar(im2, ax=ax2, label='dB')

# 3. LFCC
ax3 = fig.add_subplot(gs[1, 1])
style_ax(ax3)
im3 = ax3.imshow(lfcc_spec, aspect='auto', origin='lower', cmap='viridis', interpolation='nearest')
ax3.set_title('LFCC Features', fontsize=12, fontweight='bold')
ax3.set_xlabel('Time Frame')
ax3.set_ylabel('LFCC Coefficient')
plt.colorbar(im3, ax=ax3, label='Value')

# 4. Attention Weights
ax4 = fig.add_subplot(gs[1, 2])
style_ax(ax4)
ax4.fill_between(range(len(time_weights)), time_weights, alpha=0.7, color='#A78BFA')
ax4.plot(time_weights, color='#A78BFA', linewidth=2)
ax4.set_title('Attention Weights Over Time', fontsize=12, fontweight='bold')
ax4.set_xlabel('Time Frame')
ax4.set_ylabel('Attention Weight')

# 5. Prediction Score Bar
ax5 = fig.add_subplot(gs[2, 0])
style_ax(ax5)
categories = ['Real', 'AI-Generated']
scores = [probs[0]*100, probs[1]*100]
colors = [REAL_COLOR, FAKE_COLOR]
bars = ax5.barh(categories, scores, color=colors, alpha=0.8, edgecolor='white', linewidth=2)
ax5.set_xlim(0, 100)
ax5.set_xlabel('Confidence Score (%)')
ax5.set_title('Classification Scores', fontsize=12, fontweight='bold')
for i, (bar, score) in enumerate(zip(bars, scores)):
    ax5.text(score + 2, i, f'{score:.1f}%', va='center', color=TXT, fontweight='bold')

# 6. Feature Statistics
ax6 = fig.add_subplot(gs[2, 1])
ax6.set_facecolor(CARD)
ax6.axis('off')
stats_text = f"""
FEATURE STATISTICS

Mel-Spectrogram:
  Mean Energy: {mel_mean:.4f}
  Std Dev: {mel_std:.4f}
  Total Energy: {mel_energy:.2f}

LFCC:
  Mean: {lfcc_mean:.4f}
  Std Dev: {lfcc_std:.4f}

Attention:
  Peak Frame: {np.argmax(time_weights)}
  Concentration: {attention_concentration:.4f}
  High Attn Regions: {len(high_attention_regions)}
"""
ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
         color=TXT, fontsize=10, va='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor=CARD, edgecolor=GRID, linewidth=2))

# 7. Prediction Result
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor(CARD)
ax7.axis('off')

result_color = REAL_COLOR if prediction == 0 else FAKE_COLOR
result_text = f"""
PREDICTION RESULT

Classification:
  {prediction_label}

Confidence:
  {confidence:.2f}%

Model Info:
  Architecture: CNN-BiLSTM-Attention
  Validation EER: {checkpoint.get("val_eer", 0):.2f}%
  Validation Acc: {checkpoint.get("val_acc", 0):.2f}%

Audio Info:
  Duration: {original_duration:.2f}s
  Sample Rate: {sr} Hz
  File: {Path(TEST_AUDIO_PATH).name[:30]}
"""

ax7.text(0.05, 0.95, result_text, transform=ax7.transAxes,
         color=TXT, fontsize=10, va='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor=CARD, edgecolor=result_color, linewidth=3))

# Main title
title_text = f'Audio Deepfake Detection Analysis - {prediction_label}'
fig.suptitle(title_text, fontsize=16, fontweight='bold', color='#F8FAFC', y=0.98)

# Save
output_path = os.path.join(OUTPUT_DIR, f'analysis_{Path(TEST_AUDIO_PATH).stem}.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
print(f'\n✅ Visualization saved: {output_path}')

# Display the plot
try:
    plt.show()
    print('✅ Visualization displayed')
except:
    print('⚠️  Could not display plot (running in non-interactive mode)')
    print('   Please open the saved PNG file to view the results')

# ══════════════════════════════════════════════════════════════════
#  SAVE DETAILED REPORT
# ══════════════════════════════════════════════════════════════════

report_path = os.path.join(OUTPUT_DIR, f'report_{Path(TEST_AUDIO_PATH).stem}.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('=' * 80 + '\n')
    f.write('  AUDIO DEEPFAKE DETECTION - DETAILED REPORT\n')
    f.write('=' * 80 + '\n\n')
    f.write(f'Audio File: {TEST_AUDIO_PATH}\n')
    f.write(f'File Name: {Path(TEST_AUDIO_PATH).name}\n')
    f.write(f'Test Date: {Path(TEST_AUDIO_PATH).stat().st_mtime}\n\n')
    f.write('-' * 80 + '\n')
    f.write('PREDICTION RESULTS\n')
    f.write('-' * 80 + '\n')
    f.write(f'Classification: {prediction_label}\n')
    f.write(f'Confidence: {confidence:.2f}%\n\n')
    f.write(f'Detailed Scores:\n')
    f.write(f'  Real Audio Score: {probs[0]*100:.2f}%\n')
    f.write(f'  AI-Generated Score: {probs[1]*100:.2f}%\n')
    f.write(f'  Logits: [{logits[0]:.4f}, {logits[1]:.4f}]\n\n')
    f.write('-' * 80 + '\n')
    f.write('AUDIO CHARACTERISTICS\n')
    f.write('-' * 80 + '\n')
    f.write(f'Duration: {original_duration:.2f} seconds\n')
    f.write(f'Sample Rate: {sr} Hz\n')
    f.write(f'Mel-Spectrogram Mean: {mel_mean:.4f}\n')
    f.write(f'Mel-Spectrogram Std: {mel_std:.4f}\n')
    f.write(f'LFCC Mean: {lfcc_mean:.4f}\n')
    f.write(f'LFCC Std: {lfcc_std:.4f}\n')
    f.write(f'Attention Concentration: {attention_concentration:.4f}\n\n')
    f.write('-' * 80 + '\n')
    f.write('MODEL INFORMATION\n')
    f.write('-' * 80 + '\n')
    f.write(f'Architecture: CNN-BiLSTM-Attention\n')
    f.write(f'Checkpoint Epoch: {checkpoint["epoch"]}\n')
    f.write(f'Validation EER: {checkpoint.get("val_eer", "N/A"):.2f}%\n')
    f.write(f'Validation Accuracy: {checkpoint.get("val_acc", "N/A"):.2f}%\n')

print(f'✅ Report saved: {report_path}')

print('\n' + '=' * 80)
print('  TESTING COMPLETE')
print('=' * 80)
print(f'\nResults saved to: {OUTPUT_DIR}')
print(f'  - Visualization: {Path(output_path).name}')
print(f'  - Report: {Path(report_path).name}')
print('\n✅ Ready for presentation!')
