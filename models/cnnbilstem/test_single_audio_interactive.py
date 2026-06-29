#!/usr/bin/env python
# coding: utf-8

"""
================================================================================
SINGLE AUDIO DEEPFAKE DETECTION - INTERACTIVE VERSION
CNN-BiLSTM-Attention Model
================================================================================
Interactive version with live visualization display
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
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Use TkAgg backend for interactive display
import matplotlib
matplotlib.use('TkAgg')

# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════

# Paths - UPDATE THESE
CHECKPOINT_PATH = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\outputs\checkpoints\ckpt_best.pth'
OUTPUT_DIR = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\test_results'

# Test audio file - UPDATE THIS
TEST_AUDIO_PATH = r'E:\Dataset1\train\ai_generated\train_ai_ai_ai_genrate_00005.wav'

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ══════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURE (Same as before)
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
#  FEATURE EXTRACTION (Same as before)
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
#  MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════

print('=' * 80)
print('  SINGLE AUDIO DEEPFAKE DETECTION - INTERACTIVE')
print('=' * 80)
print(f'\nDevice: {device}')

if not os.path.exists(CHECKPOINT_PATH):
    print(f'\n❌ ERROR: Checkpoint not found')
    sys.exit(1)

if not os.path.exists(TEST_AUDIO_PATH):
    print(f'\n❌ ERROR: Audio file not found')
    print('\nPlease update TEST_AUDIO_PATH in the script.')
    sys.exit(1)

# Load model
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
CONFIG = checkpoint['config']
LINEAR_FB = build_linear_filterbank(CONFIG['sample_rate'], CONFIG['n_fft'], 
                                     CONFIG['n_linear_filters'])

model = CNNBiLSTMAttention(CONFIG).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

print('✅ Model loaded')

# Load and process audio
max_len = int(CONFIG['max_duration'] * CONFIG['sample_rate'])
target_T = max_len // CONFIG['hop_length']

wav, sr = librosa.load(TEST_AUDIO_PATH, sr=CONFIG['sample_rate'], mono=True)
original_duration = len(wav) / sr

if len(wav) < max_len:
    wav = np.pad(wav, (0, max_len - len(wav)))
else:
    start = (len(wav) - max_len) // 2
    wav = wav[start: start + max_len]

print('✅ Audio loaded')

# Extract features and predict
features, mel_spec, lfcc_spec = extract_features(wav, CONFIG, target_T, LINEAR_FB)
feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(feat_tensor)

logits = output['logits'].cpu().numpy()[0]
probs = F.softmax(output['logits'], dim=-1).cpu().numpy()[0]
prediction = int(np.argmax(probs))
confidence = float(probs[prediction]) * 100
time_weights = output['time_weights'].cpu().numpy()[0]

label_map = {0: 'REAL', 1: 'AI-GENERATED (FAKE)'}
prediction_label = label_map[prediction]

print('\n' + '=' * 80)
print('  RESULTS')
print('=' * 80)
print(f'\n🎯 PREDICTION: {prediction_label}')
print(f'📊 CONFIDENCE: {confidence:.2f}%')
print(f'\nScores:')
print(f'  Real: {probs[0]*100:.2f}%')
print(f'  Fake: {probs[1]*100:.2f}%')

# ══════════════════════════════════════════════════════════════════
#  INTERACTIVE VISUALIZATION
# ══════════════════════════════════════════════════════════════════

print('\n📊 Generating interactive visualization...')

# Create figure with white background for better visibility
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

REAL_COLOR = '#10B981'
FAKE_COLOR = '#EF4444'
result_color = REAL_COLOR if prediction == 0 else FAKE_COLOR

# 1. Waveform
ax1 = fig.add_subplot(gs[0, :])
time_axis = np.linspace(0, CONFIG['max_duration'], len(wav))
ax1.plot(time_axis, wav, color='#3B82F6', linewidth=0.8)
ax1.set_title('Audio Waveform', fontsize=14, fontweight='bold')
ax1.set_xlabel('Time (seconds)', fontsize=11)
ax1.set_ylabel('Amplitude', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, CONFIG['max_duration'])

# 2. Mel-Spectrogram
ax2 = fig.add_subplot(gs[1, 0])
im2 = ax2.imshow(mel_spec, aspect='auto', origin='lower', cmap='inferno')
ax2.set_title('Mel-Spectrogram', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time Frame', fontsize=10)
ax2.set_ylabel('Mel Bin', fontsize=10)
plt.colorbar(im2, ax=ax2, label='dB')

# 3. LFCC
ax3 = fig.add_subplot(gs[1, 1])
im3 = ax3.imshow(lfcc_spec, aspect='auto', origin='lower', cmap='viridis')
ax3.set_title('LFCC Features', fontsize=12, fontweight='bold')
ax3.set_xlabel('Time Frame', fontsize=10)
ax3.set_ylabel('LFCC Coefficient', fontsize=10)
plt.colorbar(im3, ax=ax3, label='Value')

# 4. Attention Weights
ax4 = fig.add_subplot(gs[1, 2])
ax4.fill_between(range(len(time_weights)), time_weights, alpha=0.6, color='#A78BFA')
ax4.plot(time_weights, color='#7C3AED', linewidth=2)
ax4.set_title('Attention Weights', fontsize=12, fontweight='bold')
ax4.set_xlabel('Time Frame', fontsize=10)
ax4.set_ylabel('Weight', fontsize=10)
ax4.grid(True, alpha=0.3)

# 5. Prediction Scores
ax5 = fig.add_subplot(gs[2, 0])
categories = ['Real', 'AI-Generated']
scores = [probs[0]*100, probs[1]*100]
colors = [REAL_COLOR, FAKE_COLOR]
bars = ax5.barh(categories, scores, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax5.set_xlim(0, 100)
ax5.set_xlabel('Confidence Score (%)', fontsize=10)
ax5.set_title('Classification Scores', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='x')
for i, (bar, score) in enumerate(zip(bars, scores)):
    ax5.text(score + 2, i, f'{score:.1f}%', va='center', fontweight='bold', fontsize=11)

# 6. Statistics
ax6 = fig.add_subplot(gs[2, 1])
ax6.axis('off')
stats_text = f"""FEATURE STATISTICS

Mel-Spectrogram:
  Mean: {np.mean(mel_spec):.4f}
  Std: {np.std(mel_spec):.4f}

LFCC:
  Mean: {np.mean(lfcc_spec):.4f}
  Std: {np.std(lfcc_spec):.4f}

Attention:
  Peak Frame: {np.argmax(time_weights)}
  Max Weight: {np.max(time_weights):.4f}
"""
ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes,
         fontsize=10, va='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#F0F0F0', edgecolor='gray', linewidth=2))

# 7. Result
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis('off')
result_text = f"""PREDICTION

{prediction_label}

Confidence: {confidence:.2f}%

Audio: {Path(TEST_AUDIO_PATH).name[:25]}
Duration: {original_duration:.2f}s

Model: CNN-BiLSTM-Attention
Val Acc: {checkpoint.get("val_acc", 0):.2f}%
"""
ax7.text(0.1, 0.9, result_text, transform=ax7.transAxes,
         fontsize=11, va='top', fontfamily='monospace', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='#F0F0F0', 
                   edgecolor=result_color, linewidth=4))

# Main title
fig.suptitle(f'Audio Deepfake Detection - {prediction_label}', 
             fontsize=16, fontweight='bold', y=0.98)

# Save
output_path = os.path.join(OUTPUT_DIR, f'analysis_{Path(TEST_AUDIO_PATH).stem}.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f'\n✅ Saved: {output_path}')

# Show interactive plot
print('\n📊 Displaying interactive visualization...')
print('   (Close the window to exit)')
plt.show()

print('\n✅ Complete!')
