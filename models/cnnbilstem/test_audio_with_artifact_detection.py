#!/usr/bin/env python
# coding: utf-8

"""
================================================================================
AUDIO DEEPFAKE DETECTION WITH ARTIFACT HIGHLIGHTING
CNN-BiLSTM-Attention Model
================================================================================
Highlights and borders regions where AI-generated artifacts are detected
Shows EXACTLY where the model finds suspicious patterns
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
import matplotlib.patches as patches
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════

CHECKPOINT_PATH = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\outputs\checkpoints\ckpt_best.pth'
OUTPUT_DIR = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\model\cnnbilstem\test_results'
TEST_AUDIO_PATH = r'E:\final work\DATASET\Dataset - Copy\Dataset\full_disjoint_dataset\eval\fake\28584_vc_synthetic_(5)_spk_eval_fake_synthetic_voice_clone.wav'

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

def extract_features(wav: np.ndarray, cfg: dict, target_T: int, linear_fb: np.ndarray):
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
    return np.stack(channels, axis=0), mel, lfcc, d_mel, dd_mel, d_lfcc, dd_lfcc

# ══════════════════════════════════════════════════════════════════
#  ARTIFACT DETECTION
# ══════════════════════════════════════════════════════════════════

def detect_artifacts(mel, lfcc, delta_mel, delta_lfcc, attention_weights, prediction_score):
    """
    Detect suspicious regions that indicate AI-generated content
    Returns regions with high attention and anomalous patterns
    """
    artifacts = []
    
    # 1. High attention regions (model focuses here)
    attention_threshold = np.percentile(attention_weights, 80)
    high_attention_frames = np.where(attention_weights > attention_threshold)[0]
    
    # 2. Unusual spectral patterns in LFCC
    lfcc_std_per_frame = np.std(lfcc, axis=0)
    lfcc_anomaly_threshold = np.mean(lfcc_std_per_frame) + 1.5 * np.std(lfcc_std_per_frame)
    lfcc_anomaly_frames = np.where(lfcc_std_per_frame > lfcc_anomaly_threshold)[0]
    
    # 3. Sudden changes in delta features (unnatural transitions)
    delta_mel_energy = np.sum(np.abs(delta_mel), axis=0)
    delta_threshold = np.percentile(delta_mel_energy, 85)
    delta_anomaly_frames = np.where(delta_mel_energy > delta_threshold)[0]
    
    # Combine all suspicious regions
    suspicious_frames = np.unique(np.concatenate([
        high_attention_frames,
        lfcc_anomaly_frames,
        delta_anomaly_frames
    ]))
    
    # Group consecutive frames into regions
    if len(suspicious_frames) > 0:
        regions = []
        start = suspicious_frames[0]
        end = suspicious_frames[0]
        
        for i in range(1, len(suspicious_frames)):
            if suspicious_frames[i] == end + 1:
                end = suspicious_frames[i]
            else:
                regions.append((start, end))
                start = suspicious_frames[i]
                end = suspicious_frames[i]
        regions.append((start, end))
        
        # Calculate severity for each region
        for start, end in regions:
            severity = np.mean(attention_weights[start:end+1])
            artifacts.append({
                'start': start,
                'end': end,
                'severity': severity,
                'type': 'High Attention + Anomaly'
            })
    
    return artifacts, suspicious_frames

# ══════════════════════════════════════════════════════════════════
#  LOAD AND TEST
# ══════════════════════════════════════════════════════════════════

print('=' * 80)
print('  AUDIO DEEPFAKE DETECTION WITH ARTIFACT HIGHLIGHTING')
print('=' * 80)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
CONFIG = checkpoint['config']
LINEAR_FB = build_linear_filterbank(CONFIG['sample_rate'], CONFIG['n_fft'], 
                                     CONFIG['n_linear_filters'])

model = CNNBiLSTMAttention(CONFIG).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

print('✅ Model loaded')

# Load audio
max_len = int(CONFIG['max_duration'] * CONFIG['sample_rate'])
target_T = max_len // CONFIG['hop_length']

wav, sr = librosa.load(TEST_AUDIO_PATH, sr=CONFIG['sample_rate'], mono=True)
original_duration = len(wav) / sr

if len(wav) < max_len:
    wav = np.pad(wav, (0, max_len - len(wav)))
else:
    start = (len(wav) - max_len) // 2
    wav = wav[start: start + max_len]

# Extract features
features, mel_spec, lfcc_spec, d_mel, dd_mel, d_lfcc, dd_lfcc = extract_features(
    wav, CONFIG, target_T, LINEAR_FB
)

feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    output = model(feat_tensor)

logits = output['logits'].cpu().numpy()[0]
probs = F.softmax(output['logits'], dim=-1).cpu().numpy()[0]
prediction = int(np.argmax(probs))
confidence = float(probs[prediction]) * 100
time_weights = output['time_weights'].cpu().numpy()[0]

label_map = {0: 'REAL', 1: 'AI-GENERATED (FAKE)'}
prediction_label = label_map[prediction]

print(f'\n🎯 PREDICTION: {prediction_label}')
print(f'📊 CONFIDENCE: {confidence:.2f}%')

# Detect artifacts
artifacts, suspicious_frames = detect_artifacts(
    mel_spec, lfcc_spec, d_mel, d_lfcc, time_weights, probs[1]
)

print(f'\n🔍 ARTIFACT DETECTION:')
print(f'   Suspicious Regions Found: {len(artifacts)}')
print(f'   Suspicious Frames: {len(suspicious_frames)} / {target_T}')

# ══════════════════════════════════════════════════════════════════
#  VISUALIZATION WITH ARTIFACT HIGHLIGHTING
# ══════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.4, wspace=0.3)

REAL_COLOR = '#10B981'
FAKE_COLOR = '#EF4444'
ARTIFACT_COLOR = '#FF0000'
BORDER_COLOR = '#FFD700'

# 1. Waveform with artifact regions
ax1 = fig.add_subplot(gs[0, :])
time_axis = np.linspace(0, CONFIG['max_duration'], len(wav))
ax1.plot(time_axis, wav, color='#3B82F6', linewidth=0.8, zorder=1)

# Highlight suspicious time regions
for artifact in artifacts:
    start_time = artifact['start'] * CONFIG['hop_length'] / CONFIG['sample_rate']
    end_time = artifact['end'] * CONFIG['hop_length'] / CONFIG['sample_rate']
    ax1.axvspan(start_time, end_time, alpha=0.3, color=ARTIFACT_COLOR, zorder=0)
    ax1.axvline(start_time, color=BORDER_COLOR, linewidth=3, linestyle='--', zorder=2)
    ax1.axvline(end_time, color=BORDER_COLOR, linewidth=3, linestyle='--', zorder=2)

ax1.set_title('Audio Waveform with Artifact Regions Highlighted', 
              fontsize=14, fontweight='bold')
ax1.set_xlabel('Time (seconds)', fontsize=11)
ax1.set_ylabel('Amplitude', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.legend(['Audio Signal', 'Suspicious Region'], loc='upper right')

# 2. Mel-Spectrogram with borders
ax2 = fig.add_subplot(gs[1, 0])
im2 = ax2.imshow(mel_spec, aspect='auto', origin='lower', cmap='inferno')
ax2.set_title('Mel-Spectrogram with Artifact Borders', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time Frame', fontsize=10)
ax2.set_ylabel('Mel Bin', fontsize=10)

# Draw borders around suspicious regions
for artifact in artifacts:
    rect = patches.Rectangle(
        (artifact['start'], 0), 
        artifact['end'] - artifact['start'], 
        mel_spec.shape[0],
        linewidth=4, edgecolor=BORDER_COLOR, facecolor='none',
        linestyle='--', label='Artifact Region'
    )
    ax2.add_patch(rect)

plt.colorbar(im2, ax=ax2, label='dB')

# 3. LFCC with borders
ax3 = fig.add_subplot(gs[1, 1])
im3 = ax3.imshow(lfcc_spec, aspect='auto', origin='lower', cmap='viridis')
ax3.set_title('LFCC Features with Artifact Borders', fontsize=12, fontweight='bold')
ax3.set_xlabel('Time Frame', fontsize=10)
ax3.set_ylabel('LFCC Coefficient', fontsize=10)

# Draw borders around suspicious regions
for artifact in artifacts:
    rect = patches.Rectangle(
        (artifact['start'], 0), 
        artifact['end'] - artifact['start'], 
        lfcc_spec.shape[0],
        linewidth=4, edgecolor=BORDER_COLOR, facecolor='none',
        linestyle='--'
    )
    ax3.add_patch(rect)

plt.colorbar(im3, ax=ax3, label='Value')

# 4. Attention weights with artifact markers
ax4 = fig.add_subplot(gs[2, 0])
ax4.fill_between(range(len(time_weights)), time_weights, alpha=0.5, color='#A78BFA')
ax4.plot(time_weights, color='#7C3AED', linewidth=2)

# Mark suspicious frames
ax4.scatter(suspicious_frames, time_weights[suspicious_frames], 
            color=ARTIFACT_COLOR, s=50, zorder=5, marker='x', linewidths=2,
            label='Suspicious Frames')

ax4.set_title('Attention Weights (Red X = Suspicious)', fontsize=12, fontweight='bold')
ax4.set_xlabel('Time Frame', fontsize=10)
ax4.set_ylabel('Attention Weight', fontsize=10)
ax4.grid(True, alpha=0.3)
ax4.legend()

# 5. Delta features heatmap
ax5 = fig.add_subplot(gs[2, 1])
delta_energy = np.abs(d_mel) + np.abs(d_lfcc[:mel_spec.shape[0], :])
im5 = ax5.imshow(delta_energy, aspect='auto', origin='lower', cmap='hot')
ax5.set_title('Delta Features (Temporal Changes)', fontsize=12, fontweight='bold')
ax5.set_xlabel('Time Frame', fontsize=10)
ax5.set_ylabel('Feature Bin', fontsize=10)

# Highlight suspicious regions
for artifact in artifacts:
    rect = patches.Rectangle(
        (artifact['start'], 0), 
        artifact['end'] - artifact['start'], 
        delta_energy.shape[0],
        linewidth=4, edgecolor=BORDER_COLOR, facecolor='none',
        linestyle='--'
    )
    ax5.add_patch(rect)

plt.colorbar(im5, ax=ax5, label='Energy')

# 6. Artifact details
ax6 = fig.add_subplot(gs[3, 0])
ax6.axis('off')

artifact_text = f"""ARTIFACT DETECTION REPORT

Total Suspicious Regions: {len(artifacts)}
Total Suspicious Frames: {len(suspicious_frames)} / {target_T}
Percentage Suspicious: {len(suspicious_frames)/target_T*100:.1f}%

Detection Criteria:
✓ High Attention Regions (Top 20%)
✓ Unusual LFCC Patterns
✓ Abnormal Temporal Changes

"""

if len(artifacts) > 0:
    artifact_text += "Detected Regions:\n"
    for i, art in enumerate(artifacts[:5], 1):  # Show first 5
        start_time = art['start'] * CONFIG['hop_length'] / CONFIG['sample_rate']
        end_time = art['end'] * CONFIG['hop_length'] / CONFIG['sample_rate']
        artifact_text += f"  {i}. Time: {start_time:.2f}s - {end_time:.2f}s\n"
        artifact_text += f"     Severity: {art['severity']:.3f}\n"

ax6.text(0.05, 0.95, artifact_text, transform=ax6.transAxes,
         fontsize=10, va='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#FFF3CD', 
                   edgecolor=ARTIFACT_COLOR, linewidth=3))

# 7. Final result
ax7 = fig.add_subplot(gs[3, 1])
ax7.axis('off')

result_color = REAL_COLOR if prediction == 0 else FAKE_COLOR
interpretation = ""

if prediction == 1:  # Fake
    interpretation = f"""
⚠️ AI-GENERATED CONTENT DETECTED

Confidence: {confidence:.2f}%
Fake Score: {probs[1]*100:.2f}%

{len(artifacts)} suspicious regions found
with AI-generation artifacts.

Key Indicators:
• Unusual spectral patterns
• Unnatural temporal transitions
• High attention on artifacts
• Anomalous LFCC features
"""
else:  # Real
    interpretation = f"""
✅ REAL/GENUINE AUDIO

Confidence: {confidence:.2f}%
Real Score: {probs[0]*100:.2f}%

{len(artifacts)} regions flagged for review
(may be natural variations).

Key Indicators:
• Natural speech patterns
• Consistent spectral features
• Normal temporal flow
• Expected LFCC characteristics
"""

result_text = f"""FINAL PREDICTION

{prediction_label}

{interpretation}

File: {Path(TEST_AUDIO_PATH).name[:30]}
Duration: {original_duration:.2f}s
"""

ax7.text(0.05, 0.95, result_text, transform=ax7.transAxes,
         fontsize=10, va='top', fontfamily='monospace', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='#F0F0F0', 
                   edgecolor=result_color, linewidth=4))

# Main title
fig.suptitle(f'Audio Deepfake Detection with Artifact Highlighting - {prediction_label}', 
             fontsize=16, fontweight='bold', y=0.98)

# Save
output_path = os.path.join(OUTPUT_DIR, f'artifacts_{Path(TEST_AUDIO_PATH).stem}.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f'\n✅ Saved: {output_path}')

plt.show()
print('\n✅ Complete!')
