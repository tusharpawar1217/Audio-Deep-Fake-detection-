#!/usr/bin/env python
# coding: utf-8

"""
╔══════════════════════════════════════════════════════════════════╗
║  CNN-BiLSTM-Attention Model Evaluation Script                   ║
║  Evaluates best checkpoint with comprehensive metrics           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import librosa
from scipy.fftpack import dct
from pathlib import Path
from typing import List, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, roc_auc_score, accuracy_score,
    confusion_matrix, classification_report
)
from tqdm.auto import tqdm
import datetime

# ══════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════

# Paths - Update these to match your structure
EVAL_DIR = r'E:\Tushar\SwarPariksha\eval'
DATASET_ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))  # Go up two levels from eval/eval
CHECKPOINT_PATH = os.path.join(os.getcwd(), 'outputs', 'checkpoints', 'ckpt_best.pth')  # Use local checkpoint
OUTPUT_DIR = os.path.join(os.getcwd(), 'outputs1', 'evaluation1')  # Use local output directory

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use the specified eval directory and try to find dev directory
DEV_DIR = os.path.join(os.path.dirname(EVAL_DIR), 'dev')  # Look for dev at same level as eval

print(f'\n{"="*70}')
print(f'  EVALUATION SCRIPT - CNN-BiLSTM-Attention')
print(f'{"="*70}')
print(f'\nEVAL Dir    : {EVAL_DIR}')
print(f'DEV Dir     : {DEV_DIR}')
print(f'Checkpoint  : {CHECKPOINT_PATH}')
print(f'Output Dir  : {OUTPUT_DIR}')

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'\n✅ Device: {device}')
if device.type == 'cuda':
    print(f'   GPU : {torch.cuda.get_device_name(0)}')

# Config from checkpoint (will be loaded)
CONFIG = None

# ══════════════════════════════════════════════════════════════════
#  Feature Extraction Functions
# ══════════════════════════════════════════════════════════════════

def build_linear_filterbank(sr: int, n_fft: int, n_filters: int) -> np.ndarray:
    """Build a triangular linear filterbank evenly spaced in Hz."""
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
    """Compute LFCC (Linear Frequency Cepstral Coefficients)."""
    power_spec = np.abs(
        librosa.stft(
            wav,
            n_fft=cfg['n_fft'],
            hop_length=cfg['hop_length'],
            win_length=cfg['win_length'],
        )
    ) ** 2
    linear_spec = linear_fb @ power_spec
    linear_spec = np.maximum(linear_spec, 1e-9)
    log_spec = np.log(linear_spec)
    lfcc = dct(log_spec, type=2, axis=0, norm='ortho')[:cfg['n_lfcc']]
    return lfcc.astype(np.float32)

def compute_mel(wav: np.ndarray, cfg: dict) -> np.ndarray:
    """Compute log-Mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=cfg['sample_rate'],
        n_fft=cfg['n_fft'],
        hop_length=cfg['hop_length'],
        win_length=cfg['win_length'],
        n_mels=cfg['n_mels'],
        fmin=cfg['fmin'],
        fmax=cfg['fmax'],
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)

def compute_deltas(feat: np.ndarray, width: int = 9) -> tuple:
    """Compute delta and delta-delta features."""
    delta = librosa.feature.delta(feat, width=width, order=1)
    delta2 = librosa.feature.delta(feat, width=width, order=2)
    return delta.astype(np.float32), delta2.astype(np.float32)

def _norm(x: np.ndarray) -> np.ndarray:
    """Normalize to [0, 1]."""
    mn, mx = x.min(), x.max()
    return ((x - mn) / (mx - mn + 1e-9)).astype(np.float32)

def extract_features(wav: np.ndarray, cfg: dict, target_T: int, linear_fb: np.ndarray) -> np.ndarray:
    """Extract 6-channel features: Mel+Δ+ΔΔ, LFCC+Δ+ΔΔ."""
    # Mel branch
    mel = compute_mel(wav, cfg)
    d_mel, dd_mel = compute_deltas(mel, cfg['delta_width'])
    
    # LFCC branch
    lfcc = compute_lfcc(wav, cfg, linear_fb)
    d_lfcc, dd_lfcc = compute_deltas(lfcc, cfg['delta_width'])
    
    # Resize LFCC to match mel dimensions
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
    
    # Normalize
    channels = [_norm(mel), _norm(d_mel), _norm(dd_mel),
                _norm(lfcc), _norm(d_lfcc), _norm(dd_lfcc)]
    
    # Adjust time axis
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
    return np.stack(channels, axis=0)

# ══════════════════════════════════════════════════════════════════
#  Dataset Class
# ══════════════════════════════════════════════════════════════════

AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}

class AudioDeepfakeDataset(Dataset):
    """Dataset for audio deepfake detection."""
    
    def __init__(self, root: str, cfg: dict, linear_fb: np.ndarray):
        self.cfg = cfg
        self.linear_fb = linear_fb
        self.sr = cfg['sample_rate']
        self.max_len = int(cfg['max_duration'] * cfg['sample_rate'])
        self.target_T = self.max_len // cfg['hop_length']
        
        self.samples: List[Tuple[str, int]] = []
        for label, sub in [(0, 'real'), (1, 'fake')]:
            folder = Path(root) / sub
            if not folder.exists():
                print(f'  WARNING: {folder} not found')
                continue
            for f in folder.rglob('*'):
                if f.suffix.lower() in AUDIO_EXT:
                    self.samples.append((str(f), label))
        
        nr = sum(l == 0 for _, l in self.samples)
        nf = sum(l == 1 for _, l in self.samples)
        print(f'  [{Path(root).name}]  {len(self.samples)} files  '
              f'({nr} real / {nf} fake)')
    
    def _load(self, path: str) -> np.ndarray:
        wav, _ = librosa.load(path, sr=self.sr, mono=True)
        if len(wav) < self.max_len:
            wav = np.pad(wav, (0, self.max_len - len(wav)))
        else:
            start = (len(wav) - self.max_len) // 2
            wav = wav[start: start + self.max_len]
        return wav.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        wav = self._load(path)
        feat = extract_features(wav, self.cfg, self.target_T, self.linear_fb)
        return (torch.tensor(feat, dtype=torch.float32),
                torch.tensor(label, dtype=torch.long))

# ══════════════════════════════════════════════════════════════════
#  Model Architecture
# ══════════════════════════════════════════════════════════════════

class CNNBlock(nn.Module):
    """Conv2d → BatchNorm → GELU → optional pooling."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, pad=1, pool_freq=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)) if pool_freq else nn.Identity()
    
    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))

class MultiHeadAttention(nn.Module):
    """Lightweight scaled dot-product attention over time steps."""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm(x + self.drop(attn_out))
        return x, attn_weights

class CNNBiLSTMAttention(nn.Module):
    """CNN → BiLSTM → Multi-Head Attention → Classifier."""
    
    def __init__(self, cfg: dict):
        super().__init__()
        
        C = cfg
        chs = C['cnn_channels']
        self.n_mels = C['n_mels']
        
        # CNN encoder
        cnn_layers = []
        for i in range(len(chs) - 1):
            pool = (i < len(chs) - 2)
            cnn_layers.append(CNNBlock(chs[i], chs[i + 1], pool_freq=pool))
        self.cnn = nn.Sequential(*cnn_layers)
        
        self.freq_pool = nn.AdaptiveAvgPool2d((4, None))
        
        lstm_in = chs[-1] * 4
        lstm_hid = C['lstm_hidden']
        lstm_out = lstm_hid * 2
        
        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=lstm_hid,
            num_layers=C['lstm_layers'],
            batch_first=True,
            bidirectional=True,
            dropout=C['lstm_dropout'] if C['lstm_layers'] > 1 else 0.0,
        )
        
        # Multi-Head Attention
        self.attn = MultiHeadAttention(
            embed_dim=lstm_out,
            num_heads=C['attn_heads'],
            dropout=0.1,
        )
        self.query = nn.Linear(lstm_out, 1)
        
        # Classifier head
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
        
        # CNN
        x = self.cnn(x)
        x = self.freq_pool(x)
        
        # Reshape
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous().view(B, T, C * F)
        
        # BiLSTM
        x, _ = self.lstm(x)
        
        # Attention
        x, attn_w = self.attn(x)
        
        # Weighted pooling
        scores = self.query(x).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        emb = (weights.unsqueeze(-1) * x).sum(dim=1)
        
        # Classify
        logits = self.head(emb)
        
        return {
            'logits': logits,
            'embedding': emb,
            'attn_weights': attn_w,
            'time_weights': weights,
        }

# ══════════════════════════════════════════════════════════════════
#  Metrics Functions
# ══════════════════════════════════════════════════════════════════

def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple:
    """Equal Error Rate (%) and decision threshold."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])

def compute_tdcf(labels: np.ndarray, scores: np.ndarray,
                  p: float = 0.05, cm: float = 1.0, cfa: float = 10.0) -> float:
    """Normalised minimum tandem-DCF (ASVspoof metric)."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    cost = cm * p * fnr + cfa * (1 - p) * fpr
    norm = min(cm * p, cfa * (1 - p))
    return float(np.min(cost) / norm)

# ══════════════════════════════════════════════════════════════════
#  Load Checkpoint and Config
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 70)
print('  LOADING CHECKPOINT')
print('=' * 70)

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(f'Checkpoint not found: {CHECKPOINT_PATH}')

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
CONFIG = checkpoint.get('config', {})

print(f'  Checkpoint: {CHECKPOINT_PATH}')
print(f'  Epoch     : {checkpoint["epoch"]}')
print(f'  Val EER   : {checkpoint.get("val_eer", "N/A"):.2f}%' if 'val_eer' in checkpoint else '  Val EER   : N/A')
print(f'  Val AUC   : {checkpoint.get("val_auc", "N/A"):.2f}%' if 'val_auc' in checkpoint else '  Val AUC   : N/A')
print(f'  Val Acc   : {checkpoint.get("val_acc", "N/A"):.2f}%' if 'val_acc' in checkpoint else '  Val Acc   : N/A')

# Build linear filterbank
LINEAR_FB = build_linear_filterbank(
    CONFIG['sample_rate'], CONFIG['n_fft'], CONFIG['n_linear_filters']
)

# Initialize model
print('\n  Building model...')
model = CNNBiLSTMAttention(CONFIG).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

print('✅ Model loaded successfully!')

# ══════════════════════════════════════════════════════════════════
#  Load Datasets
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 70)
print('  LOADING DATASETS')
print('=' * 70)

eval_ds = AudioDeepfakeDataset(EVAL_DIR, CONFIG, LINEAR_FB)

# Only load dev dataset if the directory exists
dev_ds = None
if os.path.exists(DEV_DIR):
    dev_ds = AudioDeepfakeDataset(DEV_DIR, CONFIG, LINEAR_FB)
else:
    print(f'  WARNING: DEV directory not found at {DEV_DIR}')
    print(f'  Will only evaluate on EVAL dataset')

if len(eval_ds) == 0:
    raise ValueError(f'No samples found in EVAL dataset at {EVAL_DIR}')

eval_loader = DataLoader(
    eval_ds, batch_size=CONFIG['batch_size'],
    shuffle=False, num_workers=0,
    pin_memory=False  # Disable pin_memory for CPU
)

dev_loader = None
if dev_ds is not None and len(dev_ds) > 0:
    dev_loader = DataLoader(
        dev_ds, batch_size=CONFIG['batch_size'],
        shuffle=False, num_workers=0,
        pin_memory=False  # Disable pin_memory for CPU
    )

# ══════════════════════════════════════════════════════════════════
#  Evaluation Function
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_model(loader, dataset_name='EVAL'):
    """Comprehensive evaluation on a dataset."""
    model.eval()
    
    all_labels = []
    all_scores = []
    all_preds = []
    
    print(f'\n  Evaluating {dataset_name} set...')
    for feats, labels in tqdm(loader, desc=f'  [{dataset_name}]'):
        feats = feats.to(device)
        labels = labels.to(device)
        
        # Use autocast only if CUDA is available
        if device.type == 'cuda':
            with torch.amp.autocast('cuda', enabled=CONFIG.get('use_amp', False)):
                out = model(feats)
        else:
            out = model(feats)
        
        probs = F.softmax(out['logits'], dim=-1)[:, 1]  # P(fake)
        preds = out['logits'].argmax(dim=-1)
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
    
    labels = np.array(all_labels)
    scores = np.array(all_scores)
    preds = np.array(all_preds)
    
    # Compute metrics
    accuracy = accuracy_score(labels, preds) * 100
    eer, eer_threshold = compute_eer(labels, scores)
    auc = roc_auc_score(labels, scores) * 100
    tdcf = compute_tdcf(labels, scores)
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    
    # Classification report
    report = classification_report(
        labels, preds,
        target_names=['Real', 'Fake'],
        digits=4
    )
    
    results = {
        'dataset': dataset_name,
        'accuracy': accuracy,
        'eer': eer,
        'eer_threshold': eer_threshold,
        'auc': auc,
        'tdcf': tdcf,
        'confusion_matrix': cm.tolist(),
        'labels': labels,
        'scores': scores,
        'preds': preds,
        'report': report
    }
    
    return results

# ══════════════════════════════════════════════════════════════════
#  Run Evaluation
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 70)
print('  RUNNING EVALUATION')
print('=' * 70)

eval_results = evaluate_model(eval_loader, 'EVAL')
dev_results = None
if dev_loader is not None:
    dev_results = evaluate_model(dev_loader, 'DEV')

# ══════════════════════════════════════════════════════════════════
#  Print Results
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 70)
print('  EVALUATION RESULTS')
print('=' * 70)

# Always print EVAL results
print(f'\n  [EVAL]')
print(f'    Accuracy      : {eval_results["accuracy"]:.2f}%')
print(f'    EER           : {eval_results["eer"]:.2f}%')
print(f'    EER Threshold : {eval_results["eer_threshold"]:.4f}')
print(f'    AUC-ROC       : {eval_results["auc"]:.2f}%')
print(f'    t-DCF         : {eval_results["tdcf"]:.4f}')
print(f'\n  Classification Report:')
print(eval_results["report"])

# Print DEV results only if available
if dev_results is not None:
    print(f'\n  [DEV]')
    print(f'    Accuracy      : {dev_results["accuracy"]:.2f}%')
    print(f'    EER           : {dev_results["eer"]:.2f}%')
    print(f'    EER Threshold : {dev_results["eer_threshold"]:.4f}')
    print(f'    AUC-ROC       : {dev_results["auc"]:.2f}%')
    print(f'    t-DCF         : {dev_results["tdcf"]:.4f}')
    print(f'\n  Classification Report:')
    print(dev_results["report"])

# ══════════════════════════════════════════════════════════════════
#  Save Results to JSON
# ══════════════════════════════════════════════════════════════════

results_dict = {
    'timestamp': datetime.datetime.now().isoformat(),
    'model': 'CNN-BiLSTM-Attention',
    'checkpoint': CHECKPOINT_PATH,
    'checkpoint_epoch': checkpoint['epoch'],
    'eval': {
        'accuracy': float(eval_results['accuracy']),
        'eer': float(eval_results['eer']),
        'eer_threshold': float(eval_results['eer_threshold']),
        'auc': float(eval_results['auc']),
        'tdcf': float(eval_results['tdcf']),
        'confusion_matrix': eval_results['confusion_matrix']
    }
}

# Add dev results only if available
if dev_results is not None:
    results_dict['dev'] = {
        'accuracy': float(dev_results['accuracy']),
        'eer': float(dev_results['eer']),
        'eer_threshold': float(dev_results['eer_threshold']),
        'auc': float(dev_results['auc']),
        'tdcf': float(dev_results['tdcf']),
        'confusion_matrix': dev_results['confusion_matrix']
    }

json_path = os.path.join(OUTPUT_DIR, 'evaluation_results.json')
with open(json_path, 'w') as f:
    json.dump(results_dict, f, indent=2)
print(f'\n✅ Results saved to: {json_path}')

# ══════════════════════════════════════════════════════════════════
#  Visualization Settings
# ══════════════════════════════════════════════════════════════════

BG = '#0F172A'
CARD = '#1E293B'
GRID = '#334155'
TXT = '#F1F5F9'
STXT = '#94A3B8'
COLORS = {'eval': '#3B82F6', 'dev': '#F97316', 'best': '#EF4444'}

# ══════════════════════════════════════════════════════════════════
#  Plot 1: Confusion Matrices
# ══════════════════════════════════════════════════════════════════

# Determine number of subplots based on available data
n_plots = 1 if dev_results is None else 2
fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
fig.patch.set_facecolor(BG)

# Handle single subplot case
if n_plots == 1:
    axes = [axes]

# Plot EVAL results
results_list = [eval_results]
if dev_results is not None:
    results_list.append(dev_results)

for ax, results in zip(axes, results_list):
    cm = np.array(results['confusion_matrix'])
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    
    # Annotations with percentages and counts
    ann = np.array([
        [f'{v:.1f}%\n({cm[i, j]})' for j, v in enumerate(r)]
        for i, r in enumerate(cmn)
    ])
    
    ax.set_facecolor(CARD)
    sns.heatmap(
        cmn, annot=ann, fmt='', ax=ax, cmap='Blues',
        xticklabels=['Real', 'Fake'],
        yticklabels=['Real', 'Fake'],
        linewidths=0.5, linecolor=GRID,
        cbar_kws={'label': 'Recall %'},
    )
    
    ax.set_title(
        f'{results["dataset"]} Set\n'
        f'Acc={results["accuracy"]:.1f}%  EER={results["eer"]:.1f}%',
        color=TXT, fontsize=13, fontweight='bold'
    )
    ax.set_xlabel('Predicted', color=STXT)
    ax.set_ylabel('True', color=STXT)
    ax.tick_params(colors=STXT)

plt.suptitle(
    'Confusion Matrices — CNN-BiLSTM-Attention',
    color='#F8FAFC', fontsize=15, fontweight='bold', y=1.02
)
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrices.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'✅ Confusion matrices saved to: {cm_path}')

# ══════════════════════════════════════════════════════════════════
#  Plot 2: ROC Curves
# ══════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

for sp in ax.spines.values():
    sp.set_color(GRID)
ax.tick_params(colors=STXT)
ax.grid(color=GRID, alpha=0.3)

for results, color in [(eval_results, COLORS['eval'])]:
    fpr, tpr, _ = roc_curve(results['labels'], results['scores'])
    auc_val = results['auc']
    ax.plot(
        fpr, tpr, color=color, lw=2.5,
        label=f'{results["dataset"]} (AUC={auc_val:.2f}%)'
    )

# Add dev results if available
if dev_results is not None:
    fpr, tpr, _ = roc_curve(dev_results['labels'], dev_results['scores'])
    auc_val = dev_results['auc']
    ax.plot(
        fpr, tpr, color=COLORS['dev'], lw=2.5,
        label=f'{dev_results["dataset"]} (AUC={auc_val:.2f}%)'
    )

ax.plot([0, 1], [0, 1], '--', color=GRID, lw=1.5, label='Random')
ax.set_xlabel('False Positive Rate', color=STXT, fontsize=12)
ax.set_ylabel('True Positive Rate', color=STXT, fontsize=12)
ax.set_title('ROC Curve', color=TXT, fontsize=14, fontweight='bold')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID, fontsize=11)

plt.tight_layout()
roc_path = os.path.join(OUTPUT_DIR, 'roc_curve.png')
plt.savefig(roc_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'✅ ROC curve saved to: {roc_path}')

# ══════════════════════════════════════════════════════════════════
#  Plot 3: DET Curve (Detection Error Tradeoff)
# ══════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

for sp in ax.spines.values():
    sp.set_color(GRID)
ax.tick_params(colors=STXT)
ax.grid(color=GRID, alpha=0.3)

for results, color in [(eval_results, COLORS['eval'])]:
    fpr, tpr, _ = roc_curve(results['labels'], results['scores'])
    fnr = 1 - tpr
    ax.plot(
        fpr * 100, fnr * 100, color=color, lw=2.5,
        label=f'{results["dataset"]} (EER={results["eer"]:.2f}%)'
    )

# Add dev results if available
if dev_results is not None:
    fpr, tpr, _ = roc_curve(dev_results['labels'], dev_results['scores'])
    fnr = 1 - tpr
    ax.plot(
        fpr * 100, fnr * 100, color=COLORS['dev'], lw=2.5,
        label=f'{dev_results["dataset"]} (EER={dev_results["eer"]:.2f}%)'
    )

ax.plot([0, 100], [0, 100], '--', color=GRID, lw=1.5, label='EER line')
ax.set_xlabel('False Positive Rate (%)', color=STXT, fontsize=12)
ax.set_ylabel('False Negative Rate (%)', color=STXT, fontsize=12)
ax.set_title('DET Curve', color=TXT, fontsize=14, fontweight='bold')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID, fontsize=11)

plt.tight_layout()
det_path = os.path.join(OUTPUT_DIR, 'det_curve.png')
plt.savefig(det_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'✅ DET curve saved to: {det_path}')

# ══════════════════════════════════════════════════════════════════
#  Plot 4: Score Distributions
# ══════════════════════════════════════════════════════════════════

# Determine number of subplots based on available data
n_plots = 1 if dev_results is None else 2
fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 6))
fig.patch.set_facecolor(BG)

# Handle single subplot case
if n_plots == 1:
    axes = [axes]

# Plot results
results_list = [eval_results]
if dev_results is not None:
    results_list.append(dev_results)

for ax, results in zip(axes, results_list):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=STXT)
    ax.grid(color=GRID, alpha=0.3)
    
    labels = results['labels']
    scores = results['scores']
    
    # Real samples
    ax.hist(
        scores[labels == 0], bins=50, alpha=0.6,
        color='#10B981', label='Real', density=True,
        histtype='stepfilled', edgecolor='white', linewidth=0.5
    )
    
    # Fake samples
    ax.hist(
        scores[labels == 1], bins=50, alpha=0.6,
        color='#EF4444', label='Fake', density=True,
        histtype='stepfilled', edgecolor='white', linewidth=0.5
    )
    
    # EER threshold line
    ax.axvline(
        results['eer_threshold'], color='#FCD34D',
        linestyle='--', linewidth=2, label=f'EER Threshold={results["eer_threshold"]:.3f}'
    )
    
    ax.set_xlabel('P(fake)', color=STXT, fontsize=12)
    ax.set_ylabel('Density', color=STXT, fontsize=12)
    ax.set_title(
        f'{results["dataset"]} Score Distribution',
        color=TXT, fontsize=13, fontweight='bold'
    )
    ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID, fontsize=10)

plt.suptitle(
    'Score Distributions',
    color='#F8FAFC', fontsize=15, fontweight='bold'
)
plt.tight_layout()
dist_path = os.path.join(OUTPUT_DIR, 'score_distributions.png')
plt.savefig(dist_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'✅ Score distributions saved to: {dist_path}')

# ══════════════════════════════════════════════════════════════════
#  Plot 5: Metrics Summary
# ══════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)
ax.axis('off')

dev_summary = ""
if dev_results is not None:
    dev_summary = f"""
─────────────────────────────────────────────────────────────────────

DEV SET RESULTS:
  • Accuracy       : {dev_results['accuracy']:.2f}%
  • EER            : {dev_results['eer']:.2f}%
  • EER Threshold  : {dev_results['eer_threshold']:.4f}
  • AUC-ROC        : {dev_results['auc']:.2f}%
  • t-DCF          : {dev_results['tdcf']:.4f}
  
  Confusion Matrix:
    True Real  → Pred Real: {dev_results['confusion_matrix'][0][0]:>5}
    True Real  → Pred Fake: {dev_results['confusion_matrix'][0][1]:>5}
    True Fake  → Pred Real: {dev_results['confusion_matrix'][1][0]:>5}
    True Fake  → Pred Fake: {dev_results['confusion_matrix'][1][1]:>5}"""

summary_text = f"""
╔══════════════════════════════════════════════════════════════════╗
║           EVALUATION SUMMARY — CNN-BiLSTM-Attention             ║
╚══════════════════════════════════════════════════════════════════╝

Model Architecture : CNN-BiLSTM-Attention
Features           : Mel+Δ+ΔΔ, LFCC+Δ+ΔΔ (6 channels)
Sample Rate        : {CONFIG['sample_rate']} Hz
Checkpoint Epoch   : {checkpoint['epoch']}
Evaluation Time    : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

─────────────────────────────────────────────────────────────────────

EVAL SET RESULTS:
  • Accuracy       : {eval_results['accuracy']:.2f}%
  • EER            : {eval_results['eer']:.2f}%
  • EER Threshold  : {eval_results['eer_threshold']:.4f}
  • AUC-ROC        : {eval_results['auc']:.2f}%
  • t-DCF          : {eval_results['tdcf']:.4f}
  
  Confusion Matrix:
    True Real  → Pred Real: {eval_results['confusion_matrix'][0][0]:>5}
    True Real  → Pred Fake: {eval_results['confusion_matrix'][0][1]:>5}
    True Fake  → Pred Real: {eval_results['confusion_matrix'][1][0]:>5}
    True Fake  → Pred Fake: {eval_results['confusion_matrix'][1][1]:>5}{dev_summary}

─────────────────────────────────────────────────────────────────────

Output Directory   : {OUTPUT_DIR}
"""

ax.text(
    0.05, 0.95, summary_text,
    transform=ax.transAxes,
    color=TXT, fontsize=10, va='top',
    fontfamily='monospace',
    bbox=dict(boxstyle='round', facecolor=CARD, edgecolor=GRID, linewidth=2)
)

plt.tight_layout()
summary_path = os.path.join(OUTPUT_DIR, 'evaluation_summary.png')
plt.savefig(summary_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'✅ Summary visualization saved to: {summary_path}')

# ══════════════════════════════════════════════════════════════════
#  Save Text Reports
# ══════════════════════════════════════════════════════════════════

# Always save EVAL report
results_to_save = [eval_results]
if dev_results is not None:
    results_to_save.append(dev_results)

for results in results_to_save:
    report_path = os.path.join(OUTPUT_DIR, f'{results["dataset"].lower()}_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:  # Added UTF-8 encoding
        f.write('=' * 70 + '\n')
        f.write(f'  {results["dataset"]} SET EVALUATION REPORT\n')
        f.write('=' * 70 + '\n\n')
        f.write(f'Model: CNN-BiLSTM-Attention\n')
        f.write(f'Features: Mel+Delta+DeltaDelta, LFCC+Delta+DeltaDelta (6 channels)\n')  # Changed to ASCII
        f.write(f'Sample Rate: {CONFIG["sample_rate"]} Hz\n')
        f.write(f'Checkpoint: {CHECKPOINT_PATH}\n')
        f.write(f'Checkpoint Epoch: {checkpoint["epoch"]}\n')
        f.write(f'Evaluation Time: {datetime.datetime.now().isoformat()}\n\n')
        f.write('-' * 70 + '\n')
        f.write('METRICS\n')
        f.write('-' * 70 + '\n')
        f.write(f'Accuracy      : {results["accuracy"]:.2f}%\n')
        f.write(f'EER           : {results["eer"]:.2f}%\n')
        f.write(f'EER Threshold : {results["eer_threshold"]:.4f}\n')
        f.write(f'AUC-ROC       : {results["auc"]:.2f}%\n')
        f.write(f't-DCF         : {results["tdcf"]:.4f}\n\n')
        f.write('-' * 70 + '\n')
        f.write('CLASSIFICATION REPORT\n')
        f.write('-' * 70 + '\n')
        f.write(results["report"])
        f.write('\n')
    print(f'✅ Report saved to: {report_path}')

# ══════════════════════════════════════════════════════════════════
#  Final Summary
# ══════════════════════════════════════════════════════════════════

print('\n' + '=' * 70)
print('  EVALUATION COMPLETE')
print('=' * 70)
print(f'\n  All results saved to: {OUTPUT_DIR}')
print(f'\n  Generated files:')
print(f'    • evaluation_results.json')
print(f'    • confusion_matrices.png')
print(f'    • roc_curve.png')
print(f'    • det_curve.png')
print(f'    • score_distributions.png')
print(f'    • evaluation_summary.png')
print(f'    • eval_report.txt')
print(f'    • dev_report.txt')
print('\n' + '=' * 70)
