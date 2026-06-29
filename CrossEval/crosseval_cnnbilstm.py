#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
THRESHOLD OPTIMIZATION: CNN-BiLSTM-Attention Model
Find optimal threshold to maximize accuracy and minimize EER on Hindi dataset
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import warnings
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
from scipy.fftpack import dct
from tqdm import tqdm

warnings.filterwarnings('ignore')

try:
    from sklearn.metrics import (
        confusion_matrix, classification_report,
        roc_curve, roc_auc_score, accuracy_score,
        precision_score, recall_score, f1_score,
        matthews_corrcoef
    )
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError as e:
    print(f"Missing dependency: {e}")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

CHECKPOINT_PATH = r"E:\Tushar\models\cnnbilstem\outputs\checkpoints\ckpt_best.pth"
HINDI_EVAL_DIR = r"E:\Tushar\CrossEval\hindi_eval"
OUTPUT_DIR = r"E:\Tushar\CrossEval\Hindi_proposed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}

print("=" * 80)
print("THRESHOLD OPTIMIZATION: CNN-BiLSTM-Attention")
print("=" * 80)
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Hindi Eval: {HINDI_EVAL_DIR}")
print(f"Output: {OUTPUT_DIR}")
print(f"Device: {device}")
print("=" * 80)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE (Same as before)
# ═══════════════════════════════════════════════════════════════════════════════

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

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION (Same as before)
# ═══════════════════════════════════════════════════════════════════════════════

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
    return np.stack(channels, axis=0)

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class AudioDeepfakeDataset(Dataset):
    def __init__(self, root: str, cfg: dict, linear_fb: np.ndarray):
        self.cfg = cfg
        self.linear_fb = linear_fb
        self.sr = cfg['sample_rate']
        self.max_len = int(cfg['max_duration'] * cfg['sample_rate'])
        self.target_T = self.max_len // cfg['hop_length']
        
        self.samples = []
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
        print(f'  Loaded {len(self.samples)} files ({nr} real / {nf} fake)')
    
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

# ═══════════════════════════════════════════════════════════════════════════════
# THRESHOLD OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_eer_with_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple:
    """Compute EER and optimal threshold"""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2 * 100)
    eer_threshold = float(thresholds[idx])
    return eer, eer_threshold, fpr, tpr, fnr

def find_optimal_threshold(labels, scores, metric='accuracy'):
    """Find threshold that maximizes given metric"""
    thresholds = np.linspace(0, 1, 1000)
    best_score = -1
    best_threshold = 0.5
    best_metrics = None
    
    for threshold in thresholds:
        preds = (scores >= threshold).astype(int)
        
        if metric == 'accuracy':
            score = accuracy_score(labels, preds)
        elif metric == 'f1':
            score = f1_score(labels, preds, average='macro', zero_division=0)
        elif metric == 'balanced':
            # Balance between accuracy and EER
            acc = accuracy_score(labels, preds)
            cm = confusion_matrix(labels, preds)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
                score = (acc + tpr + tnr) / 3  # Balanced score
            else:
                score = acc
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
            preds = (scores >= threshold).astype(int)
            cm = confusion_matrix(labels, preds)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                tn = fp = fn = tp = 0
            
            best_metrics = {
                'threshold': float(threshold),
                'accuracy': float(accuracy_score(labels, preds)),
                'precision': float(precision_score(labels, preds, pos_label=1, zero_division=0)),
                'recall': float(recall_score(labels, preds, pos_label=1, zero_division=0)),
                'f1_score': float(f1_score(labels, preds, pos_label=1, zero_division=0)),
                'f1_macro': float(f1_score(labels, preds, average='macro', zero_division=0)),
                'mcc': float(matthews_corrcoef(labels, preds)),
                'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
                'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
                'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
            }
    
    return best_threshold, best_metrics

@torch.no_grad()
def evaluate_model(model, loader):
    """Get predictions and scores"""
    model.eval()
    all_labels, all_scores = [], []
    
    for feats, labels in tqdm(loader, desc='  Evaluating'):
        feats = feats.to(device)
        out = model(feats)
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_scores)

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_threshold_analysis(labels, scores, optimal_thresholds, filename):
    """Plot threshold vs metrics"""
    thresholds = np.linspace(0, 1, 200)
    accuracies = []
    f1_scores = []
    eers = []
    
    for threshold in thresholds:
        preds = (scores >= threshold).astype(int)
        accuracies.append(accuracy_score(labels, preds))
        f1_scores.append(f1_score(labels, preds, average='macro', zero_division=0))
        
        # Compute EER at this threshold
        fpr = np.sum((preds == 1) & (labels == 0)) / np.sum(labels == 0)
        fnr = np.sum((preds == 0) & (labels == 1)) / np.sum(labels == 1)
        eers.append((fpr + fnr) / 2 * 100)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Accuracy and F1 vs Threshold
    ax1.plot(thresholds, accuracies, 'b-', lw=2, label='Accuracy')
    ax1.plot(thresholds, f1_scores, 'g-', lw=2, label='F1-Score')
    ax1.axvline(optimal_thresholds['accuracy']['threshold'], color='b', ls='--', alpha=0.5,
                label=f"Optimal Acc Threshold={optimal_thresholds['accuracy']['threshold']:.3f}")
    ax1.axvline(optimal_thresholds['balanced']['threshold'], color='r', ls='--', alpha=0.5,
                label=f"Optimal Balanced Threshold={optimal_thresholds['balanced']['threshold']:.3f}")
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score')
    ax1.set_title('Accuracy & F1-Score vs Threshold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Plot 2: EER vs Threshold
    ax2.plot(thresholds, eers, 'r-', lw=2, label='EER')
    ax2.axvline(optimal_thresholds['balanced']['threshold'], color='r', ls='--', alpha=0.5,
                label=f"Optimal Threshold={optimal_thresholds['balanced']['threshold']:.3f}")
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('EER (%)')
    ax2.set_title('Equal Error Rate vs Threshold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix(cm, metrics, filename, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    ax.set_title(f"{title}\nAcc={metrics['accuracy']*100:.2f}% | "
                 f"F1={metrics['f1_macro']:.4f} | Threshold={metrics['threshold']:.3f}")
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # Load checkpoint
    print("\nLoading checkpoint...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    CONFIG = checkpoint['config']
    print(f"  Epoch: {checkpoint['epoch']}")
    
    # Build model
    print("\nBuilding model...")
    LINEAR_FB = build_linear_filterbank(CONFIG['sample_rate'], CONFIG['n_fft'], 
                                         CONFIG['n_linear_filters'])
    model = CNNBiLSTMAttention(CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print("  Model loaded ✓")
    
    # Load dataset
    print("\nLoading Hindi eval dataset...")
    eval_ds = AudioDeepfakeDataset(HINDI_EVAL_DIR, CONFIG, LINEAR_FB)
    eval_loader = DataLoader(eval_ds, batch_size=CONFIG['batch_size'], 
                             shuffle=False, num_workers=0)
    
    # Get predictions
    print("\nGetting predictions...")
    labels, scores = evaluate_model(model, eval_loader)
    
    # Compute EER with optimal threshold
    print("\nComputing EER...")
    eer, eer_threshold, fpr, tpr, fnr = compute_eer_with_threshold(labels, scores)
    auc = roc_auc_score(labels, scores)
    
    # Find optimal thresholds for different metrics
    print("\nOptimizing thresholds...")
    optimal_thresholds = {}
    
    for metric_name in ['accuracy', 'f1', 'balanced']:
        print(f"  Optimizing for {metric_name}...")
        threshold, metrics = find_optimal_threshold(labels, scores, metric=metric_name)
        optimal_thresholds[metric_name] = metrics
        metrics['eer'] = eer
        metrics['auc'] = auc
    
    # Print results
    print("\n" + "=" * 80)
    print("OPTIMIZATION RESULTS")
    print("=" * 80)
    
    print("\n1. DEFAULT THRESHOLD (0.5):")
    preds_default = (scores >= 0.5).astype(int)
    acc_default = accuracy_score(labels, preds_default)
    f1_default = f1_score(labels, preds_default, average='macro', zero_division=0)
    print(f"   Accuracy: {acc_default*100:.2f}%")
    print(f"   F1-Score: {f1_default:.4f}")
    
    print("\n2. OPTIMIZED FOR ACCURACY:")
    m = optimal_thresholds['accuracy']
    print(f"   Threshold: {m['threshold']:.3f}")
    print(f"   Accuracy:  {m['accuracy']*100:.2f}%")
    print(f"   F1-Score:  {m['f1_macro']:.4f}")
    print(f"   AUC:       {m['auc']:.4f}")
    print(f"   EER:       {m['eer']:.2f}%")
    
    print("\n3. OPTIMIZED FOR BALANCED PERFORMANCE:")
    m = optimal_thresholds['balanced']
    print(f"   Threshold:   {m['threshold']:.3f}")
    print(f"   Accuracy:    {m['accuracy']*100:.2f}%")
    print(f"   F1-Score:    {m['f1_macro']:.4f}")
    print(f"   Sensitivity: {m['sensitivity']*100:.2f}%")
    print(f"   Specificity: {m['specificity']*100:.2f}%")
    print(f"   AUC:         {m['auc']:.4f}")
    print(f"   EER:         {m['eer']:.2f}%")
    
    print("\n4. EER-OPTIMAL THRESHOLD:")
    print(f"   Threshold: {eer_threshold:.3f}")
    print(f"   EER:       {eer:.2f}%")
    
    print("=" * 80)
    
    # Save results
    print("\nSaving results...")
    
    results = {
        'model': 'CNN-BiLSTM-Attention (Optimized)',
        'checkpoint': CHECKPOINT_PATH,
        'eval_dataset': HINDI_EVAL_DIR,
        'timestamp': datetime.datetime.now().isoformat(),
        'default_threshold': {
            'threshold': 0.5,
            'accuracy': float(acc_default),
            'f1_macro': float(f1_default)
        },
        'eer_optimal': {
            'threshold': eer_threshold,
            'eer': eer,
            'auc': auc
        },
        'optimized_thresholds': optimal_thresholds,
        'recommendation': 'balanced'  # Best overall performance
    }
    
    with open(os.path.join(OUTPUT_DIR, 'optimization_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Threshold analysis plot
    plot_threshold_analysis(labels, scores, optimal_thresholds,
                           os.path.join(OUTPUT_DIR, 'threshold_analysis.png'))
    
    # Confusion matrices for different thresholds
    for name, metrics in optimal_thresholds.items():
        preds = (scores >= metrics['threshold']).astype(int)
        cm = confusion_matrix(labels, preds)
        plot_confusion_matrix(cm, metrics,
                            os.path.join(OUTPUT_DIR, f'confusion_matrix_{name}.png'),
                            f'Optimized for {name.capitalize()}')
    
    # Classification reports
    for name, metrics in optimal_thresholds.items():
        preds = (scores >= metrics['threshold']).astype(int)
        report = classification_report(labels, preds, target_names=['Real', 'Fake'], digits=4)
        with open(os.path.join(OUTPUT_DIR, f'classification_report_{name}.txt'), 'w') as f:
            f.write(f"CNN-BiLSTM-Attention - Optimized for {name.capitalize()}\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Optimal Threshold: {metrics['threshold']:.3f}\n\n")
            f.write(report)
            f.write("\n\nDetailed Metrics:\n")
            f.write("-" * 80 + "\n")
            for k, v in metrics.items():
                if isinstance(v, float):
                    f.write(f"{k:20s}: {v:.4f}\n")
                else:
                    f.write(f"{k:20s}: {v}\n")
    
    print(f"\n✅ Results saved to: {OUTPUT_DIR}")
    print("  - optimization_results.json")
    print("  - threshold_analysis.png")
    print("  - confusion_matrix_*.png (3 files)")
    print("  - classification_report_*.txt (3 files)")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATION: Use 'balanced' threshold for best overall performance")
    print(f"Threshold: {optimal_thresholds['balanced']['threshold']:.3f}")
    print(f"Accuracy:  {optimal_thresholds['balanced']['accuracy']*100:.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()
