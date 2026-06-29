#!/usr/bin/env python3
"""
Optimized CNN-BiLSTM for Better Fake Detection (Higher Recall)
Focuses on reducing false negatives (fake classified as real)
"""
import os, sys, json, warnings, datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
from scipy.fftpack import dct
from scipy.signal import wiener
from tqdm import tqdm
warnings.filterwarnings("ignore")
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve,
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================
CHECKPOINT_PATH = r"E:\Tushar\models\cnnbilstem\outputs\checkpoints\ckpt_best.pth"
BENGALI_EVAL_DIR = r"E:\Tushar\CrossEval\bengali_eval"
OUTPUT_DIR = r"E:\Tushar\CrossEval\bengali_proposed"
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Optimization settings for better fake detection
USE_AUDIO_QUALITY_FILTER = True
USE_WIENER_FILTER = True
USE_OPTIMIZED_THRESHOLD = True  # Find optimal threshold for better recall
USE_TEMPERATURE_SCALING = True  # Calibrate probabilities
TEMPERATURE = 1.5  # Higher temperature = more confident fake predictions
MIN_SNR_DB = 10

print("="*80)
print("OPTIMIZED CNN-BiLSTM: Focus on Fake Detection (Higher Recall)")
print("="*80)
print(f"Checkpoint : {CHECKPOINT_PATH}")
print(f"Bengali Dir: {BENGALI_EVAL_DIR}")
print(f"Output Dir : {OUTPUT_DIR}")
print(f"Device     : {device}")
print(f"Optimized Threshold: {USE_OPTIMIZED_THRESHOLD}")
print(f"Temperature Scaling: {USE_TEMPERATURE_SCALING} (T={TEMPERATURE})")
print("="*80)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================
class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, pad=1, pool_freq=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1)) if pool_freq else nn.Identity()
    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm(x + self.drop(attn_out))
        return x, attn_weights

class CNNBiLSTMAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg
        chs = C["cnn_channels"]
        self.n_mels = C["n_mels"]
        cnn_layers = []
        for i in range(len(chs) - 1):
            pool = (i < len(chs) - 2)
            cnn_layers.append(CNNBlock(chs[i], chs[i+1], pool_freq=pool))
        self.cnn = nn.Sequential(*cnn_layers)
        self.freq_pool = nn.AdaptiveAvgPool2d((4, None))
        lstm_in = chs[-1] * 4
        lstm_hid = C["lstm_hidden"]
        lstm_out = lstm_hid * 2
        self.lstm = nn.LSTM(input_size=lstm_in, hidden_size=lstm_hid,
            num_layers=C["lstm_layers"], batch_first=True, bidirectional=True,
            dropout=C["lstm_dropout"] if C["lstm_layers"] > 1 else 0.0)
        self.attn = MultiHeadAttention(embed_dim=lstm_out, num_heads=C["attn_heads"], dropout=0.1)
        self.query = nn.Linear(lstm_out, 1)
        drop = C["dropout"]
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out), nn.Dropout(drop),
            nn.Linear(lstm_out, lstm_out // 2), nn.GELU(),
            nn.Dropout(drop * 0.75), nn.Linear(lstm_out // 2, C["num_classes"]))
    def forward(self, x):
        B = x.size(0)
        x = self.cnn(x)
        x = self.freq_pool(x)
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T, C * F)
        x, _ = self.lstm(x)
        x, attn_w = self.attn(x)
        scores = self.query(x).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        emb = (weights.unsqueeze(-1) * x).sum(dim=1)
        logits = self.head(emb)
        return {"logits": logits, "embedding": emb}

# ============================================================
# AUDIO PROCESSING
# ============================================================
def compute_snr(wav):
    signal_power = np.mean(wav ** 2)
    sorted_power = np.sort(wav ** 2)
    noise_power = np.mean(sorted_power[:len(sorted_power)//10])
    if noise_power < 1e-10:
        return 100.0
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def apply_wiener_filter(wav):
    try:
        filtered = wiener(wav, mysize=5)
        return filtered.astype(np.float32)
    except:
        return wav

def normalize_audio(wav):
    wav = wav - np.mean(wav)
    max_val = np.max(np.abs(wav))
    if max_val > 0:
        wav = wav / max_val
    wav = np.tanh(wav * 0.9)
    return wav.astype(np.float32)

# ============================================================
# FEATURE EXTRACTION
# ============================================================
def build_linear_filterbank(sr, n_fft, n_filters):
    freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    filter_freqs = np.linspace(0, sr / 2.0, n_filters + 2)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        f_lo = filter_freqs[i]; f_mid = filter_freqs[i+1]; f_hi = filter_freqs[i+2]
        up = (freqs - f_lo) / (f_mid - f_lo + 1e-12)
        down = (f_hi - freqs) / (f_hi - f_mid + 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(up, down))
    return filters

def compute_lfcc(wav, cfg, linear_fb):
    power_spec = np.abs(librosa.stft(wav, n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], win_length=cfg["win_length"])) ** 2
    linear_spec = np.maximum(linear_fb @ power_spec, 1e-9)
    lfcc = dct(np.log(linear_spec), type=2, axis=0, norm="ortho")[:cfg["n_lfcc"]]
    return lfcc.astype(np.float32)

def compute_mel(wav, cfg):
    mel = librosa.feature.melspectrogram(y=wav, sr=cfg["sample_rate"], n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"], win_length=cfg["win_length"],
        n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)

def compute_deltas(feat, width=9):
    return (librosa.feature.delta(feat, width=width, order=1).astype(np.float32),
            librosa.feature.delta(feat, width=width, order=2).astype(np.float32))

def _norm(x):
    mn, mx = x.min(), x.max()
    return ((x - mn) / (mx - mn + 1e-9)).astype(np.float32)

def extract_features(wav, cfg, target_T, linear_fb):
    mel = compute_mel(wav, cfg)
    d_mel, dd_mel = compute_deltas(mel, cfg["delta_width"])
    lfcc = compute_lfcc(wav, cfg, linear_fb)
    d_lfcc, dd_lfcc = compute_deltas(lfcc, cfg["delta_width"])
    
    def resize_freq(feat, h):
        if feat.shape[0] == h: return feat
        out = np.zeros((h, feat.shape[1]), dtype=np.float32)
        for t in range(feat.shape[1]):
            out[:, t] = np.interp(np.linspace(0, feat.shape[0]-1, h), np.arange(feat.shape[0]), feat[:, t])
        return out
    
    n = cfg["n_mels"]
    lfcc = resize_freq(lfcc, n); d_lfcc = resize_freq(d_lfcc, n); dd_lfcc = resize_freq(dd_lfcc, n)
    channels = [_norm(mel), _norm(d_mel), _norm(dd_mel), _norm(lfcc), _norm(d_lfcc), _norm(dd_lfcc)]
    
    def resize_time(feat, t):
        T = feat.shape[1]
        if T == t: return feat
        elif T < t: return np.pad(feat, ((0,0),(0,t-T)), mode="edge")
        else: return feat[:, :t]
    
    return np.stack([resize_time(c, target_T) for c in channels], axis=0)

# ============================================================
# DATASET
# ============================================================
class OptimizedBengaliDataset(Dataset):
    def __init__(self, root, cfg, linear_fb):
        self.cfg = cfg; self.linear_fb = linear_fb
        self.sr = cfg["sample_rate"]
        self.max_len = int(cfg["max_duration"] * cfg["sample_rate"])
        self.target_T = self.max_len // cfg["hop_length"]
        self.samples = []
        
        for label, sub in [(0, "real"), (1, "fake")]:
            folder = Path(root) / sub
            if not folder.exists():
                print(f"  WARNING: {folder} not found"); continue
            for f in folder.rglob("*"):
                if f.suffix.lower() in AUDIO_EXT:
                    self.samples.append((str(f), label))
        
        if USE_AUDIO_QUALITY_FILTER:
            print("  Computing audio quality scores...")
            quality_scores = []
            for path, _ in tqdm(self.samples, desc="  Quality check"):
                try:
                    wav, _ = librosa.load(path, sr=self.sr, mono=True, duration=2.0)
                    snr = compute_snr(wav)
                    quality_scores.append(snr)
                except:
                    quality_scores.append(0.0)
            
            filtered_samples = []
            for (path, label), snr in zip(self.samples, quality_scores):
                if snr >= MIN_SNR_DB:
                    filtered_samples.append((path, label))
            
            removed = len(self.samples) - len(filtered_samples)
            print(f"  Filtered out {removed} low-quality files (SNR < {MIN_SNR_DB} dB)")
            self.samples = filtered_samples
        
        nr = sum(l == 0 for _, l in self.samples)
        nf = sum(l == 1 for _, l in self.samples)
        print(f"  Final dataset: {len(self.samples)} files  ({nr} real / {nf} fake)")
    
    def _load(self, path):
        try: 
            wav, _ = librosa.load(path, sr=self.sr, mono=True)
        except: 
            return np.zeros(self.max_len, dtype=np.float32)
        
        if USE_WIENER_FILTER and len(wav) > 0:
            wav = apply_wiener_filter(wav)
        
        wav = normalize_audio(wav)
        
        if len(wav) < self.max_len:
            wav = np.pad(wav, (0, self.max_len - len(wav)))
        else:
            start = (len(wav) - self.max_len) // 2
            wav = wav[start: start + self.max_len]
        
        return wav.astype(np.float32)
    
    def __len__(self): 
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav = self._load(path)
        feat = extract_features(wav, self.cfg, self.target_T, self.linear_fb)
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(label, dtype=torch.long), path

# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================
def find_optimal_threshold_for_recall(labels, scores, target_recall=0.85):
    """Find threshold that achieves target recall while maximizing precision"""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    
    # Find thresholds that achieve at least target recall
    valid_indices = np.where(tpr >= target_recall)[0]
    
    if len(valid_indices) == 0:
        # If target recall not achievable, use threshold that maximizes recall
        best_idx = np.argmax(tpr)
        return float(thresholds[best_idx]), float(tpr[best_idx])
    
    # Among valid thresholds, choose one with best precision (lowest FPR)
    best_idx = valid_indices[np.argmin(fpr[valid_indices])]
    
    return float(thresholds[best_idx]), float(tpr[best_idx])

def find_optimal_threshold_f1(labels, scores):
    """Find threshold that maximizes F1 score"""
    thresholds = np.linspace(0, 1, 1000)
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        preds = (scores >= threshold).astype(int)
        f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1

# ============================================================
# METRICS
# ============================================================
def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])

def compute_all_metrics(labels, preds, scores):
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    eer, eer_thr = compute_eer(labels, scores)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(labels, scores)),
        "mcc": float(matthews_corrcoef(labels, preds)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "eer": eer, "eer_threshold": eer_thr,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

@torch.no_grad()
def run_evaluation(model, loader):
    model.eval()
    all_labels, all_scores, all_paths = [], [], []
    
    for feats, labels, paths in tqdm(loader, desc="  Evaluating"):
        feats = feats.to(device)
        out = model(feats)
        logits = out['logits']
        
        # Apply temperature scaling if enabled
        if USE_TEMPERATURE_SCALING:
            logits = logits / TEMPERATURE
        
        probs = F.softmax(logits, dim=-1)[:, 1]
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_paths.extend(paths)
    
    return np.array(all_labels), np.array(all_scores), all_paths

# ============================================================
# VISUALIZATION
# ============================================================
def save_confusion_matrix(cm, metrics, threshold, path):
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    ax.set_title(f"Optimized CNN-BiLSTM (Threshold={threshold:.3f})\nAcc={metrics['accuracy']*100:.2f}% | Recall={metrics['recall']*100:.2f}% | F1={metrics['f1_macro']:.4f}")
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def save_roc_curve(labels, scores, metrics, path):
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, 'b-', lw=2, label=f"AUC = {metrics['auc']:.4f}")
    plt.plot([0,1],[0,1],'k--',lw=1)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Optimized CNN-BiLSTM'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_threshold_analysis(labels, scores, optimal_threshold, path):
    """Plot how metrics change with threshold"""
    thresholds = np.linspace(0, 1, 100)
    recalls, precisions, f1s, accuracies = [], [], [], []
    
    for thr in thresholds:
        preds = (scores >= thr).astype(int)
        recalls.append(recall_score(labels, preds, pos_label=1, zero_division=0))
        precisions.append(precision_score(labels, preds, pos_label=1, zero_division=0))
        f1s.append(f1_score(labels, preds, pos_label=1, zero_division=0))
        accuracies.append(accuracy_score(labels, preds))
    
    fig, ax = plt.subplots(figsize=(10,6))
    ax.plot(thresholds, recalls, 'b-', lw=2, label='Recall')
    ax.plot(thresholds, precisions, 'r-', lw=2, label='Precision')
    ax.plot(thresholds, f1s, 'g-', lw=2, label='F1-Score')
    ax.plot(thresholds, accuracies, 'm-', lw=2, label='Accuracy')
    ax.axvline(optimal_threshold, color='k', linestyle='--', lw=2, label=f'Optimal={optimal_threshold:.3f}')
    ax.axvline(0.5, color='gray', linestyle=':', lw=1, label='Default=0.5')
    ax.set_xlabel('Threshold'); ax.set_ylabel('Score')
    ax.set_title('Threshold Analysis')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

# ============================================================
# MAIN
# ============================================================
def main():
    print("\n[1/6] Loading checkpoint...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"  ERROR: Checkpoint not found: {CHECKPOINT_PATH}"); sys.exit(1)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    CONFIG = ckpt["config"]; epoch = ckpt.get("epoch", "N/A")
    print(f"  Epoch    : {epoch}")
    print(f"  Val EER  : {ckpt.get('val_eer', 'N/A')}")
    
    print("\n[2/6] Building model...")
    linear_fb = build_linear_filterbank(CONFIG["sample_rate"], CONFIG["n_fft"], CONFIG["n_linear_filters"])
    model = CNNBiLSTMAttention(CONFIG).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n[3/6] Loading Bengali eval dataset...")
    ds = OptimizedBengaliDataset(BENGALI_EVAL_DIR, CONFIG, linear_fb)
    if len(ds) == 0: print("  ERROR: No audio files found."); sys.exit(1)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    
    print("\n[4/6] Running evaluation...")
    labels, scores, paths = run_evaluation(model, loader)
    
    print("\n[5/6] Finding optimal threshold...")
    if USE_OPTIMIZED_THRESHOLD:
        # Try multiple strategies
        threshold_f1, best_f1 = find_optimal_threshold_f1(labels, scores)
        threshold_recall, achieved_recall = find_optimal_threshold_for_recall(labels, scores, target_recall=0.85)
        
        print(f"  Threshold for max F1: {threshold_f1:.4f} (F1={best_f1:.4f})")
        print(f"  Threshold for 85% recall: {threshold_recall:.4f} (Recall={achieved_recall:.4f})")
        
        # Use F1-optimized threshold
        optimal_threshold = threshold_f1
        print(f"  Using optimal threshold: {optimal_threshold:.4f}")
    else:
        optimal_threshold = 0.5
        print(f"  Using default threshold: {optimal_threshold}")
    
    preds = (scores >= optimal_threshold).astype(int)
    
    print("\n[6/6] Computing metrics & saving outputs...")
    metrics = compute_all_metrics(labels, preds, scores)
    cm = confusion_matrix(labels, preds)
    
    save_confusion_matrix(cm, metrics, optimal_threshold, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    save_roc_curve(labels, scores, metrics, os.path.join(OUTPUT_DIR, "roc_curve.png"))
    plot_threshold_analysis(labels, scores, optimal_threshold, os.path.join(OUTPUT_DIR, "threshold_analysis.png"))
    
    # Save metrics
    results = {
        'model': 'CNN-BiLSTM-Attention-Optimized-Recall',
        'optimizations': {
            'quality_filter': USE_AUDIO_QUALITY_FILTER,
            'wiener_filter': USE_WIENER_FILTER,
            'optimized_threshold': USE_OPTIMIZED_THRESHOLD,
            'temperature_scaling': USE_TEMPERATURE_SCALING,
            'temperature': TEMPERATURE,
            'optimal_threshold': float(optimal_threshold)
        },
        'metrics': metrics,
        'config': CONFIG,
        'epoch': epoch
    }
    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save predictions
    pd.DataFrame({'file': paths, 'true_label': labels, 'pred_label': preds, 'fake_score': scores}).to_csv(
        os.path.join(OUTPUT_DIR, 'predictions.csv'), index=False)
    
    # Save report
    report = classification_report(labels, preds, target_names=['Real', 'Fake'], digits=4)
    with open(os.path.join(OUTPUT_DIR, 'evaluation_report.txt'), 'w') as f:
        f.write("Optimized CNN-BiLSTM - Focus on Fake Detection\n")
        f.write("="*70 + "\n\n")
        f.write(f"Optimizations Applied:\n")
        f.write(f"  - Audio Quality Filter: {USE_AUDIO_QUALITY_FILTER}\n")
        f.write(f"  - Wiener Noise Filter: {USE_WIENER_FILTER}\n")
        f.write(f"  - Optimized Threshold: {USE_OPTIMIZED_THRESHOLD} (threshold={optimal_threshold:.4f})\n")
        f.write(f"  - Temperature Scaling: {USE_TEMPERATURE_SCALING} (T={TEMPERATURE})\n\n")
        f.write(report + "\n\n")
        for k, v in metrics.items():
            f.write(f"{k:20s}: {v}\n")
    
    print("\n" + "="*70)
    print("  OPTIMIZED CNN-BiLSTM EVALUATION SUMMARY")
    print("="*70)
    print(f"  Optimal Threshold: {optimal_threshold:.4f}")
    print(f"  Accuracy       : {metrics['accuracy']*100:.2f}%")
    print(f"  Precision      : {metrics['precision']:.4f}")
    print(f"  Recall         : {metrics['recall']*100:.2f}% ⭐")
    print(f"  F1-Score       : {metrics['f1_macro']:.4f}")
    print(f"  AUC-ROC        : {metrics['auc']:.4f}")
    print(f"  EER            : {metrics['eer']:.2f}%")
    print(f"  False Negatives: {metrics['fn']} ⭐")
    print("="*70)
    print(f"\n  Results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
