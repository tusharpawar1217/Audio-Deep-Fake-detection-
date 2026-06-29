"""
Deep BiLSTM Audio Deepfake Detection - Evaluation Script
Evaluates the model on EVAL and DEV datasets with comprehensive metrics
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')  # For non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import librosa
import soundfile as sf
from sklearn.metrics import (
    roc_curve, roc_auc_score, accuracy_score,
    confusion_matrix, classification_report,
    precision_recall_curve, f1_score,
    precision_score, recall_score
)

# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════

# Update these paths
MODEL_PATH = r"E:\Tushar\models\BiLSTM\checkpoints\bilstm_best.pth"
EVAL_DIR = r'E:\Tushar\SwarPariksha\eval'
DEV_DIR = r'E:\Tushar\SwarPariksha\dev'
OUTPUT_DIR = 'evaluation_results'

os.makedirs(OUTPUT_DIR, exist_ok=True)

AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f'Device: {device}')
if device.type == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')

# ═══════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════

def load_audio(path: str, sr: int, max_len: int, pre_emphasis: float) -> np.ndarray:
    try:
        wav, sample_rate = sf.read(path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if sample_rate != sr:
            wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=sr)
    except:
        try:
            wav, _ = librosa.load(path, sr=sr, mono=True)
        except:
            return np.zeros(max_len, dtype=np.float32)

    wav = np.asarray(wav, dtype=np.float32)

    if len(wav) > 1:
        wav = np.append(wav[0], wav[1:] - pre_emphasis * wav[:-1])

    if len(wav) < max_len:
        wav = np.pad(wav, (0, max_len - len(wav)))
    else:
        wav = wav[:max_len]

    if np.max(np.abs(wav)) > 0:
        wav = wav / (np.max(np.abs(wav)) + 1e-9)

    return wav.astype(np.float32)

def get_features(wav: np.ndarray, config: dict) -> np.ndarray:
    feat = librosa.feature.mfcc(
        y=wav,
        sr=config['sample_rate'],
        n_mfcc=config['n_mfcc'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        win_length=config['win_length']
    )

    if config['use_delta']:
        d1 = librosa.feature.delta(feat)
        d2 = librosa.feature.delta(feat, order=2)
        feat = np.vstack([feat, d1, d2])

    mean = feat.mean(axis=1, keepdims=True)
    std = feat.std(axis=1, keepdims=True) + 1e-9
    feat = (feat - mean) / std

    return feat.T.astype(np.float32)

# ═══════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════

class EvalDataset(Dataset):
    def __init__(self, root: str, config: dict, split_name: str):
        self.config = config
        self.samples = []
        
        for lbl, sub in [(0, 'real'), (1, 'fake')]:
            folder = Path(root) / sub
            if not folder.exists():
                continue
            for f in folder.rglob('*'):
                if f.suffix.lower() in AUDIO_EXT:
                    self.samples.append((str(f), lbl))
        
        print(f'[{split_name}] Loaded {len(self.samples)} files')
        real_count = sum(1 for _, l in self.samples if l == 0)
        fake_count = sum(1 for _, l in self.samples if l == 1)
        print(f'  Real: {real_count}, Fake: {fake_count}')
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        sr = self.config['sample_rate']
        max_len = int(self.config['max_duration'] * sr)
        wav = load_audio(path, sr, max_len, self.config['pre_emphasis'])
        feat = get_features(wav, self.config)
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def collate_pad(batch):
    feats, labels = zip(*batch)
    max_t = max(f.shape[0] for f in feats)
    d = feats[0].shape[1]
    
    padded = torch.zeros(len(feats), max_t, d, dtype=torch.float32)
    mask = torch.zeros(len(feats), max_t, dtype=torch.bool)
    
    for i, f in enumerate(feats):
        t = f.shape[0]
        padded[i, :t] = f
        mask[i, :t] = True
    
    return padded, torch.stack(labels), mask

# ═══════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════

class LockedDropout(nn.Module):
    def __init__(self, p: float = 0.3):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return x
        mask = x.new_ones(x.size(0), 1, x.size(2)).bernoulli_(1 - self.p) / (1 - self.p)
        return x * mask

class HighwayLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.H = nn.Linear(dim, dim)
        self.T = nn.Linear(dim, dim)
        nn.init.constant_(self.T.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = F.gelu(self.H(x))
        T = torch.sigmoid(self.T(x))
        return T * H + (1 - T) * x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])

class DeepBiLSTMBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = LockedDropout(dropout)
        self.out_dim = hidden_dim * 2
        self.residual = nn.Linear(input_dim, self.out_dim) if input_dim != self.out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, h: Optional[Tuple] = None) -> Tuple[torch.Tensor, Tuple]:
        x_norm = self.norm(x)
        out, h_new = self.lstm(x_norm, h)
        out = self.dropout(out)
        out = out + self.residual(x)
        return out, h_new

class MaskedPooling(nn.Module):
    def __init__(self, mode: str = 'mean_max'):
        super().__init__()
        assert mode in ['mean', 'mean_max']
        self.mode = mode

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            if self.mode == 'mean':
                return x.mean(dim=1)
            mean_pool = x.mean(dim=1)
            max_pool = x.max(dim=1).values
            return torch.cat([mean_pool, max_pool], dim=1)

        mask_f = mask.unsqueeze(-1).float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (x * mask_f).sum(dim=1) / lengths

        if self.mode == 'mean':
            return mean_pool

        x_masked = x.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        max_pool = x_masked.max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))

        return torch.cat([mean_pool, max_pool], dim=1)

class DeepBiLSTM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        input_dim = cfg['input_dim']
        hidden_dim = cfg['hidden_dim']
        num_layers = cfg['num_layers']
        dropout = cfg['dropout']
        highway_layers = cfg['highway_layers']
        pooling_mode = cfg.get('pooling', 'mean_max')
        num_classes = cfg['num_classes']

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = PositionalEncoding(hidden_dim, dropout=dropout / 2)

        self.lstm_layers = nn.ModuleList()
        in_d = hidden_dim
        for _ in range(num_layers):
            self.lstm_layers.append(DeepBiLSTMBlock(in_d, hidden_dim, dropout))
            in_d = hidden_dim * 2

        bilstm_out = hidden_dim * 2
        self.pooling = MaskedPooling(pooling_mode)
        pooled_dim = bilstm_out if pooling_mode == 'mean' else bilstm_out * 2

        self.highway = nn.Sequential(*[HighwayLayer(pooled_dim) for _ in range(highway_layers)])

        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, pooled_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim // 2, pooled_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim // 4, num_classes),
        )

        self.embed_dim = pooled_dim

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> dict:
        x = self.input_proj(x)
        x = self.pos_enc(x)

        for lstm_block in self.lstm_layers:
            x, _ = lstm_block(x)

        utterance = self.pooling(x, mask)
        utterance = self.highway(utterance)
        logits = self.classifier(utterance)

        return {
            'logits': logits,
            'probs': F.softmax(logits, dim=-1),
            'embedding': utterance
        }

# ═══════════════════════════════════════════════════════════
# EVALUATION FUNCTIONS
# ═══════════════════════════════════════════════════════════

def compute_eer(labels, scores):
    """Compute Equal Error Rate (EER)"""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0 * 100.0
    return float(eer), float(thresholds[idx])

@torch.no_grad()
def evaluate_model(model, loader, dataset_name):
    """Evaluate model on a dataset"""
    model.eval()
    
    all_labels = []
    all_scores = []
    all_preds = []
    
    print(f'\nEvaluating on {dataset_name}...')
    for feats, labels, mask in tqdm(loader, desc=f'{dataset_name} Evaluation'):
        feats = feats.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        
        outputs = model(feats, mask)
        
        scores = outputs['probs'][:, 1].cpu().numpy()
        preds = outputs['logits'].argmax(dim=1).cpu().numpy()
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(scores)
        all_preds.extend(preds)
    
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    all_preds = np.array(all_preds)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    eer, eer_threshold = compute_eer(all_labels, all_scores)
    auc = roc_auc_score(all_labels, all_scores) * 100
    precision = precision_score(all_labels, all_preds, average='binary') * 100
    recall = recall_score(all_labels, all_preds, average='binary') * 100
    f1 = f1_score(all_labels, all_preds, average='binary') * 100
    
    results = {
        'labels': all_labels,
        'scores': all_scores,
        'preds': all_preds,
        'accuracy': accuracy,
        'eer': eer,
        'eer_threshold': eer_threshold,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    return results

# ═══════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ═══════════════════════════════════════════════════════════

def plot_confusion_matrix(labels, preds, dataset_name, save_path):
    cm = confusion_matrix(labels, preds)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Count'})
    
    plt.title(f'Confusion Matrix - {dataset_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    tn, fp, fn, tp = cm.ravel()
    print(f'\n{dataset_name} Confusion Matrix:')
    print(f'  TN (Real as Real): {tn}, FP (Real as Fake): {fp}')
    print(f'  FN (Fake as Real): {fn}, TP (Fake as Fake): {tp}')

def plot_roc_curves(results_dict, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, (name, results) in enumerate(results_dict.items()):
        labels = results['labels']
        scores = results['scores']
        
        fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
        fnr = 1.0 - tpr
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        
        ax = axes[idx]
        ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={results["auc"]:.2f}%)')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax.plot(fpr[eer_idx], tpr[eer_idx], 'ro', markersize=10,
                label=f'EER={results["eer"]:.2f}%')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'ROC Curve - {name}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_score_distribution(results_dict, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for idx, (name, results) in enumerate(results_dict.items()):
        labels = results['labels']
        scores = results['scores']
        
        real_scores = scores[labels == 0]
        fake_scores = scores[labels == 1]
        
        # Histogram
        ax = axes[idx, 0]
        ax.hist(real_scores, bins=50, alpha=0.6, label='Real', color='green', density=True)
        ax.hist(fake_scores, bins=50, alpha=0.6, label='Fake', color='red', density=True)
        ax.axvline(results['eer_threshold'], color='black', linestyle='--',
                   linewidth=2, label=f'EER Threshold')
        ax.set_xlabel('Fake Probability Score')
        ax.set_ylabel('Density')
        ax.set_title(f'Score Distribution - {name}', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Box plot
        ax = axes[idx, 1]
        bp = ax.boxplot([real_scores, fake_scores],
                        labels=['Real', 'Fake'],
                        patch_artist=True,
                        showmeans=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        bp['boxes'][1].set_facecolor('lightcoral')
        ax.axhline(results['eer_threshold'], color='black', linestyle='--', linewidth=2)
        ax.set_ylabel('Fake Probability Score')
        ax.set_title(f'Score Box Plot - {name}', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_metrics_comparison(results_dict, save_path):
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    eval_values = [results_dict['EVAL'][m] for m in metrics]
    dev_values = [results_dict['DEV'][m] for m in metrics]
    
    bars1 = ax.bar(x - width/2, eval_values, width, label='EVAL', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, dev_values, width, label='DEV', color='coral', alpha=0.8)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# ═══════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════

def main():
    print('='*60)
    print('BiLSTM Audio Deepfake Detection - Evaluation')
    print('='*60)
    
    # Load checkpoint
    print(f'\nLoading model from: {MODEL_PATH}')
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    CONFIG = checkpoint['config']
    
    # Build model
    model = DeepBiLSTM(CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Model loaded: {total_params:,} parameters')
    
    # Create datasets
    print('\nCreating datasets...')
    eval_dataset = EvalDataset(EVAL_DIR, CONFIG, 'EVAL')
    dev_dataset = EvalDataset(DEV_DIR, CONFIG, 'DEV')
    
    eval_loader = DataLoader(eval_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=0, collate_fn=collate_pad)
    dev_loader = DataLoader(dev_dataset, batch_size=CONFIG['batch_size'],
                           shuffle=False, num_workers=0, collate_fn=collate_pad)
    
    # Evaluate
    eval_results = evaluate_model(model, eval_loader, 'EVAL')
    dev_results = evaluate_model(model, dev_loader, 'DEV')
    
    # Print results
    print('\n' + '='*60)
    print('EVALUATION RESULTS')
    print('='*60)
    
    for name, results in [('EVAL', eval_results), ('DEV', dev_results)]:
        print(f'\n{name} Dataset:')
        print(f'  Accuracy:  {results["accuracy"]:.2f}%')
        print(f'  EER:       {results["eer"]:.2f}%')
        print(f'  AUC:       {results["auc"]:.2f}%')
        print(f'  Precision: {results["precision"]:.2f}%')
        print(f'  Recall:    {results["recall"]:.2f}%')
        print(f'  F1-Score:  {results["f1"]:.2f}%')
    
    # Generate visualizations
    print(f'\nGenerating visualizations...')
    results_dict = {'EVAL': eval_results, 'DEV': dev_results}
    
    plot_confusion_matrix(eval_results['labels'], eval_results['preds'],
                         'EVAL', os.path.join(OUTPUT_DIR, 'confusion_matrix_eval.png'))
    plot_confusion_matrix(dev_results['labels'], dev_results['preds'],
                         'DEV', os.path.join(OUTPUT_DIR, 'confusion_matrix_dev.png'))
    
    plot_roc_curves(results_dict, os.path.join(OUTPUT_DIR, 'roc_curves.png'))
    plot_score_distribution(results_dict, os.path.join(OUTPUT_DIR, 'score_distribution.png'))
    plot_metrics_comparison(results_dict, os.path.join(OUTPUT_DIR, 'metrics_comparison.png'))
    
    # Save results
    import json
    results_summary = {
        'EVAL': {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in eval_results.items() if k not in ['labels', 'scores', 'preds']},
        'DEV': {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
               for k, v in dev_results.items() if k not in ['labels', 'scores', 'preds']}
    }
    
    with open(os.path.join(OUTPUT_DIR, 'evaluation_results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f'\nResults saved to: {OUTPUT_DIR}/')
    print('='*60)

if __name__ == '__main__':
    main()
